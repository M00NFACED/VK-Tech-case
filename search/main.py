import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any
import asyncio

import httpx
from fastembed import SparseTextEmbedding
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient, models

EMBEDDINGS_DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8003"))

API_KEY = os.getenv("API_KEY")
EMBEDDINGS_DENSE_URL = os.getenv("EMBEDDINGS_DENSE_URL")
QDRANT_DENSE_VECTOR_NAME = os.getenv("QDRANT_DENSE_VECTOR_NAME", "dense")
QDRANT_SPARSE_VECTOR_NAME = os.getenv("QDRANT_SPARSE_VECTOR_NAME", "sparse")
SPARSE_MODEL_NAME = "Qdrant/bm25"
RERANKER_MODEL = "nvidia/llama-nemotron-rerank-1b-v2"
RERANKER_URL = os.getenv("RERANKER_URL")
OPEN_API_LOGIN = os.getenv("OPEN_API_LOGIN")
OPEN_API_PASSWORD = os.getenv("OPEN_API_PASSWORD")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "evaluation")
REQUIRED_ENV_VARS = ["EMBEDDINGS_DENSE_URL", "RERANKER_URL", "QDRANT_URL"]

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("search-service")


def validate_required_env() -> None:
    if bool(OPEN_API_LOGIN) != bool(OPEN_API_PASSWORD):
        raise RuntimeError("OPEN_API_LOGIN and OPEN_API_PASSWORD must be set together")
    if not API_KEY and not (OPEN_API_LOGIN and OPEN_API_PASSWORD):
        raise RuntimeError("Either API_KEY or OPEN_API_LOGIN and OPEN_API_PASSWORD must be set")
    missing = [n for n in REQUIRED_ENV_VARS if not os.getenv(n)]
    if missing:
        raise RuntimeError(f"Empty required env vars: {', '.join(missing)}")


validate_required_env()


def get_upstream_request_kwargs() -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    kwargs: dict[str, Any] = {"headers": headers}
    if OPEN_API_LOGIN and OPEN_API_PASSWORD:
        kwargs["auth"] = (OPEN_API_LOGIN, OPEN_API_PASSWORD)
        return kwargs
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return kwargs


class DateRange(BaseModel):
    from_: str = Field(alias="from")
    to: str


class Entities(BaseModel):
    people: list[str] | None = None
    emails: list[str] | None = None
    documents: list[str] | None = None
    names: list[str] | None = None
    links: list[str] | None = None


class Question(BaseModel):
    text: str
    asker: str = ""
    asked_on: str = ""
    variants: list[str] | None = None
    hyde: list[str] | None = None
    keywords: list[str] | None = None
    entities: Entities | None = None
    date_mentions: list[str] | None = None
    date_range: DateRange | None = None
    search_text: str = ""


class SearchAPIRequest(BaseModel):
    question: Question


class SearchAPIItem(BaseModel):
    message_ids: list[str]


class SearchAPIResponse(BaseModel):
    results: list[SearchAPIItem]


class DenseEmbeddingItem(BaseModel):
    index: int
    embedding: list[float]


class DenseEmbeddingResponse(BaseModel):
    data: list[DenseEmbeddingItem]


class SparseVector(BaseModel):
    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)


@lru_cache(maxsize=1)
def get_sparse_model() -> SparseTextEmbedding:
    logger.info("Loading local sparse model %s", SPARSE_MODEL_NAME)
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=45.0)
    app.state.qdrant = AsyncQdrantClient(url=QDRANT_URL, api_key=API_KEY)
    try:
        yield
    finally:
        await app.state.http.aclose()
        await app.state.qdrant.close()


app = FastAPI(title="Search Service", version="0.1.0", lifespan=lifespan)

# Параметры поиска
DENSE_PREFETCH_K = 20
SPARSE_PREFETCH_K = 40
RETRIEVE_K = 30
RERANK_TOP = 20   # сколько отдаём на реранк
MAX_DENSE_QUERIES = 4  # hyde[0..2] + search_text


async def embed_dense_batch(client: httpx.AsyncClient, texts: list[str]) -> list[list[float]]:
    """Один HTTP-запрос на весь батч текстов."""
    response = await client.post(
        EMBEDDINGS_DENSE_URL,
        **get_upstream_request_kwargs(),
        json={
            "model": os.getenv("EMBEDDINGS_DENSE_MODEL", EMBEDDINGS_DENSE_MODEL),
            "input": texts,
        },
    )
    response.raise_for_status()
    payload = DenseEmbeddingResponse.model_validate(response.json())
    sorted_data = sorted(payload.data, key=lambda x: x.index)
    return [item.embedding for item in sorted_data]


def embed_sparse_sync(texts: list[str]) -> list[SparseVector]:
    model = get_sparse_model()
    result = []
    for item in model.embed(texts):
        result.append(SparseVector(
            indices=[int(i) for i in item.indices.tolist()],
            values=[float(v) for v in item.values.tolist()],
        ))
    return result


def build_dense_queries(question: Question) -> list[str]:
    """
    Строим запросы для dense-поиска.
    
    Порядок приоритетов:
    1. search_text — уже оптимизирован для retrieval
    2. hyde[] — гипотетические документы, семантически близки к чанкам
    3. variants[0] — переформулировка вопроса
    
    Берём до MAX_DENSE_QUERIES — баланс между полнотой и rate limit.
    """
    queries: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        t = text.strip()
        if t and t not in seen:
            seen.add(t)
            queries.append(t)

    # Основной
    add(question.search_text or question.text)

    # Все HyDE-варианты (это главное улучшение vs v1)
    if question.hyde:
        for h in question.hyde:
            add(h)
            if len(queries) >= MAX_DENSE_QUERIES:
                break

    # Первый вариант переформулировки если ещё есть место
    if len(queries) < MAX_DENSE_QUERIES and question.variants:
        add(question.variants[0])

    return queries[:MAX_DENSE_QUERIES]


def build_sparse_query(question: Question) -> str:
    """
    Для BM25: keyword-heavy строка.
    Объединяем search_text + keywords + entities.
    """
    parts: list[str] = []

    primary = question.search_text.strip() or question.text.strip()
    if primary:
        parts.append(primary)

    if question.keywords:
        parts.extend(question.keywords)

    if question.entities:
        for field in (
            question.entities.people,
            question.entities.emails,
            question.entities.names,
            question.entities.documents,
        ):
            if field:
                parts.extend(field)

    return " ".join(parts)


def build_date_filter(question: Question) -> models.Filter | None:
    """
    Если в вопросе есть date_range — добавляем фильтр по payload.
    Поле 'start' в ChunkMetadata хранит ISO-дату первого сообщения чанка.
    
    Фильтр мягкий: ищем чанки, которые начались ДО конца диапазона
    и закончились ПОСЛЕ начала диапазона.
    """
    if not question.date_range:
        return None

    try:
        date_from = question.date_range.from_
        date_to = question.date_range.to

        conditions = []

        if date_from:
            # end >= date_from
            conditions.append(
                models.FieldCondition(
                    key="metadata.end",
                    range=models.DatetimeRange(gte=date_from),
                )
            )
        if date_to:
            # start <= date_to
            conditions.append(
                models.FieldCondition(
                    key="metadata.start",
                    range=models.DatetimeRange(lte=date_to),
                )
            )

        if not conditions:
            return None

        return models.Filter(must=conditions)

    except Exception as e:
        logger.warning("Failed to build date filter: %s", e)
        return None


async def qdrant_search_single(
    client: AsyncQdrantClient,
    dense_vector: list[float],
    sparse_vector: SparseVector,
    query_filter: models.Filter | None = None,
) -> list[Any]:
    kwargs: dict[str, Any] = {}
    if query_filter:
        kwargs["query_filter"] = query_filter

    response = await client.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using=QDRANT_DENSE_VECTOR_NAME,
                limit=DENSE_PREFETCH_K,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vector.indices,
                    values=sparse_vector.values,
                ),
                using=QDRANT_SPARSE_VECTOR_NAME,
                limit=SPARSE_PREFETCH_K,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=RETRIEVE_K,
        with_payload=True,
        **kwargs,
    )
    return response.points or []


def merge_points_rrf(point_lists: list[list[Any]], k: int = 60) -> list[Any]:
    """
    Reciprocal Rank Fusion: объединяем результаты нескольких поисков.
    Чанк, который высоко в нескольких списках, получает высокий суммарный score.
    """
    scores: dict[str, float] = {}
    point_by_id: dict[str, Any] = {}

    for ranked_list in point_lists:
        for rank, point in enumerate(ranked_list):
            pid = str(point.id)
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
            point_by_id[pid] = point

    sorted_ids = sorted(scores, key=lambda pid: scores[pid], reverse=True)
    return [point_by_id[pid] for pid in sorted_ids]


def extract_message_ids(point: Any) -> list[str]:
    payload = point.payload or {}
    metadata = payload.get("metadata") or {}
    return [str(mid) for mid in (metadata.get("message_ids") or [])]


async def get_rerank_scores(
    client: httpx.AsyncClient,
    label: str,
    targets: list[str],
) -> list[float]:
    if not targets:
        return []
    response = await client.post(
        RERANKER_URL,
        **get_upstream_request_kwargs(),
        json={
            "model": RERANKER_MODEL,
            "encoding_format": "float",
            "text_1": label,
            "text_2": targets,
        },
    )
    response.raise_for_status()
    data = response.json().get("data") or []
    return [float(s["score"]) for s in data]


async def rerank_points(
    client: httpx.AsyncClient,
    query: str,
    points: list[Any],
) -> list[Any]:
    candidates = points[:RERANK_TOP]
    targets = [p.payload.get("page_content", "") for p in candidates]
    scores = await get_rerank_scores(client, query, targets)
    return [
        p for _, p in sorted(
            zip(scores, candidates, strict=True),
            key=lambda x: x[0],
            reverse=True,
        )
    ]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=SearchAPIResponse)
async def search(payload: SearchAPIRequest) -> SearchAPIResponse:
    question = payload.question
    if not question.text.strip():
        raise HTTPException(status_code=400, detail="question.text is required")

    client: httpx.AsyncClient = app.state.http
    qdrant: AsyncQdrantClient = app.state.qdrant

    # 1. Строим тексты запросов
    dense_query_texts = build_dense_queries(question)
    sparse_query_text = build_sparse_query(question)

    logger.info("Dense queries (%d): %s", len(dense_query_texts), dense_query_texts[:2])

    # 2. Эмбеддинги — батч (один HTTP запрос)
    try:
        dense_vectors = await embed_dense_batch(client, dense_query_texts)
    except Exception as e:
        logger.error("Dense embedding failed: %s", e)
        return SearchAPIResponse(results=[])

    # Sparse — локально, без HTTP
    sparse_vectors = await asyncio.to_thread(embed_sparse_sync, [sparse_query_text])
    sparse_vec = sparse_vectors[0]

    # 3. Фильтр по дате (если есть)
    date_filter = build_date_filter(question)
    if date_filter:
        logger.info("Applying date filter: %s", question.date_range)

    # 4. Параллельный поиск по всем dense-запросам
    tasks = [
        qdrant_search_single(qdrant, dvec, sparse_vec, date_filter)
        for dvec in dense_vectors
    ]

    # Если с фильтром нет результатов — делаем повторный поиск без фильтра
    all_results_raw = await asyncio.gather(*tasks, return_exceptions=True)
    valid_results: list[list[Any]] = []
    for r in all_results_raw:
        if isinstance(r, Exception):
            logger.warning("Search task failed: %s", r)
        elif r:
            valid_results.append(r)

    # Fallback: повторяем без date_filter если ничего не нашли
    if not valid_results and date_filter:
        logger.info("Date filter returned no results, retrying without filter")
        tasks_no_filter = [
            qdrant_search_single(qdrant, dvec, sparse_vec, None)
            for dvec in dense_vectors
        ]
        fallback_results = await asyncio.gather(*tasks_no_filter, return_exceptions=True)
        for r in fallback_results:
            if not isinstance(r, Exception) and r:
                valid_results.append(r)

    if not valid_results:
        return SearchAPIResponse(results=[])

    # 5. RRF-слияние результатов всех запросов
    merged = merge_points_rrf(valid_results)

    # 6. Реранк по оригинальному вопросу
    rerank_query = question.search_text.strip() or question.text.strip()
    reranked = await rerank_points(client, rerank_query, merged)

    # 7. Собираем message_ids с дедупликацией
    seen: set[str] = set()
    message_ids: list[str] = []
    for point in reranked:
        for mid in extract_message_ids(point):
            if mid not in seen:
                seen.add(mid)
                message_ids.append(mid)

    return SearchAPIResponse(results=[SearchAPIItem(message_ids=message_ids)])


@app.exception_handler(Exception)
async def exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(exc)
    if isinstance(exc, RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": exc.errors()})
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    return JSONResponse(status_code=500, content={"detail": str(exc)})


def main() -> None:
    import uvicorn
    uvicorn.run("main:app", host=HOST, port=PORT, reload=False)


if __name__ == "__main__":
    main()