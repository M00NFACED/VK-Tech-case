import logging
import os
from functools import lru_cache
from typing import Any
import asyncio
import datetime
from collections import defaultdict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8004"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("index-service")


class Chat(BaseModel):
    id: str
    name: str
    sn: str
    type: str
    is_public: bool | None = None
    members_count: int | None = None
    members: list[dict[str, Any]] | None = None


class Message(BaseModel):
    id: str
    thread_sn: str | None = None
    time: int
    text: str
    sender_id: str
    file_snippets: str
    parts: list[dict[str, Any]] | None = None
    mentions: list[str] | None = None
    member_event: dict[str, Any] | None = None
    is_system: bool
    is_hidden: bool
    is_forward: bool
    is_quote: bool


class ChatData(BaseModel):
    chat: Chat
    overlap_messages: list[Message]
    new_messages: list[Message]


class IndexAPIRequest(BaseModel):
    data: ChatData


class IndexAPIItem(BaseModel):
    page_content: str
    dense_content: str
    sparse_content: str
    message_ids: list[str]


class IndexAPIResponse(BaseModel):
    results: list[IndexAPIItem]


class SparseEmbeddingRequest(BaseModel):
    texts: list[str]


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class SparseEmbeddingResponse(BaseModel):
    vectors: list[SparseVector]


app = FastAPI(title="Index Service", version="0.1.0")

CHUNK_SIZE = 512
OVERLAP_SIZE = 256
SPARSE_MODEL_NAME = "Qdrant/bm25"
FASTEMBED_CACHE_PATH = "/models/fastembed"
UVICORN_WORKERS = 8


def format_timestamp(unix_time: int) -> str:
    try:
        dt = datetime.datetime.utcfromtimestamp(unix_time)
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ""


def render_message(message: Message, chat_name: str = "") -> str:
    """
    Рендерит сообщение для dense-индекса.
    Добавляет: имя чата, timestamp, отправитель, mentions, тип (forward/quote).
    """
    if message.is_hidden or message.is_system:
        return ""

    lines: list[str] = []

    # Заголовок: чат + время + отправитель
    timestamp = format_timestamp(message.time)
    header_parts = []
    if chat_name:
        header_parts.append(f"[{chat_name}]")
    header_parts.append(f"[{timestamp}]")
    header_parts.append(f"{message.sender_id}:")
    lines.append(" ".join(header_parts))

    # Упоминания — важны для поиска по людям
    if message.mentions:
        lines.append(f"Упоминает: {', '.join(message.mentions)}")

    # Основной текст
    if message.text:
        lines.append(message.text)

    # Parts с типами
    if message.parts:
        for part in message.parts:
            p_text = part.get("text")
            p_type = part.get("mediaType", "")
            if isinstance(p_text, str) and p_text:
                if p_type == "forward":
                    lines.append(f"[Переслано]: {p_text}")
                elif p_type == "quote":
                    lines.append(f"[Цитата]: {p_text}")
                else:
                    lines.append(p_text)

    return "\n".join(lines)


def render_sparse_message(message: Message) -> str:
    """
    Для BM25: плоский keyword-heavy текст.
    Sender, mentions, текст — без форматирования.
    """
    if message.is_hidden or message.is_system:
        return ""

    parts: list[str] = [message.sender_id]

    if message.mentions:
        parts.extend(message.mentions)

    if message.text:
        parts.append(message.text)

    if message.parts:
        for part in message.parts:
            p_text = part.get("text")
            if isinstance(p_text, str) and p_text:
                parts.append(p_text)

    return " ".join(parts)


def group_messages_by_thread(
    messages: list[Message],
) -> list[list[Message]]:
    """
    Группирует сообщения по thread_sn.
    Сообщения без треда идут в свою группу (None).
    Порядок групп сохраняется по первому вхождению.
    
    Идея: сообщения одного треда семантически связаны,
    их не нужно разрезать границей чанка.
    """
    # Сохраняем порядок групп
    group_order: list[str | None] = []
    groups: dict[str | None, list[Message]] = defaultdict(list)

    for msg in messages:
        key = msg.thread_sn  # None для сообщений без треда
        if key not in groups:
            group_order.append(key)
        groups[key].append(msg)

    return [groups[key] for key in group_order]


def build_text_and_ranges(
    messages: list[Message],
    chat_name: str = "",
    renderer=None,
) -> tuple[str, list[tuple[int, int, str]]]:
    if renderer is None:
        renderer = render_message

    text_parts: list[str] = []
    message_ranges: list[tuple[int, int, str]] = []
    position = 0

    for index, message in enumerate(messages):
        if renderer == render_message:
            text = renderer(message, chat_name)
        else:
            text = renderer(message)

        if not text:
            continue

        if index > 0 and text_parts:
            text_parts.append("\n")
            position += 1

        start = position
        text_parts.append(text)
        position += len(text)
        message_ranges.append((start, position, message.id))

    return "".join(text_parts), message_ranges


def slice_tail(text: str, tail_size: int) -> str:
    if tail_size <= 0:
        return ""
    return text[max(0, len(text) - tail_size):]


def chunk_message_group(
    messages: list[Message],
    chat_name: str,
    previous_dense: str,
    previous_sparse: str,
) -> tuple[list[IndexAPIItem], str, str]:
    """
    Нарезает одну группу сообщений (тред или основной чат) на чанки.
    Возвращает чанки и обновлённые хвосты overlap для следующего вызова.
    """
    result: list[IndexAPIItem] = []

    dense_text, dense_ranges = build_text_and_ranges(messages, chat_name, render_message)
    sparse_text, _ = build_text_and_ranges(messages, "", render_sparse_message)

    if not dense_text:
        return result, previous_dense, previous_sparse

    for start in range(0, len(dense_text), CHUNK_SIZE):
        chunk_dense_body = dense_text[start: start + CHUNK_SIZE]
        if not chunk_dense_body:
            continue

        # Sparse нарезаем пропорционально
        ratio = len(sparse_text) / max(len(dense_text), 1)
        s_start = int(start * ratio)
        s_end = int((start + CHUNK_SIZE) * ratio)
        chunk_sparse_body = sparse_text[s_start:s_end]

        # Какие message_ids в этом чанке
        chunk_ids = [
            mid
            for ms, me, mid in dense_ranges
            if me > start and ms < start + len(chunk_dense_body)
        ]

        chunk_dense = (previous_dense + "\n" if previous_dense else "") + chunk_dense_body
        chunk_sparse = (previous_sparse + "\n" if previous_sparse else "") + chunk_sparse_body

        result.append(IndexAPIItem(
            page_content=chunk_dense,
            dense_content=chunk_dense,
            sparse_content=chunk_sparse,
            message_ids=chunk_ids,
        ))

        previous_dense = slice_tail(chunk_dense, OVERLAP_SIZE)
        previous_sparse = slice_tail(chunk_sparse, OVERLAP_SIZE)

    return result, previous_dense, previous_sparse


def build_chunks(
    overlap_messages: list[Message],
    new_messages: list[Message],
    chat: Chat | None = None,
) -> list[IndexAPIItem]:
    """
    Thread-aware chunking:
    1. Группируем new_messages по thread_sn
    2. Каждый тред нарезаем независимо (не разрываем разговор)
    3. Overlap используем только как хвост для первой группы
    
    Почему это лучше: вопросы часто задаются про конкретный тред
    ("что обсуждали про X"), а baseline разрезает треды произвольно.
    """
    result: list[IndexAPIItem] = []
    chat_name = chat.name if chat else ""

    # Хвост из overlap для первого чанка
    overlap_dense, _ = build_text_and_ranges(overlap_messages, chat_name, render_message)
    overlap_sparse, _ = build_text_and_ranges(overlap_messages, "", render_sparse_message)

    prev_dense = slice_tail(overlap_dense, OVERLAP_SIZE)
    prev_sparse = slice_tail(overlap_sparse, OVERLAP_SIZE)

    # Группируем new_messages по тредам
    thread_groups = group_messages_by_thread(new_messages)

    for group in thread_groups:
        chunks, prev_dense, prev_sparse = chunk_message_group(
            group, chat_name, prev_dense, prev_sparse
        )
        result.extend(chunks)

    return result


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/index", response_model=IndexAPIResponse)
async def index(payload: IndexAPIRequest) -> IndexAPIResponse:
    return IndexAPIResponse(
        results=build_chunks(
            payload.data.overlap_messages,
            payload.data.new_messages,
            payload.data.chat,
        )
    )


@lru_cache(maxsize=1)
def get_sparse_model():
    from fastembed import SparseTextEmbedding
    logger.info("Loading sparse model %s from cache %s", SPARSE_MODEL_NAME, FASTEMBED_CACHE_PATH)
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def embed_sparse_texts(texts: list[str]) -> list[dict]:
    model = get_sparse_model()
    vectors = []
    for item in model.embed(texts):
        vectors.append({
            "indices": item.indices.tolist(),
            "values": item.values.tolist(),
        })
    return vectors


@app.post("/sparse_embedding")
async def sparse_embedding(payload: SparseEmbeddingRequest) -> dict[str, Any]:
    vectors = await asyncio.to_thread(embed_sparse_texts, payload.texts)
    return {"vectors": vectors}


@app.exception_handler(Exception)
async def exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(exc)
    if isinstance(exc, RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": exc.errors()})
    return JSONResponse(status_code=500, content={"detail": str(exc)})


def main() -> None:
    import uvicorn
    uvicorn.run("main:app", host=HOST, port=PORT, reload=False, workers=UVICORN_WORKERS)


if __name__ == "__main__":
    main()