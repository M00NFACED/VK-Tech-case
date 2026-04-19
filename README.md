# Решение задачи «Индексация и поиск по сообщениям»

Хакатон ИТ-Академии Samsung 2026 — задача от VK WorkSpace.

## Результат

| Метрика | Baseline | Наше решение |
|---|---|---|
| Recall@50 | 0.4887 | 0.5467 |
| nDCG@50 | 0.3860 | 0.4305 |
| **Score** | **0.4682** | **0.5235** |

Прирост: **+11.8%** к baseline.

## Что сделали

### Index Service (`index/main.py`)

**Thread-aware chunking** — главное улучшение. Baseline нарезал весь текст чата подряд по 512 символов, разрезая треды посередине. Мы группируем сообщения по `thread_sn` и нарезаем каждый тред независимо — разговор никогда не разрывается на границе чанка.

**Обогащение текста чанка** — добавили метаданные в индексируемый текст:
- заголовок `[Chat Name] [2025-10-13 14:30] user@corp.com:`
- упоминания из поля `mentions[]`
- теги `[Переслано]` и `[Цитата]` для соответствующих типов контента
- фильтрация системных (`is_system`) и скрытых (`is_hidden`) сообщений

**Раздельные рендереры** — `render_message` для dense/page контента с форматированием, `render_sparse_message` для BM25 — плоский keyword-heavy текст без служебных символов.

### Search Service (`search/main.py`)

**Multi-query поиск** — вместо одного `question.text` используем до 3 параллельных запросов: `search_text` + `hyde[0]` + `variants[0]`. Результаты объединяются через RRF.

**Обогащённый sparse-запрос** — к основному тексту добавляем `keywords[]`, `entities.people`, `entities.emails`, `entities.names`.

## Структура репозитория

```
index/          — сервис индексации (FastAPI)
search/         — поисковый сервис (FastAPI)
data/           — тестовый датасет
docker-compose.yml
presentation/   — презентация по задаче
```

## Запуск

```bash
docker-compose up --build -d
```

## Технологии

- Python / FastAPI
- Qdrant — векторная база данных (dense + sparse)
- Qwen3-Embedding-0.6B — dense эмбеддинги (внешний API)
- BM25 через fastembed — sparse эмбеддинги (локально)
- nvidia/llama-nemotron-rerank-1b-v2 — реранкер (внешний API)