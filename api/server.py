import logging
import os
import re
import sqlite3
import uuid
from datetime import datetime
from html import unescape
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from redis import Redis
from rq import Queue

logging.basicConfig(
    level=logging.INFO,  # development 동안은 INFO, 디버깅 필요하면 DEBUG
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("news_app")

load_dotenv()

app = FastAPI()

DB_PATH = "market.db"
MIN_CLEAN_LENGTH = 200
CHUNK_MAX_TOKENS = 512
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "news_chunks")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("QUEUE_NAME", "default")
QUEUE_TIMEOUT = int(os.getenv("QUEUE_TIMEOUT", "600"))

_openai_client: Optional[OpenAI] = None
_qdrant_client: Optional[QdrantClient] = None
_redis_conn: Optional[Redis] = None
_queue: Optional[Queue] = None


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_openai_client() -> Optional[OpenAI]:
    global _openai_client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set; embedding is disabled.")
        return None
    if _openai_client is None:
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def get_qdrant_client() -> Optional[QdrantClient]:
    global _qdrant_client
    if _qdrant_client is None:
        try:
            _qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        except Exception:
            logger.exception("Failed to init Qdrant client")
            return None
        ensure_qdrant_collection(_qdrant_client)
    return _qdrant_client


def ensure_qdrant_collection(client: QdrantClient) -> None:
    try:
        client.get_collection(QDRANT_COLLECTION)
        return
    except Exception:
        # 존재하지 않으면 생성
        logger.info("Creating Qdrant collection %s", QDRANT_COLLECTION)
    try:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=qmodels.VectorParams(size=EMBEDDING_DIM, distance=qmodels.Distance.COSINE),
        )
    except Exception:
        logger.exception("Failed to create Qdrant collection %s", QDRANT_COLLECTION)


def get_redis_conn() -> Optional[Redis]:
    global _redis_conn
    if _redis_conn is None:
        try:
            _redis_conn = Redis.from_url(REDIS_URL)
        except Exception:
            logger.exception("Failed to init Redis connection")
            return None
    return _redis_conn


def get_queue() -> Optional[Queue]:
    global _queue
    if _queue is None:
        redis_conn = get_redis_conn()
        if redis_conn is None:
            return None
        _queue = Queue(QUEUE_NAME, connection=redis_conn, default_timeout=QUEUE_TIMEOUT)
    return _queue


# ------------------------------------
# SQLite 초기화 (테이블 생성)
# ------------------------------------
def init_db():
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS news_raw (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT NOT NULL,
        title TEXT NOT NULL,
        url TEXT,
        content TEXT,
        created_at TEXT,
        crawled_at TEXT,
        find_key TEXT
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS news_clean (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        raw_id INTEGER NOT NULL,
        cleaned_content TEXT,
        lang TEXT,
        length INTEGER,
        status TEXT NOT NULL,
        error TEXT,
        processed_at TEXT NOT NULL,
        FOREIGN KEY(raw_id) REFERENCES news_raw(id)
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS text_chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        raw_id INTEGER NOT NULL,
        clean_id INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        chunk_text TEXT NOT NULL,
        token_count INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY(raw_id) REFERENCES news_raw(id),
        FOREIGN KEY(clean_id) REFERENCES news_clean(id)
    );
    """)

    # 중복 생성 방지
    cursor.execute("""
    CREATE UNIQUE INDEX IF NOT EXISTS idx_news_raw_source_url
    ON news_raw(source, url);
    """)

    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_news_clean_raw
    ON news_clean(raw_id);
    """)

    cursor.execute("""
    CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_clean_idx
    ON text_chunks(clean_id, chunk_index);
    """)

    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_chunks_raw
    ON text_chunks(raw_id);
    """)

    conn.commit()
    conn.close()


init_db()


# ------------------------------------
# 요청 데이터 모델 정의
# ------------------------------------

class NewsItem(BaseModel):
    source: str
    title: str
    url: Optional[str] = None
    content: Optional[str] = None
    created_at: Optional[datetime] = None
    crawled_at: Optional[datetime] = None
    find_key: Optional[str] = None


class NewsBatch(BaseModel):
    items: List[NewsItem]


class CheckItem(BaseModel):
    source: str
    find_key: str


class CheckBatch(BaseModel):
    items: List[CheckItem]

class ReembedRequest(BaseModel):
    limit: int = 500
    offset: int = 0


def enqueue_clean_job(raw_id: int) -> bool:
    queue = get_queue()
    if queue is None:
        logger.warning("Queue unavailable; skipping enqueue for raw_id=%s", raw_id)
        return False
    try:
        queue.enqueue(process_clean_and_chunk, raw_id, job_timeout=QUEUE_TIMEOUT)
        return True
    except Exception:
        logger.exception("Failed to enqueue raw_id=%s", raw_id)
        return False


# ------------------------------------
# 정제 및 청크 유틸
# ------------------------------------

def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_content(text: str) -> Tuple[str, int]:
    raw = text or ""
    no_html = strip_html(unescape(raw))
    cleaned = normalize_whitespace(no_html)
    return cleaned, len(cleaned)


def build_chunks(text: str, max_tokens: int = CHUNK_MAX_TOKENS, overlap: int = CHUNK_OVERLAP) -> List[Tuple[int, str, int]]:
    tokens = text.split()
    if not tokens:
        return []

    chunks: List[Tuple[int, str, int]] = []
    start = 0
    chunk_idx = 0
    step = max_tokens - overlap
    if step <= 0:
        step = max_tokens

    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = " ".join(chunk_tokens).strip()
        if chunk_text:
            chunks.append((chunk_idx, chunk_text, len(chunk_tokens)))
            chunk_idx += 1
        start += step

    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    client = get_openai_client()
    if client is None:
        return []
    try:
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        return [d.embedding for d in resp.data]
    except Exception:
        logger.exception("Failed to embed texts")
        return []


def upsert_chunks_to_qdrant(raw_row: sqlite3.Row, clean_id: int, chunks: List[Tuple[int, str, int]]):
    q_client = get_qdrant_client()
    if q_client is None:
        return

    texts = [chunk_text for _, chunk_text, _ in chunks]
    embeddings = embed_texts(texts)
    if not embeddings or len(embeddings) != len(chunks):
        logger.warning("Embedding skipped or count mismatch for raw_id=%s clean_id=%s", raw_row["id"], clean_id)
        return

    payload_base = {
        "raw_id": raw_row["id"],
        "clean_id": clean_id,
        "source": raw_row["source"],
        "title": raw_row["title"],
        "url": raw_row["url"],
        "created_at": raw_row["created_at"],
    }

    points = []
    for (idx, chunk_text, token_count), embedding in zip(chunks, embeddings):
        payload = dict(payload_base)
        payload.update(
            {
                "chunk_index": idx,
                "token_count": token_count,
                "chunk_text": chunk_text,
            }
        )
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{raw_row['id']}-{clean_id}-{idx}"))
        points.append(qmodels.PointStruct(id=point_id, vector=embedding, payload=payload))

    try:
        q_client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        logger.info("Upserted to Qdrant raw_id=%s clean_id=%s points=%s", raw_row["id"], clean_id, len(points))
    except Exception:
        logger.exception("Failed to upsert chunks to Qdrant raw_id=%s clean_id=%s", raw_row["id"], clean_id)


def backfill_embeddings(limit: int = 500, offset: int = 0):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            tc.raw_id,
            tc.clean_id,
            tc.chunk_index,
            tc.chunk_text,
            tc.token_count,
            tc.created_at as chunk_created_at,
            nr.source,
            nr.title,
            nr.url,
            nr.created_at as raw_created_at
        FROM text_chunks tc
        JOIN news_raw nr ON nr.id = tc.raw_id
        ORDER BY tc.id
        LIMIT ? OFFSET ?
        """,
        (limit, offset),
    )
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        logger.info("Backfill: no rows to process (limit=%s offset=%s)", limit, offset)
        return

    grouped = {}
    for r in rows:
        key = (r["raw_id"], r["clean_id"])
        if key not in grouped:
            grouped[key] = {
                "raw": {
                    "id": r["raw_id"],
                    "source": r["source"],
                    "title": r["title"],
                    "url": r["url"],
                    "created_at": r["raw_created_at"],
                },
                "chunks": [],
            }
        grouped[key]["chunks"].append((r["chunk_index"], r["chunk_text"], r["token_count"]))

    for (raw_id, clean_id), data in grouped.items():
        upsert_chunks_to_qdrant(data["raw"], clean_id, data["chunks"])


def insert_raw(cursor: sqlite3.Cursor, item: NewsItem) -> Optional[int]:
    cursor.execute(
        """
        INSERT OR IGNORE INTO news_raw (source, title, url, content, created_at, crawled_at, find_key)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            item.source,
            item.title,
            item.url,
            item.content,
            item.created_at.isoformat() if item.created_at else None,
            (item.crawled_at or datetime.utcnow()).isoformat(),
            item.find_key,
        ],
    )
    if cursor.rowcount == 1:
        return cursor.lastrowid
    return None


def process_clean_and_chunk(raw_id: int):
    conn = get_conn()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, source, title, url, content, created_at
        FROM news_raw
        WHERE id = ?
        """,
        (raw_id,),
    )
    raw = cursor.fetchone()
    if not raw:
        logger.warning("raw_id %s not found, skip clean", raw_id)
        conn.close()
        return

    # 이미 성공 처리된 경우 중복 처리 방지
    cursor.execute(
        """
        SELECT id, status
        FROM news_clean
        WHERE raw_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (raw_id,),
    )
    existing = cursor.fetchone()
    if existing and existing["status"] == "success":
        logger.info("raw_id %s already cleaned (clean_id=%s)", raw_id, existing["id"])
        conn.close()
        return

    cleaned_text, length = clean_content(raw["content"])

    status = "success"
    error = None
    lang = None  # 언어 감지 사용 시 여기에 결과 저장
    processed_at = datetime.utcnow().isoformat()

    if length < MIN_CLEAN_LENGTH:
        status = "too_short"

    try:
        cursor.execute(
            """
            INSERT INTO news_clean (raw_id, cleaned_content, lang, length, status, error, processed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                raw_id,
                cleaned_text,
                lang,
                length,
                status,
                error,
                processed_at,
            ),
        )
        clean_id = cursor.lastrowid
        conn.commit()
        logger.info("cleaned raw_id=%s status=%s clean_id=%s", raw_id, status, clean_id)
    except Exception:
        logger.exception("failed to write news_clean for raw_id=%s", raw_id)
        conn.close()
        return

    if status != "success":
        conn.close()
        return

    chunks = build_chunks(cleaned_text)
    if not chunks:
        logger.warning("no chunks generated for raw_id=%s clean_id=%s", raw_id, clean_id)
        conn.close()
        return

    created_at = datetime.utcnow().isoformat()
    chunk_rows = [
        (raw_id, clean_id, idx, chunk_text, token_count, created_at)
        for idx, chunk_text, token_count in chunks
    ]

    try:
        cursor.executemany(
            """
            INSERT OR REPLACE INTO text_chunks (raw_id, clean_id, chunk_index, chunk_text, token_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            chunk_rows,
        )
        conn.commit()
        logger.info("chunked raw_id=%s clean_id=%s chunks=%s", raw_id, clean_id, len(chunk_rows))
        try:
            upsert_chunks_to_qdrant(raw, clean_id, chunks)
        except Exception:
            logger.exception("Qdrant upsert failed for raw_id=%s clean_id=%s", raw_id, clean_id)
    except Exception:
        logger.exception("failed to write chunks for raw_id=%s clean_id=%s", raw_id, clean_id)
    finally:
        conn.close()


# ------------------------------------
# 단건 삽입 API
# ------------------------------------

@app.post("/insert/news")
def insert_news(item: NewsItem):
    conn = get_conn()
    cursor = conn.cursor()
    raw_id = insert_raw(cursor, item)
    conn.commit()
    conn.close()

    scheduled = 0
    if raw_id:
        scheduled = 1 if enqueue_clean_job(raw_id) else 0

    return {"status": "ok", "inserted": 1 if raw_id else 0, "scheduled_clean": scheduled}


# ------------------------------------
# 여러 건 삽입 API
# ------------------------------------

@app.post("/insert/batch/news")
def insert_batch_news(batch: NewsBatch):
    conn = get_conn()
    cursor = conn.cursor()

    inserted_ids: List[int] = []
    for it in batch.items:
        raw_id = insert_raw(cursor, it)
        if raw_id:
            inserted_ids.append(raw_id)

    conn.commit()
    conn.close()

    scheduled = 0
    for raw_id in inserted_ids:
        if enqueue_clean_job(raw_id):
            scheduled += 1

    return {"status": "ok", "inserted": len(inserted_ids), "scheduled_clean": scheduled}


# ------------------------------------
# 조회 API
# ------------------------------------

@app.get("/query/news")
def query_news(limit: int = 100):
    conn = get_conn()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, source, title, url, content, created_at, crawled_at, find_key
        FROM news_raw
        ORDER BY id DESC
        LIMIT ?
        """, (limit,)
    )
    rows = cursor.fetchall()
    conn.close()

    result = [
        {
            "id": r["id"],
            "source": r["source"],
            "title": r["title"],
            "url": r["url"],
            "content": r["content"],
            "created_at": r["created_at"],
            "crawled_at": r["crawled_at"],
            "find_key": r["find_key"],
        }
        for r in rows
    ]

    return {"count": len(result), "rows": result}


@app.post("/exists/news")
def exists_news(batch: CheckBatch):
    conn = get_conn()
    cursor = conn.cursor()

    input_keys = [(item.source, item.find_key) for item in batch.items]

    if not input_keys:
        return {"not_exists": []}

    placeholders = ",".join(["(?, ?)"] * len(input_keys))
    flat = [v for pair in input_keys for v in pair]

    cursor.execute(
        f"""
        SELECT source, find_key
        FROM news_raw
        WHERE (source, find_key) IN ({placeholders})
        """,
        flat
    )
    rows = cursor.fetchall()
    conn.close()

    exists_set = {(r["source"], r["find_key"]) for r in rows}

    not_exists = [
        {"source": src, "find_key": key}
        for (src, key) in input_keys
        if (src, key) not in exists_set
    ]

    return {"not_exists": not_exists}


@app.post("/reembed")
def reembed(body: ReembedRequest):
    limit = min(max(body.limit, 1), 2000)
    offset = max(body.offset, 0)
    queue = get_queue()
    if queue is None:
        return {"status": "queue_unavailable"}
    queue.enqueue(backfill_embeddings, limit, offset, job_timeout=QUEUE_TIMEOUT)
    return {"status": "scheduled", "limit": limit, "offset": offset}


@app.delete("/reset/news")
def reset_news():
    conn = get_conn()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM text_chunks")
    cursor.execute("DELETE FROM news_clean")
    cursor.execute("DELETE FROM news_raw")
    conn.commit()
    conn.close()

    return {"status": "reset", "message": "all news and derived data deleted"}
