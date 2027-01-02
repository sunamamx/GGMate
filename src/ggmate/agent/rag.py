"""Game Wiki RAG: chunking, document loaders, pluggable embedders/vector stores, and WikiRAGPlugin."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import mimetypes
import re
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from ggmate.config import RAGConfig
from ggmate.core.events import MediaSegment, MessageEvent, OutboundMessage, ToolContext
from ggmate.core.observability import ObservabilityManager
from ggmate.core.plugin_sdk import BasePlugin, PluginRegistry, command, tool
from ggmate.core.storage import KBDocumentStore, KBImageRecord, KBImageStore

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")

GAMEPLAY_CATEGORIES: tuple[str, ...] = (
    "guide",
    "mechanics",
    "materials",
    "weapon",
    "artifact",
    "lightcone",
    "relic",
    "custom",
    "general",
)
LORE_CATEGORIES: tuple[str, ...] = (
    "book",
    "story",
    "lore",
    "lore_analysis",
)
NARRATIVE_CATEGORIES: frozenset[str] = frozenset(LORE_CATEGORIES)
SCOPE_TO_CATEGORIES: dict[str, tuple[str, ...]] = {
    "gameplay": GAMEPLAY_CATEGORIES,
    "lore": LORE_CATEGORIES,
}
_SAFE_FILTER_VALUE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    game = filters.get("game")
    if (
        isinstance(game, str)
        and game
        and str(metadata.get("game", "")).strip().lower() != game.strip().lower()
    ):
        return False
    categories = filters.get("categories")
    if categories:
        allowed = {str(c).strip().lower() for c in categories if str(c).strip()}
        if allowed:
            cat = str(metadata.get("category", "")).strip().lower()
            if cat not in allowed:
                return False
    return True


def _build_milvus_filter(filters: dict[str, Any] | None) -> str:
    if not filters:
        return ""
    clauses: list[str] = []
    game = filters.get("game")
    if isinstance(game, str) and game.strip():
        clean_game = game.strip().lower()
        if _SAFE_FILTER_VALUE_RE.fullmatch(clean_game):
            clauses.append(f'game == "{clean_game}"')
    categories = filters.get("categories")
    if categories:
        clean_cats = [
            str(c).strip().lower()
            for c in categories
            if _SAFE_FILTER_VALUE_RE.fullmatch(str(c).strip().lower())
        ]
        if clean_cats:
            quoted = ", ".join(f'"{c}"' for c in clean_cats)
            clauses.append(f"category in [{quoted}]")
    return " and ".join(clauses)


def parse_markdown_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple `key: value` YAML frontmatter from Markdown and return `(meta, body)`."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    raw_yaml = match.group(1)
    meta: dict[str, str] = {}
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, _, val = stripped.partition(":")
        k = key.strip()
        v = val.strip().strip("\"'")
        if k and v:
            meta[k] = v
    body = text[match.end() :].lstrip("\r\n")
    return meta, body


def chunk_markdown(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[tuple[str, str]]:
    """Heading-aware Markdown chunker returning `(section_path, chunk_text)` pairs.

    - Short documents (`<= chunk_size`) stay as a single unsplit chunk (ideal for encyclopedia cards).
    - Longer guides split by `##` / `###` headings first, keeping heading context in each chunk,
      and only subdivide oversized sections with `chunk_text`.
    """
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [("", cleaned)]

    sections: list[tuple[str, str]] = []
    cur_h2 = ""
    cur_h3 = ""
    buf: list[str] = []

    def _current_section() -> str:
        if cur_h2 and cur_h3:
            return f"{cur_h2} > {cur_h3}"
        return cur_h3 or cur_h2

    def _flush() -> None:
        content = "\n".join(buf).strip()
        if content:
            sections.append((_current_section(), content))
        buf.clear()

    has_subheadings = False
    for line in cleaned.splitlines():
        m = _MD_HEADING_RE.match(line.strip())
        if m:
            level = len(m.group(1))
            heading = m.group(2).strip()
            if level == 1:
                # H1 is already captured as document title; skip repeating it as a standalone section.
                continue
            if level == 2:
                has_subheadings = True
                _flush()
                cur_h2 = heading
                cur_h3 = ""
                continue
            if level == 3:
                has_subheadings = True
                _flush()
                cur_h3 = heading
                continue
        buf.append(line)
    _flush()

    if not has_subheadings:
        return [("", piece) for piece in chunk_text(cleaned, chunk_size, chunk_overlap)]

    results: list[tuple[str, str]] = []
    for section, body in sections:
        prefix = f"【{section}】\n" if section else ""
        max_body = max(120, chunk_size - len(prefix))
        effective_overlap = min(chunk_overlap, max(0, max_body // 4))
        if len(body) <= max_body:
            results.append((section, f"{prefix}{body}"))
        else:
            for piece in chunk_text(body, chunk_size=max_body, chunk_overlap=effective_overlap):
                results.append((section, f"{prefix}{piece}"))
    return results


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """Split text into overlapping chunks, preferring natural paragraph/sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)
    min_break_offset = max(1, chunk_size // 2)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            window = cleaned[start:end]
            split_at = -1
            for sep in ("\n\n", "\n", "。", ". ", "! ", "? ", " "):
                idx = window.rfind(sep)
                if idx >= min_break_offset:
                    split_at = start + idx + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def load_document_text(path: str | Path) -> str:
    """Load plain text from a `.md`, `.txt`, or `.pdf` file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Document path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return file_path.read_text(encoding="utf-8")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading PDF documents requires 'pypdf'. Install it with `pip install pypdf`."
            ) from exc

        reader = PdfReader(str(file_path))
        pages: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append(extracted.strip())
        return "\n\n".join(pages)

    raise ValueError(
        f"Unsupported document extension '{suffix}'. Supported formats: .md, .txt, .pdf."
    )


def load_document(path: str | Path) -> tuple[str, str]:
    """Load a document file and return `(title, content)`."""
    file_path = Path(path)
    text = load_document_text(file_path)
    title = file_path.stem
    if file_path.suffix.lower() in {".md", ".markdown"}:
        _, body = parse_markdown_frontmatter(text)
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                heading = stripped[2:].strip()
                if heading:
                    title = heading
                break
    return title, text


class DocumentChunk(BaseModel):
    """A single indexed chunk belonging to a knowledge base document."""

    chunk_id: str
    doc_id: str
    title: str
    content: str
    chunk_index: int = 0
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    """A ranked vector search hit."""

    chunk: DocumentChunk
    score: float


class DocumentInfo(BaseModel):
    """Summary metadata for a document stored in the knowledge base."""

    doc_id: str
    title: str
    source: str = ""
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute exact cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class BaseEmbedder(ABC):
    """Abstract async text embedder."""

    dimension: int = 0

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into float vectors."""

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        vectors = await self.embed_texts([text])
        return vectors[0] if vectors else []


class OpenAICompatibleEmbedder(BaseEmbedder):
    """Async embedder calling an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        timeout_seconds: float = 30.0,
        dimension: int = 1536,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.model = model
        self.dimension = dimension
        if client is not None:
            self._client = client
        else:
            self._client = AsyncOpenAI(
                api_key=api_key or "not-set",
                base_url=base_url or None,
                timeout=timeout_seconds,
            )

    async def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        step = max(1, batch_size)
        for start in range(0, len(texts), step):
            batch = texts[start : start + step]
            response = await self._client.embeddings.create(model=self.model, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors = [list(item.embedding) for item in ordered]
            all_vectors.extend(vectors)
        if all_vectors:
            self.dimension = len(all_vectors[0])
        return all_vectors


class HashEmbedder(BaseEmbedder):
    """Deterministic lightweight bag-of-ngrams embedder for 100% offline use and tests."""

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _extract_features(self, text: str) -> list[str]:
        lowered = text.lower().strip()
        if not lowered:
            return []
        features: list[str] = []
        for token in _WORD_RE.findall(lowered):
            if token.isascii():
                features.append(f"w:{token}")
                if len(token) >= 3:
                    for i in range(len(token) - 2):
                        features.append(f"c3:{token[i : i + 3]}")
            else:
                # CJK character unigrams and bigrams
                for ch in token:
                    features.append(f"zh1:{ch}")
                for i in range(len(token) - 1):
                    features.append(f"zh2:{token[i : i + 2]}")
        return features

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        features = self._extract_features(text)
        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest[:4], "little")
            bucket = raw_int % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 2.0 if feat.startswith(("w:", "zh2:")) else 1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class BaseVectorStore(ABC):
    """Pluggable async vector store interface."""

    @abstractmethod
    async def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Insert or update chunks and their embedding vectors."""

    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        query_text: str = "",
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return top-k chunks ranked by similarity."""

    @abstractmethod
    async def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to `doc_id`; return deleted chunk count."""

    @abstractmethod
    async def list_documents(self) -> list[DocumentInfo]:
        """List all indexed documents and their chunk counts."""


class InMemoryVectorStore(BaseVectorStore):
    """Zero-dependency in-memory vector store using exact cosine similarity."""

    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._doc_created: dict[str, datetime] = {}

    async def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")
        now = datetime.now(UTC)
        for chunk, vec in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = list(vec)
            self._doc_created.setdefault(chunk.doc_id, now)

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        query_text: str = "",
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        del query_text
        if top_k <= 0 or not self._chunks:
            return []
        scored: list[SearchResult] = []
        for chunk_id, chunk in self._chunks.items():
            if not _matches_filters(chunk.metadata, filters):
                continue
            vec = self._vectors.get(chunk_id)
            if vec is None:
                continue
            score = cosine_similarity(query_embedding, vec)
            scored.append(SearchResult(chunk=chunk, score=round(score, 6)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    async def delete_document(self, doc_id: str) -> int:
        to_delete = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        for cid in to_delete:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
        if to_delete:
            self._doc_created.pop(doc_id, None)
        return len(to_delete)

    async def list_documents(self) -> list[DocumentInfo]:
        grouped: dict[str, dict[str, Any]] = {}
        for chunk in self._chunks.values():
            entry = grouped.get(chunk.doc_id)
            if entry is None:
                grouped[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "chunk_count": 1,
                    "created_at": self._doc_created.get(chunk.doc_id, datetime.now(UTC)),
                }
            else:
                entry["chunk_count"] += 1
        return [DocumentInfo(**item) for item in grouped.values()]


class ChromaVectorStore(BaseVectorStore):
    """Optional ChromaDB persistent vector store (`[rag]` extra)."""

    def __init__(
        self,
        *,
        persist_dir: str = "./data/chroma",
        collection_name: str = "ggmate_wiki",
        client: Any = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        if client is not None:
            self._client = client
        else:
            try:
                import chromadb  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "ChromaVectorStore requires 'chromadb'. Install the `[rag]` extra."
                ) from exc
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=persist_dir)

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    async def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "metadata_json": json.dumps(c.metadata, ensure_ascii=False),
            }
            for c in chunks
        ]
        await asyncio.to_thread(
            self._collection.upsert,
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        query_text: str = "",
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        del query_text
        if top_k <= 0:
            return []
        fetch_k = top_k * 4 if filters else top_k
        raw = await asyncio.to_thread(
            self._collection.query,
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )
        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for cid, content, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list, strict=False
        ):
            meta = meta or {}
            extra_meta: dict[str, Any] = {}
            raw_meta_json = meta.get("metadata_json")
            if isinstance(raw_meta_json, str) and raw_meta_json:
                try:
                    extra_meta = json.loads(raw_meta_json)
                except json.JSONDecodeError:
                    extra_meta = {}
            if not _matches_filters(extra_meta, filters):
                continue
            chunk = DocumentChunk(
                chunk_id=str(cid),
                doc_id=str(meta.get("doc_id", "")),
                title=str(meta.get("title", "")),
                content=str(content or ""),
                chunk_index=int(meta.get("chunk_index", 0)),
                source=str(meta.get("source", "")),
                metadata=extra_meta,
            )
            score = round(1.0 - float(dist), 6) if dist is not None else 0.0
            results.append(SearchResult(chunk=chunk, score=score))
            if len(results) >= top_k:
                break
        return results

    async def delete_document(self, doc_id: str) -> int:
        existing = await asyncio.to_thread(
            self._collection.get,
            where={"doc_id": doc_id},
            include=[],
        )
        ids = existing.get("ids") or []
        if not ids:
            return 0
        await asyncio.to_thread(self._collection.delete, ids=ids)
        return len(ids)

    async def list_documents(self) -> list[DocumentInfo]:
        existing = await asyncio.to_thread(self._collection.get, include=["metadatas"])
        metas = existing.get("metadatas") or []
        grouped: dict[str, dict[str, Any]] = {}
        for meta in metas:
            if not isinstance(meta, dict):
                continue
            doc_id = str(meta.get("doc_id", ""))
            if not doc_id:
                continue
            entry = grouped.get(doc_id)
            if entry is None:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(meta.get("title", "")),
                    "source": str(meta.get("source", "")),
                    "chunk_count": 1,
                }
            else:
                entry["chunk_count"] += 1
        return [DocumentInfo(**item) for item in grouped.values()]


class PgVectorStore(BaseVectorStore):
    """Optional PostgreSQL + pgvector backend using SQLAlchemy async."""

    def __init__(
        self,
        *,
        database_url: str = "",
        table_name: str = "rag_document_chunks",
        dimension: int = 1536,
        engine: Any = None,
    ) -> None:
        try:
            import pgvector.sqlalchemy  # noqa: F401  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PgVectorStore requires 'pgvector'. Install it with `pip install pgvector`."
            ) from exc

        from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
            raise ValueError(f"Invalid SQL table name: {table_name!r}")

        self.table_name = table_name
        self.dimension = int(dimension)
        if engine is not None:
            self._engine: AsyncEngine = engine
        else:
            if not database_url:
                raise ValueError("PgVectorStore requires either `database_url` or `engine`.")
            self._engine = create_async_engine(database_url, future=True)

    async def ensure_schema(self) -> None:
        """Create the `vector` extension and chunks table if they do not exist."""
        from sqlalchemy import text

        async with self._engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL DEFAULT 0,
                        source TEXT NOT NULL DEFAULT '',
                        metadata_json TEXT NOT NULL DEFAULT '{{}}',
                        embedding vector({self.dimension}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_doc_id "
                    f"ON {self.table_name} (doc_id)"
                )
            )

    @staticmethod
    def _vec_literal(vector: list[float]) -> str:
        return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"

    async def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")

        from sqlalchemy import text

        stmt = text(
            f"""
            INSERT INTO {self.table_name}
                (chunk_id, doc_id, title, content, chunk_index, source, metadata_json, embedding)
            VALUES
                (:chunk_id, :doc_id, :title, :content, :chunk_index, :source, :metadata_json,
                 CAST(:embedding AS vector))
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                title = EXCLUDED.title,
                content = EXCLUDED.content,
                chunk_index = EXCLUDED.chunk_index,
                source = EXCLUDED.source,
                metadata_json = EXCLUDED.metadata_json,
                embedding = EXCLUDED.embedding
            """
        )
        async with self._engine.begin() as conn:
            for chunk, vec in zip(chunks, embeddings, strict=True):
                await conn.execute(
                    stmt,
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "title": chunk.title,
                        "content": chunk.content,
                        "chunk_index": chunk.chunk_index,
                        "source": chunk.source,
                        "metadata_json": json.dumps(chunk.metadata, ensure_ascii=False),
                        "embedding": self._vec_literal(vec),
                    },
                )

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        query_text: str = "",
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        del query_text
        if top_k <= 0:
            return []
        from sqlalchemy import text

        fetch_k = int(top_k) * 4 if filters else int(top_k)
        stmt = text(
            f"""
            SELECT
                chunk_id, doc_id, title, content, chunk_index, source, metadata_json,
                1 - (embedding <=> CAST(:qvec AS vector)) AS score
            FROM {self.table_name}
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :top_k
            """
        )
        async with self._engine.connect() as conn:
            rows = (
                await conn.execute(
                    stmt,
                    {"qvec": self._vec_literal(query_embedding), "top_k": fetch_k},
                )
            ).mappings().all()

        results: list[SearchResult] = []
        for row in rows:
            extra_meta: dict[str, Any] = {}
            raw_json = row.get("metadata_json") or "{}"
            try:
                extra_meta = json.loads(raw_json)
            except json.JSONDecodeError:
                extra_meta = {}
            if not _matches_filters(extra_meta, filters):
                continue
            chunk = DocumentChunk(
                chunk_id=str(row["chunk_id"]),
                doc_id=str(row["doc_id"]),
                title=str(row["title"]),
                content=str(row["content"]),
                chunk_index=int(row["chunk_index"]),
                source=str(row["source"] or ""),
                metadata=extra_meta,
            )
            results.append(SearchResult(chunk=chunk, score=round(float(row["score"]), 6)))
            if len(results) >= top_k:
                break
        return results

    async def delete_document(self, doc_id: str) -> int:
        from sqlalchemy import text

        stmt = text(f"DELETE FROM {self.table_name} WHERE doc_id = :doc_id")
        async with self._engine.begin() as conn:
            res = await conn.execute(stmt, {"doc_id": doc_id})
            return int(res.rowcount or 0)

    async def list_documents(self) -> list[DocumentInfo]:
        from sqlalchemy import text

        stmt = text(
            f"""
            SELECT doc_id, MAX(title) AS title, MAX(source) AS source,
                   COUNT(*) AS chunk_count, MIN(created_at) AS created_at
            FROM {self.table_name}
            GROUP BY doc_id
            ORDER BY MIN(created_at) DESC
            """
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(stmt)).mappings().all()

        return [
            DocumentInfo(
                doc_id=str(r["doc_id"]),
                title=str(r["title"] or ""),
                source=str(r["source"] or ""),
                chunk_count=int(r["chunk_count"] or 0),
                created_at=r["created_at"] or datetime.now(UTC),
            )
            for r in rows
        ]


class MilvusVectorStore(BaseVectorStore):
    """Optional Milvus vector store (`[milvus]` extra), supporting Standalone and Milvus Lite.

    When `hybrid_bm25=True` (default, requires Milvus 2.5+), collections are created with a
    native BM25 full-text function (`chinese` analyzer) alongside the dense vector field, and
    queries execute `hybrid_search` with `RRFRanker` fusion.
    """

    _OUTPUT_FIELDS = [
        "doc_id",
        "title",
        "content",
        "chunk_index",
        "source",
        "metadata_json",
    ]

    def __init__(
        self,
        *,
        uri: str = "http://127.0.0.1:19530",
        token: str = "",
        db_name: str = "default",
        collection_name: str = "ggmate_wiki",
        dimension: int | None = None,
        hybrid_bm25: bool = True,
        client: Any = None,
    ) -> None:
        self.uri = uri
        self.token = token
        self.db_name = db_name
        self.collection_name = collection_name
        self.dimension = dimension
        self.hybrid_bm25 = hybrid_bm25 and not uri.endswith(".db")
        if client is not None:
            self._client = client
        else:
            try:
                from pymilvus import MilvusClient  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "MilvusVectorStore requires 'pymilvus'. Install the `[milvus]` extra."
                ) from exc
            kwargs: dict[str, Any] = {"uri": uri}
            if token:
                kwargs["token"] = token
            if db_name and not uri.endswith(".db"):
                kwargs["db_name"] = db_name
            self._client = MilvusClient(**kwargs)

        self._collection_ready = False

    def _ensure_collection_sync(self, dimension: int) -> None:
        if self._collection_ready:
            return
        if not self._client.has_collection(self.collection_name):
            if self.hybrid_bm25 and hasattr(self._client, "create_schema"):
                from pymilvus import (  # type: ignore[import-not-found]
                    DataType,
                    Function,
                    FunctionType,
                )

                schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
                schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
                schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
                schema.add_field("title", DataType.VARCHAR, max_length=512)
                schema.add_field("content", DataType.VARCHAR, max_length=65535)
                schema.add_field(
                    "search_text",
                    DataType.VARCHAR,
                    max_length=65535,
                    enable_analyzer=True,
                    analyzer_params={"type": "chinese"},
                )
                schema.add_field("chunk_index", DataType.INT64)
                schema.add_field("source", DataType.VARCHAR, max_length=512)
                schema.add_field("metadata_json", DataType.VARCHAR, max_length=8192)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dimension)
                schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
                schema.add_function(
                    Function(
                        name="bm25_fn",
                        function_type=FunctionType.BM25,
                        input_field_names=["search_text"],
                        output_field_names=["sparse_vector"],
                    )
                )

                index_params = self._client.prepare_index_params()
                index_params.add_index(
                    field_name="vector",
                    index_type="AUTOINDEX",
                    metric_type="COSINE",
                )
                index_params.add_index(
                    field_name="sparse_vector",
                    index_type="SPARSE_INVERTED_INDEX",
                    metric_type="BM25",
                )

                self._client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema,
                    index_params=index_params,
                )
            else:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    dimension=dimension,
                    primary_field_name="chunk_id",
                    id_type="string",
                    max_length=128,
                    vector_field_name="vector",
                    metric_type="COSINE",
                    auto_id=False,
                )
        self._collection_ready = True

    def _has_collection_sync(self) -> bool:
        if self._collection_ready:
            return True
        exists = bool(self._client.has_collection(self.collection_name))
        if exists:
            self._collection_ready = True
        return exists

    async def reset_collection(self) -> None:
        """Drop the Milvus collection so a full rebuild starts cleanly without stale chunks."""
        def _drop() -> None:
            if self._client.has_collection(self.collection_name):
                self._client.drop_collection(self.collection_name)
            self._collection_ready = False

        await asyncio.to_thread(_drop)

    async def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")

        dim = len(embeddings[0]) if embeddings else (self.dimension or 1536)
        await asyncio.to_thread(self._ensure_collection_sync, dim)

        rows = []
        for c, vec in zip(chunks, embeddings, strict=True):
            meta_copy = dict(c.metadata)
            meta_json = json.dumps(meta_copy, ensure_ascii=False)
            if len(meta_json.encode("utf-8")) > 8000 and isinstance(
                meta_copy.get("parent_content"), str
            ):
                # Trim parent_content safely to stay under Milvus 8192-byte VARCHAR limit
                pc = meta_copy["parent_content"]
                while len(meta_json.encode("utf-8")) > 7800 and len(pc) > 200:
                    pc = pc[: int(len(pc) * 0.85)]
                    meta_copy["parent_content"] = pc
                    meta_json = json.dumps(meta_copy, ensure_ascii=False)
            row: dict[str, Any] = {
                "chunk_id": c.chunk_id,
                "vector": list(vec),
                "doc_id": c.doc_id,
                "title": c.title,
                "content": c.content,
                "search_text": f"{c.title}\n{c.content}",
                "chunk_index": c.chunk_index,
                "source": c.source,
                "metadata_json": meta_json,
            }
            for key in ("game", "category", "entity_name", "section"):
                val = c.metadata.get(key)
                if isinstance(val, str) and val:
                    row[key] = val
            rows.append(row)
        await asyncio.to_thread(
            self._client.upsert,
            collection_name=self.collection_name,
            data=rows,
        )

    def _search_sync(
        self,
        query_embedding: list[float],
        top_k: int,
        query_text: str,
        filter_expr: str = "",
    ) -> list[Any]:
        clean_text = query_text.strip()
        if self.hybrid_bm25 and clean_text and hasattr(self._client, "hybrid_search"):
            try:
                from pymilvus import (  # type: ignore[import-not-found]
                    AnnSearchRequest,
                    RRFRanker,
                )

                candidate_k = max(top_k * 2, 10)
                dense_kwargs: dict[str, Any] = {
                    "data": [list(query_embedding)],
                    "anns_field": "vector",
                    "param": {"metric_type": "COSINE"},
                    "limit": candidate_k,
                }
                bm25_kwargs: dict[str, Any] = {
                    "data": [clean_text],
                    "anns_field": "sparse_vector",
                    "param": {"metric_type": "BM25"},
                    "limit": candidate_k,
                }
                if filter_expr:
                    dense_kwargs["expr"] = filter_expr
                    bm25_kwargs["expr"] = filter_expr
                dense_req = AnnSearchRequest(**dense_kwargs)
                bm25_req = AnnSearchRequest(**bm25_kwargs)
                return self._client.hybrid_search(
                    collection_name=self.collection_name,
                    reqs=[dense_req, bm25_req],
                    ranker=RRFRanker(k=60),
                    limit=top_k,
                    output_fields=self._OUTPUT_FIELDS,
                    consistency_level="Strong",
                )
            except Exception as exc:
                logger.warning(
                    "Milvus hybrid_search unavailable (%s); falling back to dense search.",
                    exc,
                )

        search_kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [list(query_embedding)],
            "anns_field": "vector",
            "limit": top_k,
            "output_fields": self._OUTPUT_FIELDS,
            "consistency_level": "Strong",
        }
        if filter_expr:
            search_kwargs["filter"] = filter_expr
        return self._client.search(**search_kwargs)

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        query_text: str = "",
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        if not await asyncio.to_thread(self._has_collection_sync):
            return []

        filter_expr = _build_milvus_filter(filters)
        raw = await asyncio.to_thread(
            self._search_sync, query_embedding, top_k, query_text, filter_expr
        )
        hits = raw[0] if raw else []
        results: list[SearchResult] = []
        for hit in hits:
            entity = hit.get("entity") or {}
            extra_meta: dict[str, Any] = {}
            raw_meta_json = entity.get("metadata_json")
            if isinstance(raw_meta_json, str) and raw_meta_json:
                try:
                    extra_meta = json.loads(raw_meta_json)
                except json.JSONDecodeError:
                    extra_meta = {}
            chunk = DocumentChunk(
                chunk_id=str(hit.get("id", "")),
                doc_id=str(entity.get("doc_id", "")),
                title=str(entity.get("title", "")),
                content=str(entity.get("content", "")),
                chunk_index=int(entity.get("chunk_index", 0)),
                source=str(entity.get("source", "")),
                metadata=extra_meta,
            )
            dist = hit.get("distance")
            score = round(float(dist), 6) if dist is not None else 0.0
            results.append(SearchResult(chunk=chunk, score=score))
        return results

    async def delete_document(self, doc_id: str) -> int:
        if not await asyncio.to_thread(self._has_collection_sync):
            return 0
        expr = f"doc_id == {json.dumps(doc_id)}"
        existing = await asyncio.to_thread(
            self._client.query,
            collection_name=self.collection_name,
            filter=expr,
            output_fields=["chunk_id"],
            limit=16384,
            consistency_level="Strong",
        )
        if not existing:
            return 0
        await asyncio.to_thread(
            self._client.delete,
            collection_name=self.collection_name,
            filter=expr,
        )
        return len(existing)

    async def list_documents(self) -> list[DocumentInfo]:
        if not await asyncio.to_thread(self._has_collection_sync):
            return []
        rows = await asyncio.to_thread(
            self._client.query,
            collection_name=self.collection_name,
            filter='chunk_id != ""',
            output_fields=["doc_id", "title", "source"],
            limit=16384,
            consistency_level="Strong",
        )
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows or []:
            doc_id = str(row.get("doc_id", ""))
            if not doc_id:
                continue
            entry = grouped.get(doc_id)
            if entry is None:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(row.get("title", "")),
                    "source": str(row.get("source", "")),
                    "chunk_count": 1,
                }
            else:
                entry["chunk_count"] += 1
        return [DocumentInfo(**item) for item in grouped.values()]


def _sigmoid(x: float) -> float:
    clamped = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


class BaseReranker(ABC):
    """Abstract cross-encoder reranker interface returning per-document relevance scores."""

    @abstractmethod
    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        """Return (doc_index, relevance_score_0_to_1) sorted by score descending."""


class OpenAICompatibleReranker(BaseReranker):
    """HTTP reranker compatible with llama.cpp /v1/rerank, Jina, Cohere, and SiliconFlow."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "bge-reranker-v2-m3",
        api_key: str = "",
        timeout_seconds: float = 8.0,
        score_mode: str = "auto",
    ) -> None:
        clean = base_url.rstrip("/")
        if clean.endswith("/rerank"):
            self.endpoint = clean
        elif clean.endswith("/v1"):
            self.endpoint = f"{clean}/rerank"
        else:
            self.endpoint = f"{clean}/v1/rerank"
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.score_mode = (score_mode or "auto").strip().lower()
        host = (urlparse(self.endpoint).hostname or "").lower()
        self._trust_env = host not in {"127.0.0.1", "localhost", "::1"}

    def _normalize_scores(self, pairs: list[tuple[int, float]]) -> list[tuple[int, float]]:
        if not pairs:
            return []
        if self.score_mode == "raw":
            return pairs
        apply_sigmoid = self.score_mode == "sigmoid" or any(
            score < 0.0 or score > 1.0 for _, score in pairs
        )
        if not apply_sigmoid:
            return pairs
        return [(idx, _sigmoid(score)) for idx, score in pairs]

    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        if not query.strip() or not documents:
            return []
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
        }
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            trust_env=self._trust_env,
        ) as client:
            resp = await client.post(self.endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        raw_results = data.get("results") or data.get("data") or []
        pairs: list[tuple[int, float]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            score = item.get("relevance_score", item.get("score"))
            if isinstance(idx, int) and 0 <= idx < len(documents) and isinstance(score, (int, float)):
                pairs.append((idx, float(score)))
        normalized = self._normalize_scores(pairs)
        normalized.sort(key=lambda pair: pair[1], reverse=True)
        return normalized


class KnowledgeBase:
    """High-level RAG knowledge base orchestrating chunking, embedding, and vector storage."""

    def __init__(
        self,
        *,
        store: BaseVectorStore | None = None,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        config: RAGConfig | None = None,
        doc_store: KBDocumentStore | None = None,
        observability: ObservabilityManager | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.store: BaseVectorStore = store or InMemoryVectorStore()
        self.embedder: BaseEmbedder = embedder or HashEmbedder()
        self.reranker: BaseReranker | None = reranker
        self.doc_store: KBDocumentStore | None = doc_store
        self.observability = observability or ObservabilityManager()

    @classmethod
    def from_config(
        cls,
        config: RAGConfig,
        *,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        database_url: str = "",
        doc_store: KBDocumentStore | None = None,
        observability: ObservabilityManager | None = None,
    ) -> KnowledgeBase:
        resolved_emb_base = config.embedding_base_url or base_url
        resolved_emb_key = (
            config.embedding_api_key
            if config.embedding_api_key
            else ("" if config.embedding_base_url else api_key)
        )
        resolved_dim = config.embedding_dimension or 1536

        embedder: BaseEmbedder
        if resolved_emb_key or config.embedding_base_url:
            embedder = OpenAICompatibleEmbedder(
                api_key=resolved_emb_key,
                base_url=resolved_emb_base,
                model=config.embedding_model,
                dimension=resolved_dim,
            )
        else:
            embedder = HashEmbedder()

        store: BaseVectorStore
        backend = (config.backend or "memory").lower()
        if backend == "chroma":
            try:
                store = ChromaVectorStore(persist_dir=config.persist_dir)
            except ImportError:
                logger.warning(
                    "chromadb not installed; falling back to InMemoryVectorStore for RAG."
                )
                store = InMemoryVectorStore()
        elif backend == "pgvector":
            try:
                store = PgVectorStore(
                    database_url=database_url,
                    dimension=embedder.dimension or 1536,
                )
            except (ImportError, ValueError) as exc:
                logger.warning(
                    "PgVectorStore unavailable (%s); falling back to InMemoryVectorStore.",
                    exc,
                )
                store = InMemoryVectorStore()
        elif backend == "milvus":
            try:
                store = MilvusVectorStore(
                    uri=config.milvus_uri,
                    token=config.milvus_token,
                    db_name=config.milvus_db_name,
                    collection_name=config.milvus_collection,
                    dimension=embedder.dimension or 1536,
                    hybrid_bm25=config.milvus_hybrid_bm25,
                )
            except Exception as exc:
                logger.warning(
                    "MilvusVectorStore unavailable (%s); falling back to InMemoryVectorStore.",
                    exc,
                )
                store = InMemoryVectorStore()
        else:
            store = InMemoryVectorStore()

        reranker: BaseReranker | None = None
        if config.rerank_enabled and config.rerank_base_url:
            reranker = OpenAICompatibleReranker(
                base_url=config.rerank_base_url,
                model=config.rerank_model,
                api_key=config.rerank_api_key,
                timeout_seconds=config.rerank_timeout_seconds,
                score_mode=config.rerank_score_mode,
            )

        return cls(
            store=store,
            embedder=embedder,
            reranker=reranker,
            config=config,
            doc_store=doc_store,
            observability=observability,
        )

    async def add_text(
        self,
        title: str,
        content: str,
        *,
        source: str = "",
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        raw_content: str | None = None,
        content_hash: str | None = None,
        replace: bool = True,
    ) -> DocumentInfo:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Document title must not be empty")

        fm_meta, body = parse_markdown_frontmatter(content)
        merged_meta: dict[str, Any] = {**fm_meta, **(metadata or {})}
        if "entity_name" not in merged_meta:
            entity = merged_meta.get("character") or merged_meta.get("name") or ""
            if entity:
                merged_meta["entity_name"] = entity

        cat = str(merged_meta.get("category", "")).strip().lower()
        use_parent_child = bool(self.config.parent_child_enabled)
        if use_parent_child:
            if cat in NARRATIVE_CATEGORIES:
                parent_size = max(self.config.parent_chunk_size, 1000)
                parent_overlap = max(self.config.parent_chunk_overlap, 120)
            else:
                parent_size = max(self.config.chunk_size, 750)
                parent_overlap = max(self.config.chunk_overlap, 80)
            parent_sections = chunk_markdown(
                body,
                chunk_size=parent_size,
                chunk_overlap=min(parent_overlap, max(0, parent_size // 4)),
            )
        else:
            if cat in NARRATIVE_CATEGORIES:
                eff_chunk_size = max(self.config.chunk_size, 850)
                eff_chunk_overlap = max(self.config.chunk_overlap, 100)
            else:
                eff_chunk_size = self.config.chunk_size
                eff_chunk_overlap = self.config.chunk_overlap
            parent_sections = chunk_markdown(
                body,
                chunk_size=eff_chunk_size,
                chunk_overlap=eff_chunk_overlap,
            )

        if not parent_sections:
            raise ValueError("Document content must not be empty")

        resolved_doc_id = doc_id or uuid4().hex[:12]
        if replace and doc_id:
            await self.store.delete_document(resolved_doc_id)

        chunks: list[DocumentChunk] = []
        child_size = max(120, self.config.child_chunk_size)
        child_overlap = min(max(0, self.config.child_chunk_overlap), child_size // 3)
        chunk_idx = 0

        for p_idx, (section, parent_text) in enumerate(parent_sections):
            parent_id = f"{resolved_doc_id}:p{p_idx}"
            if use_parent_child and len(parent_text) > child_size + 80:
                prefix = f"【{section}】\n" if section else ""
                inner_text = (
                    parent_text[len(prefix) :]
                    if prefix and parent_text.startswith(prefix)
                    else parent_text
                )
                sub_max = max(100, child_size - len(prefix))
                sub_overlap = min(child_overlap, max(0, sub_max // 3))
                child_pieces = chunk_text(
                    inner_text,
                    chunk_size=sub_max,
                    chunk_overlap=sub_overlap,
                )
                capped_parent = parent_text[:1800]
                for piece in child_pieces:
                    child_text = f"{prefix}{piece}" if prefix else piece
                    chunk_meta = dict(merged_meta)
                    if section:
                        chunk_meta["section"] = section
                    chunk_meta["parent_id"] = parent_id
                    chunk_meta["parent_content"] = capped_parent
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{resolved_doc_id}:{chunk_idx}",
                            doc_id=resolved_doc_id,
                            title=clean_title,
                            content=child_text,
                            chunk_index=chunk_idx,
                            source=source,
                            metadata=chunk_meta,
                        )
                    )
                    chunk_idx += 1
            else:
                chunk_meta = dict(merged_meta)
                if section:
                    chunk_meta["section"] = section
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{resolved_doc_id}:{chunk_idx}",
                        doc_id=resolved_doc_id,
                        title=clean_title,
                        content=parent_text,
                        chunk_index=chunk_idx,
                        source=source,
                        metadata=chunk_meta,
                    )
                )
                chunk_idx += 1
        # Embed title + content together so title keywords boost retrieval recall.
        embed_inputs = [f"{clean_title}\n{c.content}" for c in chunks]
        embeddings = await self.embedder.embed_texts(embed_inputs)
        await self.store.upsert(chunks, embeddings)

        if self.doc_store is not None:
            canonical_raw = content if raw_content is None else raw_content
            resolved_hash = (
                content_hash
                if content_hash
                else hashlib.sha256(canonical_raw.encode("utf-8")).hexdigest()
            )
            await self.doc_store.upsert_document(
                doc_id=resolved_doc_id,
                title=clean_title,
                raw_content=canonical_raw,
                content_hash=resolved_hash,
                source=source,
                source_url=str(merged_meta.get("source", "")),
                game=str(merged_meta.get("game", "")),
                category=str(merged_meta.get("category", "")),
                entity_name=str(merged_meta.get("entity_name", "")),
                metadata=merged_meta,
                chunk_count=len(chunks),
            )

        return DocumentInfo(
            doc_id=resolved_doc_id,
            title=clean_title,
            source=source,
            chunk_count=len(chunks),
        )

    async def add_file(
        self,
        path: str | Path,
        *,
        title: str | None = None,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        file_path = Path(path)
        detected_title, text = load_document(file_path)
        final_title = (title or "").strip() or detected_title
        return await self.add_text(
            final_title,
            text,
            source=str(file_path),
            doc_id=doc_id,
            metadata=metadata,
            raw_content=text,
        )

    async def list_documents(self) -> list[DocumentInfo]:
        if self.doc_store is not None:
            records = await self.doc_store.list_documents()
            return [
                DocumentInfo(
                    doc_id=r.doc_id,
                    title=r.title,
                    source=r.source,
                    chunk_count=r.chunk_count,
                    created_at=r.created_at,
                )
                for r in records
            ]
        return await self.store.list_documents()

    async def delete_document(self, doc_id: str) -> bool:
        clean_id = doc_id.strip()
        deleted_chunks = await self.store.delete_document(clean_id)
        deleted_doc = False
        if self.doc_store is not None:
            deleted_doc = await self.doc_store.delete_document(clean_id)
        return deleted_chunks > 0 or deleted_doc

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        scope: str = "all",
        game: str = "",
        categories: list[str] | tuple[str, ...] | None = None,
    ) -> list[SearchResult]:
        clean_query = query.strip()
        if not clean_query:
            return []
        k = self.config.top_k if top_k is None else top_k
        filters: dict[str, Any] = {}
        clean_game = _normalize_game(game) if game else ""
        if clean_game:
            filters["game"] = clean_game
        if categories:
            filters["categories"] = list(categories)
        else:
            clean_scope = (scope or "all").strip().lower()
            mapped = SCOPE_TO_CATEGORIES.get(clean_scope)
            if mapped:
                filters["categories"] = list(mapped)
        with self.observability.span(
            "rag.search",
            as_type="retriever",
            input={
                "query": clean_query,
                "top_k": k,
                "scope": scope,
                "game": clean_game,
                "filters": filters or None,
            },
            metadata={
                "parent_child_enabled": bool(self.config.parent_child_enabled),
                "rerank_enabled": self.reranker is not None,
            },
        ) as rag_obs:
            t0 = time.perf_counter()
            query_vec = await self.embedder.embed_query(clean_query)
            embed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            fetch_k = min(max(k * 3, 12), 40) if self.config.parent_child_enabled else k
            if self.reranker is not None:
                fetch_k = min(max(fetch_k, self.config.rerank_top_n), 50)
            t1 = time.perf_counter()
            raw_hits = await self.store.search(
                query_vec,
                top_k=fetch_k,
                query_text=clean_query,
                filters=filters or None,
            )
            store_search_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            rerank_ms: float | None = None
            rerank_dropped = 0
            rerank_top_score: float | None = None
            rerank_error: str | None = None
            candidate_hits = raw_hits
            if self.reranker is not None and raw_hits:
                t2 = time.perf_counter()
                try:
                    docs_for_rerank = [
                        (
                            f"{h.chunk.title}\n{h.chunk.content}"
                            if h.chunk.title
                            else h.chunk.content
                        )[:1200]
                        for h in raw_hits
                    ]
                    ranked = await self.reranker.rerank(clean_query, docs_for_rerank)
                    rerank_ms = round((time.perf_counter() - t2) * 1000.0, 2)
                    if ranked:
                        rerank_top_score = round(ranked[0][1], 4)
                        min_score = float(self.config.rerank_min_score)
                        filtered: list[SearchResult] = []
                        for idx, score in ranked:
                            if score < min_score:
                                rerank_dropped += 1
                                continue
                            orig = raw_hits[idx]
                            filtered.append(SearchResult(chunk=orig.chunk, score=score))
                        candidate_hits = filtered
                except Exception as exc:
                    rerank_ms = round((time.perf_counter() - t2) * 1000.0, 2)
                    rerank_error = str(exc)
                    logger.warning(
                        "Reranker failed (%s); falling back to vector store ranking.", exc
                    )

            if not self.config.parent_child_enabled:
                final_hits = candidate_hits[:k]
            else:
                promoted: list[SearchResult] = []
                seen_parents: set[str] = set()
                for hit in candidate_hits:
                    parent_id = str(hit.chunk.metadata.get("parent_id") or "")
                    dedup_key = parent_id or hit.chunk.chunk_id
                    if dedup_key in seen_parents:
                        continue
                    seen_parents.add(dedup_key)

                    parent_content = hit.chunk.metadata.get("parent_content")
                    if isinstance(parent_content, str) and parent_content.strip():
                        clean_meta = {
                            mk: mv
                            for mk, mv in hit.chunk.metadata.items()
                            if mk != "parent_content"
                        }
                        clean_meta["matched_child"] = hit.chunk.content
                        promoted_chunk = DocumentChunk(
                            chunk_id=hit.chunk.chunk_id,
                            doc_id=hit.chunk.doc_id,
                            title=hit.chunk.title,
                            content=parent_content,
                            chunk_index=hit.chunk.chunk_index,
                            source=hit.chunk.source,
                            metadata=clean_meta,
                        )
                        promoted.append(SearchResult(chunk=promoted_chunk, score=hit.score))
                    else:
                        promoted.append(hit)
                    if len(promoted) >= k:
                        break
                final_hits = promoted

            rag_obs.update(
                output={
                    "raw_child_hits": len(raw_hits),
                    "rerank_ms": rerank_ms,
                    "rerank_top_score": rerank_top_score,
                    "rerank_dropped": rerank_dropped,
                    "rerank_error": rerank_error,
                    "returned_count": len(final_hits),
                    "embed_ms": embed_ms,
                    "store_search_ms": store_search_ms,
                    "results": [
                        {
                            "doc_id": h.chunk.doc_id,
                            "title": h.chunk.title,
                            "category": str(h.chunk.metadata.get("category", "")),
                            "score": round(float(h.score), 4),
                            "matched_child": str(h.chunk.metadata.get("matched_child", ""))[:120],
                        }
                        for h in final_hits
                    ],
                }
            )
            return final_hits


class KBSearchInput(BaseModel):
    query: str = Field(min_length=1, description="Search query for the game wiki knowledge base")
    scope: Literal["all", "gameplay", "lore"] = Field(
        default="all",
        description=(
            "Knowledge domain filter: use 'gameplay' for builds/teams/weapons/artifacts/materials, "
            "'lore' for worldview/history/in-game books/character & item stories/lore analysis, "
            "or 'all' when uncertain."
        ),
    )
    game: str = Field(
        default="",
        description="Optional game filter: 'genshin' or 'hsr'",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Maximum number of snippets to return (default 4, max 8)",
    )


class KBFindImageInput(BaseModel):
    query: str = Field(
        min_length=1,
        description="Character name, alias, weapon, or topic to find a guide/infographic image for",
    )
    game: str = Field(
        default="",
        description="Optional game filter: 'genshin' or 'hsr'",
    )
    limit: int = Field(default=1, ge=1, le=3, description="Maximum number of images to attach")


_GAME_ALIASES: dict[str, str] = {
    "原神": "genshin",
    "ys": "genshin",
    "genshin": "genshin",
    "星铁": "hsr",
    "崩铁": "hsr",
    "sr": "hsr",
    "hsr": "hsr",
}

_MIME_TO_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _normalize_game(raw: str) -> str:
    return _GAME_ALIASES.get(raw.strip().lower(), raw.strip().lower())


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip()).strip("_.")
    return cleaned or f"img_{uuid4().hex[:8]}"


def _load_image_segment(record: KBImageRecord, base_dir: Path) -> MediaSegment | None:
    path = Path(record.file_path)
    if not path.is_file():
        candidate = base_dir / record.file_path
        if candidate.is_file():
            path = candidate
        else:
            logger.warning("KB image file missing on disk: %s", record.file_path)
            return None
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = record.mime_type or mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return MediaSegment.from_image(base64_data=b64, mime_type=mime)


class WikiRAGPlugin(BasePlugin):
    """Plugin exposing `kb_search`, `kb_find_image`, `/img`, and owner-only `/kb` commands."""

    name = "wiki_rag"
    version = "1.1.0"
    description = "Game Wiki RAG knowledge base search, infographic lookup, and owner-only management."

    def __init__(
        self,
        kb: KnowledgeBase | None = None,
        registry: PluginRegistry | None = None,
        image_store: KBImageStore | None = None,
        image_dir: str | Path = "./data/kb_images",
    ) -> None:
        super().__init__(registry=registry)
        self.kb = kb or KnowledgeBase()
        self.image_store = image_store
        self.image_dir = Path(image_dir)

    @tool(
        name="kb_find_image",
        description=(
            "Look up locally stored character guide infographics / build cards by character name "
            "or alias (e.g. '安娜丝塔夏', '冰神', '飞霄'). Matched images are automatically "
            "attached to the reply sent to the user. Use this when answering character build or "
            "team composition questions and a saved infographic may help."
        ),
        args_schema=KBFindImageInput,
    )
    async def kb_find_image(self, args: KBFindImageInput, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if self.image_store is None:
            return {"query": args.query, "count": 0, "images": [], "note": "Image store not enabled."}
        game = _normalize_game(args.game) if args.game else None
        records = await self.image_store.search_images(args.query, game=game, limit=args.limit)
        matched_meta: list[dict[str, Any]] = []
        outbound_images: list[dict[str, Any]] = []
        for rec in records:
            seg = _load_image_segment(rec, self.image_dir)
            attached = seg is not None
            if seg is not None:
                outbound_images.append(
                    {
                        "base64_data": seg.base64_data,
                        "mime_type": seg.mime_type or "image/jpeg",
                    }
                )
            matched_meta.append(
                {
                    "image_id": rec.image_id,
                    "title": rec.title,
                    "game": rec.game,
                    "entity_name": rec.entity_name,
                    "source": rec.source,
                    "version": rec.version,
                    "summary": rec.summary,
                    "attached": attached,
                }
            )
        result: dict[str, Any] = {
            "query": args.query,
            "count": len(matched_meta),
            "images": matched_meta,
        }
        if outbound_images:
            result["_outbound_images"] = outbound_images
        return result

    @command(
        "img",
        aliases=("图", "一图流"),
        help="Send a stored character guide infographic: #img <character_name>",
    )
    async def cmd_img(
        self,
        event: MessageEvent,
        args_text: str,
        ctx: ToolContext,
    ) -> OutboundMessage | str:
        del ctx
        query = args_text.strip()
        if not query:
            return "用法: #img <角色名或别称>，例如 #img 安娜丝塔夏"
        if self.image_store is None:
            return "当前未启用攻略图库。"
        records = await self.image_store.search_images(query, limit=1)
        if not records:
            return f"暂未收录「{query}」的攻略图。"
        rec = records[0]
        seg = _load_image_segment(rec, self.image_dir)
        if seg is None:
            return f"找到记录「{rec.title}」，但服务器上的图片文件不存在。"
        meta_parts = [p for p in (rec.source, rec.version) if p]
        caption = rec.title + (f"（{' / '.join(meta_parts)}）" if meta_parts else "")
        return OutboundMessage(
            platform=event.platform,
            bot_id=event.bot_id,
            chat_type=event.chat_type,
            channel_id=event.channel_id,
            user_id=event.user_id,
            reply_to_id=event.event_id,
            segments=[MediaSegment.from_text(caption), seg],
        )

    @tool(
        name="kb_search",
        description=(
            "Search the local game knowledge base for grounded guides, builds, materials "
            "(scope='gameplay') OR worldview, history, in-game books, character/weapon/artifact "
            "stories and lore (scope='lore'). Choose 'gameplay' for combat/build questions "
            "and 'lore' for story/worldview/book questions. Call at most 1-2 times per user "
            "question: if results are empty or irrelevant (e.g. community memes, player nicknames, "
            "or uncollected topics), DO NOT keep retrying with rephrased queries — immediately "
            "switch to web_search (if available) or answer directly."
        ),
        args_schema=KBSearchInput,
    )
    async def kb_search(self, args: KBSearchInput, ctx: ToolContext) -> dict[str, Any]:
        del ctx  # Read-only shared knowledge base
        hits = await self.kb.search(
            args.query,
            top_k=args.top_k,
            scope=args.scope,
            game=args.game,
        )
        formatted_results = []
        for h in hits:
            category = str(h.chunk.metadata.get("category", ""))
            formatted_results.append(
                {
                    "doc_id": h.chunk.doc_id,
                    "title": h.chunk.title,
                    "category": category,
                    "game": str(h.chunk.metadata.get("game", "")),
                    "source": h.chunk.source,
                    "chunk_index": h.chunk.chunk_index,
                    "score": round(float(h.score), 4),
                    "snippet": h.chunk.content,
                }
            )
        if not formatted_results:
            return {
                "query": args.query,
                "scope": args.scope,
                "game": args.game,
                "count": 0,
                "matched": False,
                "results": [],
                "context": "",
                "hint": (
                    "本地知识库未找到足够相关的内容。"
                    "请不要再用近义词反复调用 kb_search；如果已启用 web_search，请直接调用 web_search 联网搜索，"
                    "否则直接如实告知用户或基于常识简明作答。"
                ),
            }
        context_lines = []
        for item in formatted_results:
            cat_tag = f" | {item['category']}" if item["category"] else ""
            note = " [社区考据/非官方实锤]" if item["category"] == "lore_analysis" else ""
            context_lines.append(
                f"[{item['doc_id']} | {item['title']}{cat_tag}{note}] "
                f"(score={item['score']:.3f})\n{item['snippet']}"
            )
        return {
            "query": args.query,
            "scope": args.scope,
            "game": args.game,
            "count": len(formatted_results),
            "matched": True,
            "results": formatted_results,
            "context": "\n\n".join(context_lines),
        }

    @command(
        "kb",
        owner_only=True,
        help=(
            "Manage wiki knowledge base (owner only): "
            "#kb add|list|delete|search, #kb addimg|imgs|delimg"
        ),
    )
    async def cmd_kb(
        self,
        event: MessageEvent,
        args_text: str,
        ctx: ToolContext,
    ) -> str:
        del ctx
        raw = args_text.strip()
        if not raw:
            return (
                "Usage:\n"
                "- #kb add <title> | <content>\n"
                "- #kb list [keyword]\n"
                "- #kb delete <doc_id>\n"
                "- #kb search <query>\n"
                "- #kb addimg <game> <entity> [source] [version] [aliases=a,b] (attach image)\n"
                "- #kb imgs [keyword]\n"
                "- #kb delimg <image_id>"
            )

        parts = raw.split(maxsplit=1)
        subcmd = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if subcmd == "add":
            if "|" not in rest:
                return "Invalid syntax. Use: #kb add <title> | <content>"
            title, _, content = rest.partition("|")
            title = title.strip()
            content = content.strip()
            if not title or not content:
                return "Both title and content are required. Use: #kb add <title> | <content>"
            info = await self.kb.add_text(title, content, source="command:/kb")
            return (
                f"Added document '{info.title}' "
                f"(doc_id={info.doc_id}, chunks={info.chunk_count})."
            )

        if subcmd == "list":
            docs = await self.kb.list_documents()
            if not docs:
                return "Knowledge base is currently empty."
            if rest:
                kw = rest.lower()
                docs = [
                    d
                    for d in docs
                    if kw in d.doc_id.lower() or kw in d.title.lower() or kw in d.source.lower()
                ]
                if not docs:
                    return f"No documents matching '{rest}'."
            total_chunks = sum(d.chunk_count for d in docs)
            if len(docs) <= 30:
                lines = [f"Indexed documents ({len(docs)}, {total_chunks} chunks):"]
                for doc in docs:
                    lines.append(f"- {doc.doc_id} | {doc.title} ({doc.chunk_count} chunks)")
                return "\n".join(lines)

            prefix_counts: dict[str, int] = {}
            for doc in docs:
                prefix = doc.doc_id.split("/", 1)[0] if "/" in doc.doc_id else "other"
                prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
            lines = [f"Indexed documents ({len(docs)}, {total_chunks} chunks):"]
            for prefix, count in sorted(prefix_counts.items()):
                lines.append(f"- [{prefix}] {count} docs")
            lines.append("Sample (first 15, use `#kb list <keyword>` to filter):")
            for doc in docs[:15]:
                lines.append(f"- {doc.doc_id} | {doc.title} ({doc.chunk_count} chunks)")
            return "\n".join(lines)

        if subcmd == "delete":
            if not rest:
                return "Usage: #kb delete <doc_id>"
            deleted = await self.kb.delete_document(rest)
            if deleted:
                return f"Deleted document '{rest}'."
            return f"Document '{rest}' not found."

        if subcmd == "search":
            if not rest:
                return "Usage: #kb search <query>"
            hits = await self.kb.search(rest)
            if not hits:
                return f"No results found for: {rest}"
            lines = [f"Search results for '{rest}':"]
            for i, hit in enumerate(hits, start=1):
                snippet = hit.chunk.content.replace("\n", " ")
                if len(snippet) > 180:
                    snippet = snippet[:177] + "..."
                lines.append(
                    f"{i}. [{hit.chunk.doc_id} | {hit.chunk.title}] "
                    f"(score={hit.score:.3f}): {snippet}"
                )
            return "\n".join(lines)

        if subcmd == "addimg":
            if self.image_store is None:
                return "Image store is not enabled."
            tokens = rest.split()
            if len(tokens) < 2:
                return (
                    "Usage: #kb addimg <game> <entity> [source] [version] [aliases=a,b] "
                    "(send with an attached image)"
                )
            img_seg = next((s for s in event.segments if s.type == "image"), None)
            if img_seg is None:
                return "No image attachment found in your message. Please attach an image."

            game = _normalize_game(tokens[0])
            entity = tokens[1].strip()
            source = ""
            version = ""
            aliases: list[str] = []
            extras: list[str] = []
            for tok in tokens[2:]:
                if tok.lower().startswith("aliases=") or tok.startswith("别名="):
                    _, _, val = tok.partition("=")
                    aliases.extend([a.strip() for a in val.replace("，", ",").split(",") if a.strip()])
                else:
                    extras.append(tok)
            if len(extras) >= 1:
                source = extras[0]
            if len(extras) >= 2:
                version = extras[1]

            max_image_bytes = 20 * 1024 * 1024  # 20 MB safety cap
            if img_seg.base64_data:
                try:
                    raw_bytes = base64.b64decode(img_seg.base64_data, validate=True)
                except ValueError:
                    return "Invalid base64 image data."
                mime_type = img_seg.mime_type or "image/jpeg"
            elif img_seg.url:
                download_url = img_seg.url.strip()
                if download_url.startswith("//"):
                    download_url = f"https:{download_url}"
                if not download_url.startswith(("http://", "https://")):
                    return f"Unsupported image URL scheme: {download_url}"
                try:
                    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                        resp = await client.get(download_url)
                        resp.raise_for_status()
                        raw_bytes = resp.content
                        ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                        mime_type = (
                            ct if ct.startswith("image/") else (img_seg.mime_type or "image/jpeg")
                        )
                except httpx.HTTPError as exc:
                    return f"Failed to download image: {exc}"
            else:
                return "Image segment has neither url nor base64 data."

            if not raw_bytes:
                return "Downloaded image is empty."
            if len(raw_bytes) > max_image_bytes:
                return f"Image too large ({len(raw_bytes) // (1024 * 1024)}MB); limit is 20MB."

            ext = _MIME_TO_EXT.get(mime_type, ".jpg")
            fname_stem = _safe_filename(f"{entity}_{source}" if source else entity)
            target_dir = self.image_dir / _safe_filename(game or "other")
            target_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_dir / f"{fname_stem}{ext}"
            target_file.write_bytes(raw_bytes)

            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            image_id = f"{game or 'other'}/{fname_stem}"
            rec = await self.image_store.upsert_image(
                image_id=image_id,
                title=f"{entity} 一图流",
                file_path=str(target_file),
                game=game,
                category="infographic",
                entity_name=entity,
                aliases=aliases,
                source=source,
                version=version,
                mime_type=mime_type,
                file_hash=file_hash,
            )
            return (
                f"Saved image '{rec.title}' (image_id={rec.image_id}, "
                f"size={len(raw_bytes) // 1024}KB)."
            )

        if subcmd == "imgs":
            if self.image_store is None:
                return "Image store is not enabled."
            imgs = (
                await self.image_store.search_images(rest, limit=30)
                if rest
                else await self.image_store.list_images()
            )
            if not imgs:
                return f"No images matching '{rest}'." if rest else "No images stored yet."
            lines = [f"Stored images ({len(imgs)}):"]
            for rec in imgs[:30]:
                meta = " / ".join(p for p in (rec.source, rec.version) if p)
                meta_str = f" [{meta}]" if meta else ""
                alias_str = f" (别名: {','.join(rec.aliases)})" if rec.aliases else ""
                lines.append(f"- {rec.image_id} | {rec.title}{meta_str}{alias_str}")
            return "\n".join(lines)

        if subcmd == "delimg":
            if self.image_store is None:
                return "Image store is not enabled."
            if not rest:
                return "Usage: #kb delimg <image_id>"
            target_id = rest.strip()
            existing = await self.image_store.get_image(target_id)
            deleted = await self.image_store.delete_image(target_id)
            if not deleted:
                return f"Image '{target_id}' not found."
            if existing is not None:
                try:
                    file_p = Path(existing.file_path).resolve()
                    base_p = self.image_dir.resolve()
                    if file_p.is_file() and file_p.is_relative_to(base_p):
                        file_p.unlink()
                except OSError as exc:
                    logger.warning("Failed to remove image file %s: %s", existing.file_path, exc)
            return f"Deleted image '{target_id}'."

        return (
            f"Unknown #kb subcommand '{subcmd}'. "
            "Supported: add, list, delete, search, addimg, imgs, delimg."
        )
