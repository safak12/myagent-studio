"""
MyAgent Studio - Gerçek Embedding Tabanlı RAG ve Doküman Motoru (rag_engine.py)

Özellikler:
- Sıfır harici zorunlu bağımlılık (yalnızca Python standart kütüphanesi: sqlite3, urllib, zlib, re, math, json).
- Desteklenen formatlar: .pdf (pypdf varsa onu kullanır, yoksa yerleşik pure-Python PDF çıkarıcı), .txt, .md, .csv, .json, .py, .log.
- Gerçek Embedding sağlayıcıları:
  1. Gemini Embeddings API (text-embedding-004)
  2. Yerel Ollama Embeddings API (nomic-embed-text)
  3. Otomatik Çevrimdışı Yedek (Lexical / BM25-benzeri skorlama) — API anahtarı yoksa veya erişilemezse devreye girer.
- Kalıcı SQLite depolama: dokümanlar, parçalar (chunks) ve vektörler.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".py", ".log", ".yaml", ".yml"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | {".pdf"}


@dataclass
class SearchHit:
    chunk_id: int
    doc_id: str
    filename: str
    chunk_index: int
    score: float
    content: str
    provider: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 4),
            "content": self.content,
            "provider": self.provider,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9çğıöşüÇĞİÖŞÜ_]+", text.lower())


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _lexical_score(query: str, content: str) -> float:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    c_tokens = _tokenize(content)
    if not c_tokens:
        return 0.0
    c_freq: Dict[str, int] = {}
    for tok in c_tokens:
        c_freq[tok] = c_freq.get(tok, 0) + 1

    hits = 0.0
    for qt in set(q_tokens):
        tf = c_freq.get(qt, 0)
        if tf > 0:
            hits += 1.0 + math.log1p(tf)
    return hits / (len(set(q_tokens)) + 0.25 * math.log1p(len(c_tokens)))


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """Metni paragraf ve cümle sınırlarına saygı duyarak örtüşen parçalara böler."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Paragraf veya cümle sonundan bölmeye çalış
            window = cleaned[start:end]
            split_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if split_at > chunk_size // 3:
                end = start + split_at + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_text_from_pdf_bytes(data: bytes) -> str:
    """
    PDF baytlarından metin çıkarır.
    Sırasıyla: pypdf -> pdftotext CLI -> yerleşik pure-Python PDF akış çözücü.
    """
    # 1) pypdf / PyPDF2 varsa en temiz sonucu verir
    try:
        import io
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError:
            from PyPDF2 import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        joined = "\n\n".join(p.strip() for p in pages if p.strip())
        if joined:
            return joined
    except Exception:
        pass

    # 2) Sistemde pdftotext varsa kullan
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        try:
            proc = subprocess.run(
                [pdftotext_bin, "-", "-"],
                input=data,
                capture_output=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.decode("utf-8", errors="replace").strip()
        except Exception:
            pass

    # 3) Pure-Python fallback: FlateDecode akışlarını aç ve Tj / TJ operatörlerini oku
    extracted_parts: List[str] = []
    stream_pattern = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
    for match in stream_pattern.finditer(data):
        raw_stream = match.group(1)
        decoded = raw_stream
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                decoded = zlib.decompress(raw_stream, wbits)
                break
            except Exception:
                continue

        text_bytes = decoded.decode("latin-1", errors="ignore")
        # Parantez içindeki PDF string literallerini yakala: (metin) Tj veya [(metin)] TJ
        for block in re.findall(r"BT(.*?)ET", text_bytes, re.DOTALL):
            literals = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", block)
            if literals:
                cleaned = " ".join(
                    lit.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
                    for lit in literals
                )
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                if cleaned:
                    extracted_parts.append(cleaned)

    return "\n".join(extracted_parts).strip()


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text = extract_text_from_pdf_bytes(data)
        if not text:
            raise ValueError(
                f"'{filename}' dosyasından metin çıkarılamadı. "
                "Taranmış (görsel) PDF olabilir veya daha iyi PDF desteği için 'pip install pypdf' kurabilirsiniz."
            )
        return text

    if ext in SUPPORTED_TEXT_EXTENSIONS or ext == "":
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="replace")

    raise ValueError(
        f"Desteklenmeyen dosya uzantısı: '{ext}'. "
        f"Desteklenenler: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


class EmbeddingRouter:
    """
    Gerçek embedding sağlayıcılarını sırayla dener:
    Gemini -> Ollama -> Lexical (çevrimdışı yedek).
    """

    def __init__(
        self,
        provider_order: Optional[List[str]] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: str = "text-embedding-004",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "nomic-embed-text",
        timeout: int = 12,
        http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], int], Dict[str, Any]]] = None,
    ) -> None:
        self.provider_order = provider_order or self._default_order()
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_EMBED_MODEL", gemini_model).strip()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", ollama_base_url).rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_EMBED_MODEL", ollama_model).strip()
        self.timeout = timeout
        self._http_post = http_post_fn or self._default_http_post

    @staticmethod
    def _default_order() -> List[str]:
        raw = os.getenv("RAG_EMBED_PROVIDERS", "gemini,ollama,lexical")
        return [p.strip().lower() for p in raw.split(",") if p.strip()]

    @staticmethod
    def _default_http_post(
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout: int,
    ) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def embed(self, text: str) -> Tuple[Optional[List[float]], str]:
        for provider in self.provider_order:
            if provider == "gemini" and self.gemini_api_key:
                try:
                    vec = self._embed_gemini(text)
                    if vec:
                        return vec, f"gemini:{self.gemini_model}"
                except Exception:
                    continue
            elif provider == "ollama":
                try:
                    vec = self._embed_ollama(text)
                    if vec:
                        return vec, f"ollama:{self.ollama_model}"
                except Exception:
                    continue
            elif provider == "lexical":
                return None, "lexical"
        return None, "lexical"

    def _embed_gemini(self, text: str) -> List[float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:embedContent?key={self.gemini_api_key}"
        )
        payload = {
            "model": f"models/{self.gemini_model}",
            "content": {"parts": [{"text": text}]},
        }
        data = self._http_post(url, payload, {}, self.timeout)
        return list(data.get("embedding", {}).get("values", []))

    def _embed_ollama(self, text: str) -> List[float]:
        url = f"{self.ollama_base_url}/api/embeddings"
        payload = {"model": self.ollama_model, "prompt": text}
        data = self._http_post(url, payload, {}, self.timeout)
        return list(data.get("embedding", []))


class RAGStore:
    """SQLite tabanlı kalıcı doküman ve vektör deposu."""

    def __init__(
        self,
        db_path: str = "data/rag_store.db",
        embedder: Optional[EmbeddingRouter] = None,
        chunk_size: int = 800,
        overlap: int = 120,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or EmbeddingRouter()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    embed_provider TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding_json TEXT,
                    provider TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                """
            )

    def ingest_text(self, filename: str, text: str) -> Dict[str, Any]:
        chunks = chunk_text(text, chunk_size=self.chunk_size, overlap=self.overlap)
        if not chunks:
            raise ValueError(f"'{filename}' içinde indekslenecek metin bulunamadı.")

        doc_hash = hashlib.sha256(f"{filename}:{text[:500]}:{len(text)}".encode("utf-8")).hexdigest()[:12]
        ext = Path(filename).suffix.lower() or ".txt"
        now = _utc_now_iso()

        embedded_rows: List[Tuple[int, str, Optional[str], str]] = []
        providers_used: List[str] = []
        for idx, piece in enumerate(chunks):
            vec, provider = self.embedder.embed(piece)
            providers_used.append(provider)
            vec_json = json.dumps(vec) if vec else None
            embedded_rows.append((idx, piece, vec_json, provider))

        primary_provider = providers_used[0] if providers_used else "lexical"

        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_hash,))
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, file_type, char_count, chunk_count, embed_provider, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_hash, filename, ext, len(text), len(chunks), primary_provider, now),
            )
            conn.executemany(
                """
                INSERT INTO chunks (doc_id, chunk_index, content, embedding_json, provider)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(doc_hash, idx, piece, vec_json, prov) for idx, piece, vec_json, prov in embedded_rows],
            )

        return {
            "doc_id": doc_hash,
            "filename": filename,
            "file_type": ext,
            "char_count": len(text),
            "chunk_count": len(chunks),
            "embed_provider": primary_provider,
            "created_at": now,
        }

    def ingest_bytes(self, filename: str, data: bytes) -> Dict[str, Any]:
        text = extract_text_from_bytes(filename, data)
        return self.ingest_text(filename=filename, text=text)

    def ingest_file(self, file_path: str | Path) -> Dict[str, Any]:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")
        return self.ingest_bytes(path.name, path.read_bytes())

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, filename, file_type, char_count, chunk_count, embed_provider, created_at
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def search(self, query: str, top_k: int = 4, min_score: float = 0.05) -> List[SearchHit]:
        if not query.strip():
            return []

        query_vec, query_provider = self.embedder.embed(query)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, d.filename, c.chunk_index, c.content, c.embedding_json, c.provider
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                """
            ).fetchall()

        hits: List[SearchHit] = []
        for row in rows:
            vec_raw = row["embedding_json"]
            score = 0.0
            mode = row["provider"]

            if query_vec and vec_raw and row["provider"] == query_provider:
                chunk_vec = json.loads(vec_raw)
                cos = _cosine_similarity(query_vec, chunk_vec)
                lex = _lexical_score(query, row["content"])
                # Hibrit skor: %80 anlamsal kosinüs + %20 kelime eşleşmesi
                score = 0.80 * cos + 0.20 * min(lex, 1.0)
            else:
                score = _lexical_score(query, row["content"])
                mode = "lexical"

            if score >= min_score:
                hits.append(
                    SearchHit(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        filename=row["filename"],
                        chunk_index=row["chunk_index"],
                        score=score,
                        content=row["content"],
                        provider=mode,
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def format_search_for_agent(self, query: str, top_k: int = 4) -> str:
        """task_planner.py içindeki ajan araç çağrısı için okunabilir özet döndürür."""
        hits = self.search(query, top_k=top_k)
        if not hits:
            return "Yüklü dokümanlarda bu sorguyla eşleşen bir bölüm bulunamadı."
        lines = []
        for i, h in enumerate(hits, 1):
            lines.append(
                f"[{i}] (dosya={h.filename}, parça={h.chunk_index + 1}, skor={h.score:.3f}, mod={h.provider})\n{h.content}"
            )
        return "\n\n---\n\n".join(lines)
