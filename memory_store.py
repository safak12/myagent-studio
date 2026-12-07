import contextlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class MemoryStore:
    """SQLite tabanli uzun donem konusma ve embedding bellegi (Windows baglanti kapama guvenli)."""

    def __init__(self, db_path: str = "myagent_memory.db", embed_fn: Optional[Callable[[str], List[float]]] = None):
        self.db_path = db_path
        self.embed_fn = embed_fn or self._default_embed
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _default_embed(text: str, dims: int = 32) -> List[float]:
        vec = [0.0] * dims
        lower = text.lower()
        for idx, ch in enumerate(lower):
            vec[(ord(ch) + idx) % dims] += 1.0
        for w in lower.split():
            h = 0
            for ch in w:
                h = (h * 31 + ord(ch)) % dims
            vec[h] += 2.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def add_memory(self, session_id: str, role: str, content: str, metadata: Optional[Dict] = None) -> int:
        vec = self.embed_fn(content)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (session_id, role, content, embedding_json, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, json.dumps(vec), json.dumps(metadata or {}), now),
            )
            return int(cur.lastrowid)

    def search_similar(self, query: str, top_k: int = 5, session_id: Optional[str] = None) -> List[Tuple[float, Dict]]:
        query_vec = self.embed_fn(query)
        sql = "SELECT id, session_id, role, content, embedding_json, metadata_json, created_at FROM memories"
        params: Tuple = ()
        if session_id:
            sql += " WHERE session_id = ?"
            params = (session_id,)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: List[Tuple[float, Dict]] = []
        for row in rows:
            emb = json.loads(row["embedding_json"])
            sim = cosine_similarity(query_vec, emb)
            scored.append(
                (
                    sim,
                    {
                        "id": row["id"],
                        "session_id": row["session_id"],
                        "role": row["role"],
                        "content": row["content"],
                        "metadata": json.loads(row["metadata_json"]),
                        "created_at": row["created_at"],
                    },
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]

    def list_sessions(self) -> List[Dict]:
        """Kayitli sohbet oturumlarini son mesaj ozetiyle listeler."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id,
                       COUNT(*) AS message_count,
                       MAX(created_at) AS last_active,
                       (
                           SELECT content FROM memories m2
                           WHERE m2.session_id = m1.session_id AND m2.role = 'user'
                           ORDER BY m2.id DESC LIMIT 1
                       ) AS last_user_message
                FROM memories m1
                WHERE role IN ('user', 'assistant')
                GROUP BY session_id
                ORDER BY MAX(id) DESC
                LIMIT 30
                """
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "message_count": r["message_count"],
                "last_active": r["last_active"],
                "preview": (r["last_user_message"] or r["session_id"])[:50],
            }
            for r in rows
        ]

    def clear_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))

    def save_task(self, goal: str, status: str, steps: List[Dict]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (goal, status, steps_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (goal, status, json.dumps(steps, ensure_ascii=False), now, now),
            )
            return int(cur.lastrowid)

    def update_task(self, task_id: int, status: str, steps: List[Dict]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = ?, steps_json = ?, updated_at = ? WHERE id = ?",
                (status, json.dumps(steps, ensure_ascii=False), now, task_id),
            )
