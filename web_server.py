import ast
import base64
import json
import operator
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from llm_router import LLMRouter
from memory_store import MemoryStore
from rag_engine import EmbeddingRouter, RAGStore
from task_planner import AgentOrchestrator, ToolRegistry

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dotenv_file(env_path: Optional[str] = None) -> Dict[str, str]:
    """Harici kutuphane olmadan .env dosyasini (PowerShell UTF-8 BOM dahil) okur."""
    target = env_path or os.path.join(BASE_DIR, ".env")
    loaded: Dict[str, str] = {}
    if not os.path.isfile(target):
        return loaded
    with open(target, "r", encoding="utf-8-sig", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
                loaded[key] = val
    return loaded


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def safe_math_eval(expr: str) -> float:
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Desteklenmeyen ifade")

    tree = ast.parse(expr.strip(), mode="eval")
    return round(_eval(tree.body), 6)


def fetch_weather(city: str = "Gebze") -> Dict[str, Any]:
    q = urllib.parse.quote(city.strip() or "Gebze")
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1&language=tr&format=json"
    req = urllib.request.Request(geo_url, headers={"User-Agent": "MyAgent/2.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        geo = json.loads(r.read().decode("utf-8"))
    results = geo.get("results") or []
    if not results:
        return {"error": f"Sehir bulunamadi: {city}"}
    loc = results[0]
    lat, lon = loc["latitude"], loc["longitude"]
    wx_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code"
        "&timezone=auto"
    )
    wx_req = urllib.request.Request(wx_url, headers={"User-Agent": "MyAgent/2.0"})
    with urllib.request.urlopen(wx_req, timeout=15) as r:
        wx = json.loads(r.read().decode("utf-8"))
    cur = wx.get("current", {})
    return {
        "city": loc.get("name", city),
        "country": loc.get("country", ""),
        "temperature_c": cur.get("temperature_2m"),
        "feels_like_c": cur.get("apparent_temperature"),
        "humidity_pct": cur.get("relative_humidity_2m"),
        "wind_kmh": cur.get("wind_speed_10m"),
    }


def web_search(query: str = "") -> Dict[str, Any]:
    """API anahtari gerektirmeyen canli web arama (Wikipedia + DuckDuckGo Instant Answer)."""
    q = query.strip()
    if not q:
        return {"results": []}
    results: List[Dict[str, str]] = []

    try:
        wiki_url = (
            "https://tr.wikipedia.org/w/api.php?action=query&list=search&srsearch="
            + urllib.parse.quote(q)
            + "&format=json&utf8=1&srlimit=3"
        )
        req = urllib.request.Request(wiki_url, headers={"User-Agent": "MyAgent/2.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            wdata = json.loads(r.read().decode("utf-8"))
        for item in wdata.get("query", {}).get("search", []):
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            results.append({"source": "Wikipedia TR", "title": item.get("title", ""), "snippet": snippet})
    except Exception:
        pass

    try:
        ddg_url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote(q) + "&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(ddg_url, headers={"User-Agent": "MyAgent/2.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            ddata = json.loads(r.read().decode("utf-8"))
        if ddata.get("AbstractText"):
            results.append({"source": "DuckDuckGo", "title": ddata.get("Heading", q), "snippet": ddata["AbstractText"]})
        for topic in (ddata.get("RelatedTopics") or [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append({"source": "DuckDuckGo", "title": q, "snippet": topic["Text"]})
    except Exception:
        pass

    return {"query": q, "results": results[:5]}


def list_project_files() -> List[str]:
    return sorted(f for f in os.listdir(BASE_DIR) if os.path.isfile(os.path.join(BASE_DIR, f)))


def read_project_file(filename: str = "README.md") -> str:
    safe_name = os.path.basename(filename.strip())
    target = os.path.join(BASE_DIR, safe_name)
    if not os.path.isfile(target):
        return f"Dosya bulunamadi: {safe_name}"
    with open(target, "r", encoding="utf-8", errors="replace") as f:
        return f.read(3000)


def scan_folder_rag(keyword: str = "", folder: str = "") -> Dict[str, Any]:
    """Belirtilen klasordeki (varsayilan: proje klasoru) metin/kod dosyalarinda anahtar kelime tarar."""
    target_dir = os.path.abspath(folder.strip()) if folder.strip() else BASE_DIR
    if not os.path.isdir(target_dir):
        return {"error": f"Klasor bulunamadi: {target_dir}"}
    kw = keyword.strip().lower()
    matches: List[Dict[str, str]] = []
    allowed_ext = (".py", ".md", ".txt", ".json", ".csv", ".html")
    for root, _, files in os.walk(target_dir):
        for fn in files:
            if not fn.lower().endswith(allowed_ext):
                continue
            fpath = os.path.join(root, fn)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read(20000)
                if not kw or kw in text.lower() or kw in fn.lower():
                    idx = text.lower().find(kw) if kw else 0
                    start = max(0, idx - 60)
                    snippet = text[start : start + 220].replace("\n", " ")
                    matches.append({"file": os.path.relpath(fpath, target_dir), "snippet": snippet})
            except Exception:
                continue
            if len(matches) >= 6:
                return {"folder": target_dir, "matches": matches}
    return {"folder": target_dir, "matches": matches}


def _parse_image_payload(body: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    raw_img = (body.get("image_base64") or "").strip()
    if not raw_img:
        return None
    mime_type = (body.get("image_mime") or "image/png").strip()
    data = raw_img
    if raw_img.startswith("data:") and "," in raw_img:
        header, data = raw_img.split(",", 1)
        if ";" in header:
            mime_type = header[5:].split(";", 1)[0] or mime_type
    return [{"mime_type": mime_type, "data": data}]


class MyAgentApp:
    def __init__(self, db_path: str = "myagent_memory.db", rag_db_path: Optional[str] = None, load_env: bool = True) -> None:
        if load_env:
            load_dotenv_file()
        self.memory = MemoryStore(db_path=db_path)
        self.router = LLMRouter()
        self.priority: List[str] = ["groq", "gemini", "ollama"]
        resolved_rag_db = rag_db_path or os.path.join(os.path.dirname(db_path) or ".", "myagent_rag.db")
        self.rag = RAGStore(
            db_path=resolved_rag_db,
            embedder=EmbeddingRouter(
                gemini_api_key=self.router.gemini_api_key,
                ollama_base_url=self.router.ollama_base_url,
            ),
        )
        self.tools = ToolRegistry()
        self._register_default_tools()
        self.orchestrator = AgentOrchestrator(router=self.router, memory=self.memory, tools=self.tools)

    def _register_default_tools(self) -> None:
        self.tools.register("math_eval", "Matematiksel islemleri hesaplar (arg: expr)", lambda expr="": safe_math_eval(expr))
        self.tools.register("get_weather", "Verilen sehir icin canli hava durumunu getirir (arg: city)", fetch_weather)
        self.tools.register("web_search", "Internet uzerinden guncel bilgi arar (arg: query)", web_search)
        self.tools.register(
            "search_documents",
            "Yuklu PDF ve dokumanlarda gercek embedding tabanli anlamsal arama yapar (arg: query)",
            lambda query="": [h.to_dict() for h in self.rag.search(query, top_k=4)],
        )
        self.tools.register("scan_folder", "Yerel klasordeki belgelerde/kodlarda arama yapar (arg: keyword, folder)", scan_folder_rag)
        self.tools.register("list_files", "Proje klasorundeki dosyalari listeler", list_project_files)
        self.tools.register("read_file", "Proje klasorunden dosya icerigi okur (arg: filename)", read_project_file)
        self.tools.register("get_time", "Guncel tarih ve saati dondurur", lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.tools.register(
            "memory_search",
            "SQLite belleginde arama yapar (arg: query)",
            lambda query="": [
                {"score": round(sim, 3), "content": item["content"]}
                for sim, item in self.memory.search_similar(query, top_k=3)
                if sim >= 0.25
            ],
        )

    def export_session_markdown(self, session_id: str = "default") -> str:
        with self.memory._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM memories WHERE session_id = ? AND role IN ('user', 'assistant') ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        lines = [f"# MyAgent Studio — Sohbet Kaydı ({session_id})", ""]
        if not rows:
            lines.append("_Bu oturumda henüz kayıtlı mesaj yok._")
        for r in rows:
            label = "Kullanıcı" if r["role"] == "user" else "MyAgent"
            lines.append(f"### {label} ({r['created_at'][:19]})")
            lines.append(r["content"])
            lines.append("")
        return "\n".join(lines)

    def get_state(self, session_id: str = "default") -> Dict[str, Any]:
        with self.memory._connect() as conn:
            mem_rows = conn.execute(
                "SELECT id, session_id, role, content, created_at FROM memories ORDER BY id DESC LIMIT 50"
            ).fetchall()
            chat_rows = conn.execute(
                "SELECT id, role, content, created_at FROM memories WHERE session_id = ? AND role IN ('user', 'assistant') ORDER BY id ASC LIMIT 60",
                (session_id,),
            ).fetchall()
            task_rows = conn.execute(
                "SELECT id, goal, status, steps_json, created_at FROM tasks ORDER BY id DESC LIMIT 30"
            ).fetchall()

        return {
            "session_id": session_id,
            "sessions": self.memory.list_sessions(),
            "providers": [
                {"id": "groq", "configured": bool(self.router.groq_api_key)},
                {"id": "gemini", "configured": bool(self.router.gemini_api_key)},
                {"id": "ollama", "configured": True, "url": self.router.ollama_base_url},
            ],
            "priority": self.priority,
            "memories": [dict(r) for r in mem_rows],
            "chat_history": [dict(r) for r in chat_rows],
            "documents": self.rag.list_documents(),
            "tasks": [
                {
                    "id": r["id"],
                    "goal": r["goal"],
                    "status": r["status"],
                    "steps": json.loads(r["steps_json"]),
                    "created_at": r["created_at"],
                }
                for r in task_rows
            ],
        }


def make_handler(app: MyAgentApp):
    class MyAgentHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            return json.loads(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                html_path = os.path.join(BASE_DIR, "index.html")
                with open(html_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if parsed.path == "/api/state":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = qs.get("session_id", ["default"])[0]
                self._send_json(200, app.get_state(session_id=sid))
                return

            if parsed.path == "/api/export":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = qs.get("session_id", ["default"])[0]
                md = app.export_session_markdown(session_id=sid).encode("utf-8")
                safe_sid = re.sub(r"[^a-zA-Z0-9_-]", "_", sid) or "default"
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="myagent-{safe_sid}.md"')
                self.send_header("Content-Length", str(len(md)))
                self.end_headers()
                self.wfile.write(md)
                return

            if parsed.path == "/api/sessions":
                self._send_json(200, {"sessions": app.memory.list_sessions()})
                return

            if parsed.path == "/api/documents":
                self._send_json(200, {"documents": app.rag.list_documents()})
                return

            if parsed.path == "/api/documents/search":
                qs = urllib.parse.parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                hits = [h.to_dict() for h in app.rag.search(q, top_k=5)]
                self._send_json(200, {"results": hits})
                return

            if parsed.path == "/api/memory/search":
                qs = urllib.parse.parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                hits = [
                    {"score": round(sim, 3), "item": item}
                    for sim, item in app.memory.search_similar(q, top_k=5)
                    if sim >= 0.25
                ]
                self._send_json(200, {"results": hits})
                return

            self._send_json(404, {"error": "Endpoint bulunamadi"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Gecersiz JSON: {exc}"})
                return

            if parsed.path == "/api/reset":
                sid = body.get("session_id") or "default"
                app.memory.clear_session(sid)
                self._send_json(200, {"status": "cleared"})
                return

            if parsed.path == "/api/memory":
                content = (body.get("content") or "").strip()
                role = body.get("role") or "note"
                session_id = body.get("session_id") or "default"
                if not content:
                    self._send_json(400, {"error": "content bos olamaz"})
                    return
                mem_id = app.memory.add_memory(session_id, role, content)
                self._send_json(201, {"id": mem_id, "status": "saved"})
                return

            if parsed.path == "/api/documents/upload":
                filename = os.path.basename((body.get("filename") or "").strip())
                if not filename:
                    self._send_json(400, {"error": "filename bos olamaz"})
                    return
                try:
                    if "content_base64" in body and body["content_base64"]:
                        b64_payload = body["content_base64"]
                        if "," in b64_payload and b64_payload.startswith("data:"):
                            b64_payload = b64_payload.split(",", 1)[1]
                        raw_bytes = base64.b64decode(b64_payload)
                        doc = app.rag.ingest_bytes(filename, raw_bytes)
                    elif "text" in body and body["text"].strip():
                        doc = app.rag.ingest_text(filename, body["text"])
                    else:
                        self._send_json(400, {"error": "content_base64 veya text gerekli"})
                        return
                    self._send_json(201, {"document": doc})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": f"Dokuman islenemedi: {exc}"})
                return

            if parsed.path == "/api/config":
                if "groq_api_key" in body:
                    app.router.groq_api_key = body["groq_api_key"].strip()
                if "gemini_api_key" in body:
                    app.router.gemini_api_key = body["gemini_api_key"].strip()
                    app.rag.embedder.gemini_api_key = app.router.gemini_api_key
                if "ollama_base_url" in body and body["ollama_base_url"].strip():
                    app.router.ollama_base_url = body["ollama_base_url"].strip().rstrip("/")
                    app.rag.embedder.ollama_base_url = app.router.ollama_base_url
                if "priority" in body and isinstance(body["priority"], list):
                    app.priority = body["priority"]
                self._send_json(200, {"status": "updated", "priority": app.priority})
                return

            if parsed.path == "/api/chat":
                query = (body.get("query") or "").strip()
                session_id = body.get("session_id") or "default"
                images = _parse_image_payload(body)
                if not query and not images:
                    self._send_json(400, {"error": "query veya gorsel gerekli"})
                    return
                if not query and images:
                    query = "Bu gorseli analiz et ve acikla."
                try:
                    orig_gen = app.router.generate
                    app.router.generate = lambda msgs, priority=None, images=None: orig_gen(
                        msgs, priority=app.priority, images=images
                    )
                    try:
                        result = app.orchestrator.run(session_id, query, images=images)
                    finally:
                        app.router.generate = orig_gen
                    self._send_json(200, result)
                except Exception as exc:
                    self._send_json(502, {"error": str(exc)})
                return

            self._send_json(404, {"error": "Endpoint bulunamadi"})

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/documents/"):
                doc_id = parsed.path.split("/")[-1].strip()
                if not doc_id:
                    self._send_json(400, {"error": "doc_id gerekli"})
                    return
                deleted = app.rag.delete_document(doc_id)
                if deleted:
                    self._send_json(200, {"deleted": True, "doc_id": doc_id})
                else:
                    self._send_json(404, {"error": "Dokuman bulunamadi"})
                return
            self._send_json(404, {"error": "Endpoint bulunamadi"})

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return MyAgentHandler


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    load_dotenv_file()
    app = MyAgentApp(db_path=os.path.join(BASE_DIR, "myagent_memory.db"))
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"MyAgent yerel sunucusu calisiyor -> http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatiliyor...")
        server.server_close()


if __name__ == "__main__":
    load_dotenv_file()
    port = int(os.getenv("PORT", "8000"))
    run_server(port=port)
