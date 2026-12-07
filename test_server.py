import base64
import json
import os
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
import zlib
from http.server import ThreadingHTTPServer

from web_server import MyAgentApp, load_dotenv_file, make_handler


def _build_minimal_pdf(text: str) -> bytes:
    stream_data = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    compressed = zlib.compress(stream_data)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\n"
        b"stream\n" + compressed + b"\nendstream\nendobj\n%%EOF"
    )


class TestLocalServer(unittest.TestCase):
    def test_dotenv_loader_with_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = os.path.join(tmp, ".env")
            with open(env_file, "w", encoding="utf-8-sig") as f:
                f.write("# yorum satiri\nMYAGENT_TEST_KEY='bom_test_123'\n")
            os.environ.pop("MYAGENT_TEST_KEY", None)
            loaded = load_dotenv_file(env_file)
            self.assertEqual(loaded.get("MYAGENT_TEST_KEY"), "bom_test_123")
            self.assertEqual(os.environ.get("MYAGENT_TEST_KEY"), "bom_test_123")
            os.environ.pop("MYAGENT_TEST_KEY", None)

    def test_http_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "srv.db")
            app = MyAgentApp(db_path=db, load_env=False)

            def fake_post(url, headers, payload):
                return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                    "plan": ["Soruyu analiz et", "Yanit ver"],
                    "tool": "none",
                    "tool_args": {},
                    "reply": "Yerel sunucudan gercek yanit!"
                })}]}}]}

            app.router.gemini_api_key = "test-gem"
            app.router._post = fake_post
            app.priority = ["gemini"]

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(base + "/api/state") as r:
                    self.assertEqual(r.status, 200)
                    state = json.loads(r.read().decode("utf-8"))
                    self.assertIn("documents", state)
                    self.assertIn("sessions", state)

                req = urllib.request.Request(
                    base + "/api/memory",
                    data=json.dumps({"content": "Gebze hava durumu notu"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 201)

                chat_req = urllib.request.Request(
                    base + "/api/chat",
                    data=json.dumps({"query": "Merhaba"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(chat_req) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(res["provider"], "gemini")
                    self.assertIn("Yerel sunucudan", res["reply"])
            finally:
                server.shutdown()
                server.server_close()

    def test_multi_step_tool_chaining_and_rag(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "srv_rag.db")
            app = MyAgentApp(db_path=db, load_env=False)
            app.rag.embedder.provider_order = ["lexical"]

            call_count = {"n": 0}

            def fake_post(url, headers, payload):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                        "plan": ["Belgede fiyat ara", "Indirim hesapla"],
                        "tool": "search_documents",
                        "tool_args": {"query": "paket fiyati"},
                        "reply": ""
                    })}]}}]}
                if call_count["n"] == 2:
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                        "plan": [],
                        "tool": "math_eval",
                        "tool_args": {"expr": "1000 * 0.8"},
                        "reply": ""
                    })}]}}]}
                return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                    "plan": [],
                    "tool": "none",
                    "tool_args": {},
                    "reply": "Belgede fiyat 1000 TL, yuzde 20 indirimle 800 TL olur."
                })}]}}]}

            app.router.gemini_api_key = "test-gem"
            app.router._post = fake_post
            app.priority = ["gemini"]

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"

                pdf_b64 = base64.b64encode(_build_minimal_pdf("Standart paket fiyati 1000 TL.")).decode("ascii")
                up_req = urllib.request.Request(
                    base + "/api/documents/upload",
                    data=json.dumps({"filename": "fiyat.pdf", "content_base64": pdf_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(up_req) as r:
                    self.assertEqual(r.status, 201)
                    doc_id = json.loads(r.read().decode("utf-8"))["document"]["doc_id"]

                chat_req = urllib.request.Request(
                    base + "/api/chat",
                    data=json.dumps({"query": "Paket fiyatinin %20 indirimli hali nedir?", "session_id": "is-analizi"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(chat_req) as r:
                    chat_res = json.loads(r.read().decode("utf-8"))
                    tools_ran = [step["tool"] for step in chat_res["tool_trace"]]
                    self.assertEqual(tools_ran, ["search_documents", "math_eval"])
                    self.assertEqual(chat_res["tool_output"], 800.0)
                    self.assertIn("800 TL", chat_res["reply"])

                with urllib.request.urlopen(base + "/api/sessions") as r:
                    sessions = json.loads(r.read().decode("utf-8"))["sessions"]
                    self.assertTrue(any(s["session_id"] == "is-analizi" for s in sessions))

                del_req = urllib.request.Request(base + f"/api/documents/{doc_id}", method="DELETE")
                with urllib.request.urlopen(del_req) as r:
                    self.assertEqual(r.status, 200)
            finally:
                server.shutdown()
                server.server_close()

    def test_multimodal_image_chat_and_markdown_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "srv_vision.db")
            app = MyAgentApp(db_path=db, load_env=False)
            seen_inline_data = {"ok": False}

            def fake_post(url, headers, payload):
                parts = payload["contents"][-1]["parts"]
                if any("inline_data" in p for p in parts):
                    seen_inline_data["ok"] = True
                return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                    "plan": ["Gorseli incele"],
                    "tool": "none",
                    "tool_args": {},
                    "reply": "Gorseldeki mimari diyagram incelendi."
                })}]}}]}

            app.router.gemini_api_key = "test-gem"
            app.router._post = fake_post
            app.priority = ["groq", "gemini"]

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                fake_png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
                chat_req = urllib.request.Request(
                    base + "/api/chat",
                    data=json.dumps({
                        "query": "Bu gorselde ne var?",
                        "session_id": "gorsel-test",
                        "image_base64": fake_png,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(chat_req) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(res["provider"], "gemini")
                    self.assertTrue(seen_inline_data["ok"])

                with urllib.request.urlopen(base + "/api/export?session_id=gorsel-test") as r:
                    self.assertEqual(r.status, 200)
                    md = r.read().decode("utf-8")
                    self.assertIn("MyAgent Studio", md)
                    self.assertIn("Gorseldeki mimari diyagram incelendi.", md)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
