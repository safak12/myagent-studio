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

from web_server import MyAgentApp, make_handler


def _build_minimal_pdf(text: str) -> bytes:
    stream_data = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    compressed = zlib.compress(stream_data)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\n"
        b"stream\n" + compressed + b"\nendstream\nendobj\n%%EOF"
    )


class TestLocalServer(unittest.TestCase):
    def test_http_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "srv.db")
            app = MyAgentApp(db_path=db)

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

    def test_rag_document_endpoints_and_tool_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "srv_rag.db")
            app = MyAgentApp(db_path=db)
            app.rag.embedder.provider_order = ["lexical"]

            call_count = {"n": 0}

            def fake_post(url, headers, payload):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                        "plan": ["Dokumanlarda ara", "Ozetle"],
                        "tool": "search_documents",
                        "tool_args": {"query": "garanti suresi"},
                        "reply": ""
                    })}]}}]}
                user_msg = payload["contents"][-1]["parts"][0]["text"]
                return {"candidates": [{"content": {"parts": [{"text": f"Belgeye gore yanit: {user_msg[:120]}"}]}}]}

            app.router.gemini_api_key = "test-gem"
            app.router._post = fake_post
            app.priority = ["gemini"]

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"

                # 1. PDF yukle (base64)
                pdf_b64 = base64.b64encode(_build_minimal_pdf("Urun garanti suresi 24 aydir.")).decode("ascii")
                up_req = urllib.request.Request(
                    base + "/api/documents/upload",
                    data=json.dumps({"filename": "garanti.pdf", "content_base64": pdf_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(up_req) as r:
                    self.assertEqual(r.status, 201)
                    up_res = json.loads(r.read().decode("utf-8"))
                    doc_id = up_res["document"]["doc_id"]

                # 2. Listeleme ve arama
                with urllib.request.urlopen(base + "/api/documents") as r:
                    docs = json.loads(r.read().decode("utf-8"))["documents"]
                    self.assertEqual(len(docs), 1)
                    self.assertEqual(docs[0]["filename"], "garanti.pdf")

                q = urllib.parse.quote("garanti suresi")
                with urllib.request.urlopen(base + f"/api/documents/search?q={q}") as r:
                    hits = json.loads(r.read().decode("utf-8"))["results"]
                    self.assertTrue(len(hits) >= 1)
                    self.assertIn("24 ay", hits[0]["content"])

                # 3. Sohbette search_documents aracinin kullanilmasi
                chat_req = urllib.request.Request(
                    base + "/api/chat",
                    data=json.dumps({"query": "Garanti suresi kac ay?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(chat_req) as r:
                    chat_res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(chat_res["tool_used"], "search_documents")
                    self.assertIn("24 ay", json.dumps(chat_res["tool_output"]))

                # 4. Dokuman silme
                del_req = urllib.request.Request(base + f"/api/documents/{doc_id}", method="DELETE")
                with urllib.request.urlopen(del_req) as r:
                    self.assertEqual(r.status, 200)
                    self.assertTrue(json.loads(r.read().decode("utf-8"))["deleted"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
