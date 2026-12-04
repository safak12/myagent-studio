import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from web_server import MyAgentApp, make_handler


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


if __name__ == "__main__":
    unittest.main()
