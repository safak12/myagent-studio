import io
import tempfile
import unittest
import zlib
from pathlib import Path

from rag_engine import (
    EmbeddingRouter,
    RAGStore,
    chunk_text,
    extract_text_from_bytes,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Testler için pure-Python ile geçerli küçük bir FlateDecode PDF üretir."""
    stream_data = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    compressed = zlib.compress(stream_data)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\n"
        b"stream\n" + compressed + b"\nendstream\nendobj\n%%EOF"
    )


class TestRAGEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "rag_test.db"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_chunking_respects_overlap(self) -> None:
        text = "Birinci paragraf burada yer alıyor. " * 25
        chunks = chunk_text(text, chunk_size=200, overlap=40)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= 220 for c in chunks))

    def test_ingest_and_lexical_fallback_search(self) -> None:
        embedder = EmbeddingRouter(provider_order=["lexical"])
        store = RAGStore(db_path=str(self.db_path), embedder=embedder)

        meta = store.ingest_text(
            "fiyatlar.md",
            "Kurumsal paket aylık 1490 TL ve 7/24 teknik destek içerir.\n\nBaşlangıç paketi ücretsizdir.",
        )
        self.assertEqual(meta["filename"], "fiyatlar.md")
        self.assertEqual(meta["embed_provider"], "lexical")

        hits = store.search("kurumsal paket ücreti kaç TL", top_k=2)
        self.assertTrue(len(hits) >= 1)
        self.assertIn("1490 TL", hits[0].content)

        # Kalıcılığı yeni RAGStore örneğiyle doğrula
        reloaded = RAGStore(db_path=str(self.db_path), embedder=embedder)
        docs = reloaded.list_documents()
        self.assertEqual(len(docs), 1)
        self.assertTrue(reloaded.delete_document(meta["doc_id"]))
        self.assertEqual(reloaded.list_documents(), [])

    def test_mocked_gemini_embedding_semantic_search(self) -> None:
        def fake_post(url, payload, headers, timeout):
            text = payload["content"]["parts"][0]["text"].lower()
            # "ücret" ve "fiyat" kavramlarını aynı vektör uzayında yakınlaştır
            if any(k in text for k in ("fiyat", "ücret", "abonelik")):
                return {"embedding": {"values": [0.95, 0.05, 0.0]}}
            return {"embedding": {"values": [0.05, 0.95, 0.0]}}

        embedder = EmbeddingRouter(
            provider_order=["gemini", "lexical"],
            gemini_api_key="test-key",
            http_post_fn=fake_post,
        )
        store = RAGStore(db_path=str(self.db_path), embedder=embedder)
        store.ingest_text("bilgi.txt", "MyAgent Studio kurulum rehberi ve Docker komutları.")
        store.ingest_text("tarife.txt", "Abonelik fiyat listesi yıllık planlarda yüzde 20 indirimlidir.")

        hits = store.search("üyelik ücreti ne kadar?", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].filename, "tarife.txt")
        self.assertTrue(hits[0].provider.startswith("gemini:"))
        self.assertGreater(hits[0].score, hits[1].score)

    def test_pdf_pure_python_extraction(self) -> None:
        pdf_bytes = _build_minimal_pdf("MyAgent Studio RAG Test Belgesi")
        extracted = extract_text_from_bytes("ornek.pdf", pdf_bytes)
        self.assertIn("MyAgent Studio RAG Test Belgesi", extracted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
