import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class LLMResponse:
    provider: str
    model: str
    content: str


class LLMRouter:
    """Groq, Gemini ve yerel Ollama modellerini otomatik fallback ile yoneten sinif."""

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434",
        http_post_fn: Optional[Callable[[str, Dict, Dict], Dict]] = None,
    ):
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self._post = http_post_fn or self._default_http_post

    @staticmethod
    def _default_http_post(url: str, headers: Dict[str, str], payload: Dict) -> Dict:
        data = json.dumps(payload).encode("utf-8")
        merged_headers = {"User-Agent": "Mozilla/5.0 (compatible; MyAgent/2.0)", **headers}
        req = urllib.request.Request(url, data=data, headers=merged_headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def call_groq(self, messages: List[Dict[str, str]], model: str = "openai/gpt-oss-120b") -> LLMResponse:
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY tanimli degil")
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
        }
        res = self._post(url, headers, {"model": model, "messages": messages, "temperature": 0.4})
        text = res["choices"][0]["message"]["content"]
        return LLMResponse(provider="groq", model=model, content=text)

    def call_gemini(
        self,
        messages: List[Dict[str, str]],
        model: str = "gemini-2.5-flash",
        images: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResponse:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY tanimli degil")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_api_key}"
        contents = []
        last_user_idx = max((i for i, m in enumerate(messages) if m["role"] != "assistant"), default=-1)
        for idx, m in enumerate(messages):
            parts: List[Dict] = [{"text": m["content"]}]
            if images and idx == last_user_idx:
                for img in images:
                    parts.append({
                        "inline_data": {
                            "mime_type": img.get("mime_type", "image/png"),
                            "data": img["data"],
                        }
                    })
            contents.append(
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": parts,
                }
            )
        res = self._post(url, {"Content-Type": "application/json"}, {"contents": contents})
        text = res["candidates"][0]["content"]["parts"][0]["text"]
        return LLMResponse(provider="gemini", model=model, content=text)

    def call_ollama(
        self,
        messages: List[Dict[str, str]],
        model: str = "llama3.1",
        images: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResponse:
        url = f"{self.ollama_base_url}/api/chat"
        ollama_msgs: List[Dict] = []
        last_user_idx = max((i for i, m in enumerate(messages) if m["role"] != "assistant"), default=-1)
        for idx, m in enumerate(messages):
            entry: Dict = {"role": m["role"], "content": m["content"]}
            if images and idx == last_user_idx:
                entry["images"] = [img["data"] for img in images]
            ollama_msgs.append(entry)
        res = self._post(url, {"Content-Type": "application/json"}, {"model": model, "messages": ollama_msgs, "stream": False})
        text = res["message"]["content"]
        return LLMResponse(provider="ollama", model=model, content=text)

    def generate(
        self,
        messages: List[Dict[str, str]],
        priority: Optional[List[str]] = None,
        images: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResponse:
        order = list(priority or ["groq", "gemini", "ollama"])
        # Gorsel eklendiyse multimodal destekli Gemini'yi oncele
        if images and "gemini" in order:
            order = ["gemini"] + [p for p in order if p != "gemini"]

        errors: List[str] = []
        for provider in order:
            try:
                if provider == "groq":
                    if images:
                        continue
                    return self.call_groq(messages)
                if provider == "gemini":
                    return self.call_gemini(messages, images=images)
                if provider == "ollama":
                    return self.call_ollama(messages, images=images)
            except Exception as exc:
                errors.append(f"{provider}: {exc}")
        raise RuntimeError("Tum LLM saglayicilari basarisiz oldu -> " + " | ".join(errors))
