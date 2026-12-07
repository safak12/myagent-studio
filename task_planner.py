import json
from typing import Any, Callable, Dict

from llm_router import LLMRouter
from memory_store import MemoryStore


class ToolRegistry:
    """Ajanin cagirabilecegi araclarin kayit ve calistirma katmani."""

    def __init__(self) -> None:
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, description: str, fn: Callable[..., Any]) -> None:
        self._tools[name] = {"description": description, "fn": fn}

    def list_descriptions(self) -> str:
        return "\n".join(f"- {name}: {meta['description']}" for name, meta in self._tools.items())

    def execute(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"Bilinmeyen arac: {name}")
        return self._tools[name]["fn"](**kwargs)


class AgentOrchestrator:
    """Hafiza + Planlama + Arac Yonlendirme + Son Yanit Sentezi dongusu."""

    def __init__(self, router: LLMRouter, memory: MemoryStore, tools: ToolRegistry) -> None:
        self.router = router
        self.memory = memory
        self.tools = tools

    @staticmethod
    def _parse_json_reply(raw: str) -> Dict[str, Any]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3:
                cleaned = "\n".join(lines[1:-1]).strip()
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        return {"plan": ["dogrudan_yanit"], "tool": "none", "tool_args": {}, "reply": raw}

    def run(self, session_id: str, user_query: str) -> Dict[str, Any]:
        related = self.memory.search_similar(user_query, top_k=3, session_id=session_id)
        filtered = [f"[{item['role']}] {item['content']}" for sim, item in related if sim >= 0.25]
        context_block = "\n".join(filtered) if filtered else "(Ilgili gecmis kayit yok)"

        system_prompt = (
            "Sen MyAgent asistanisin. Kullanici istegini analiz et ve SADECE gecerli JSON formatinda yanit ver:\n"
            '{"plan": ["adim1"], "tool": "arac_adi_veya_none", "tool_args": {}, "reply": "son_yanit"}\n'
            "Bir arac kullanman gerekiyorsa `tool` ve `tool_args` alanlarini doldur. "
            "Yuklu PDF veya dokumanlardan bilgi soruldugunda `search_documents` aracini kullan.\n"
            f"Mevcut Araclar:\n{self.tools.list_descriptions()}\n"
            f"Ilgili Bellek:\n{context_block}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]
        llm_res = self.router.generate(messages)
        parsed = self._parse_json_reply(llm_res.content)

        plan_steps = [{"step": s, "done": True} for s in parsed.get("plan", [])]
        task_id = self.memory.save_task(user_query, "in_progress", plan_steps)

        tool_name = parsed.get("tool", "none")
        tool_output = None
        final_reply = parsed.get("reply", llm_res.content)

        if tool_name and tool_name != "none":
            try:
                tool_output = self.tools.execute(tool_name, **(parsed.get("tool_args") or {}))
                synth_messages = [
                    {
                        "role": "system",
                        "content": "Sen MyAgent asistanisin. Asagidaki arac ciktisini kullanarak kullaniciya kisa, net ve dogal Turkce bir yanit ver.",
                    },
                    {
                        "role": "user",
                        "content": f"Soru: {user_query}\nArac ({tool_name}) ciktisi: {json.dumps(tool_output, ensure_ascii=False)}",
                    },
                ]
                synth_res = self.router.generate(synth_messages)
                final_reply = synth_res.content
            except Exception as exc:
                tool_output = {"error": str(exc)}
                final_reply = f"Arac calistirilirken hata olustu ({tool_name}): {exc}"

        self.memory.update_task(task_id, "completed", plan_steps)
        self.memory.add_memory(session_id, "user", user_query)
        self.memory.add_memory(session_id, "assistant", final_reply)

        return {
            "provider": llm_res.provider,
            "model": llm_res.model,
            "task_id": task_id,
            "plan": plan_steps,
            "tool_used": tool_name,
            "tool_output": tool_output,
            "reply": final_reply,
        }
