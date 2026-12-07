import json
from typing import Any, Callable, Dict, List, Optional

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
    """Hafiza + Coklu Adim Planlama (ReAct) + Arac Zinciri + Gorsel + Son Yanit Sentezi."""

    def __init__(self, router: LLMRouter, memory: MemoryStore, tools: ToolRegistry, max_steps: int = 4) -> None:
        self.router = router
        self.memory = memory
        self.tools = tools
        self.max_steps = max_steps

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

    def run(
        self,
        session_id: str,
        user_query: str,
        images: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        related = self.memory.search_similar(user_query, top_k=3, session_id=session_id)
        filtered = [f"[{item['role']}] {item['content']}" for sim, item in related if sim >= 0.25]
        context_block = "\n".join(filtered) if filtered else "(Ilgili gecmis kayit yok)"

        system_prompt = (
            "Sen MyAgent asistanisin. Kullanici istegini analiz et ve SADECE gecerli JSON formatinda yanit ver:\n"
            '{"plan": ["adim1"], "tool": "arac_adi_veya_none", "tool_args": {}, "reply": "son_yanit"}\n'
            "Bir arac kullanman gerekiyorsa `tool` ve `tool_args` alanlarini doldur. "
            "Yuklu PDF veya dokumanlardan bilgi soruldugunda `search_documents` aracini kullan. "
            "Birden fazla araca ihtiyacin varsa her adimda siradaki araci cagir; tum bilgiler hazir olunca `tool: \"none\"` ile `reply` alaninda son yaniti ver.\n"
            f"Mevcut Araclar:\n{self.tools.list_descriptions()}\n"
            f"Ilgili Bellek:\n{context_block}"
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]

        plan_steps: List[Dict[str, Any]] = []
        tool_trace: List[Dict[str, Any]] = []
        last_tool_name = "none"
        last_tool_output: Any = None
        final_reply = ""
        last_provider = ""
        last_model = ""
        task_id = self.memory.save_task(user_query, "in_progress", [])

        for step_idx in range(1, self.max_steps + 1):
            llm_res = self.router.generate(messages, images=images if step_idx == 1 else None)
            last_provider = llm_res.provider
            last_model = llm_res.model
            parsed = self._parse_json_reply(llm_res.content)

            if not plan_steps and parsed.get("plan"):
                plan_steps = [{"step": s, "done": True} for s in parsed.get("plan", [])]

            tool_name = (parsed.get("tool") or "none").strip()
            tool_args = parsed.get("tool_args") or {}

            if not tool_name or tool_name == "none":
                final_reply = parsed.get("reply") or llm_res.content
                break

            last_tool_name = tool_name
            try:
                tool_output = self.tools.execute(tool_name, **tool_args)
                last_tool_output = tool_output
                output_str = json.dumps(tool_output, ensure_ascii=False)
            except Exception as exc:
                tool_output = {"error": str(exc)}
                last_tool_output = tool_output
                output_str = json.dumps(tool_output, ensure_ascii=False)

            tool_trace.append({
                "step": step_idx,
                "tool": tool_name,
                "args": tool_args,
                "output": tool_output,
            })

            messages.append({"role": "assistant", "content": llm_res.content})
            messages.append({
                "role": "user",
                "content": (
                    f"Arac ({tool_name}) ciktisi: {output_str}\n"
                    "Baska bir arac gerekiyorsa yine JSON ile cagir; yeterli bilgi toplandiysa `tool: \"none\"` secip `reply` alaninda kullaniciya net Turkce son yaniti ver."
                ),
            })
        else:
            synth_messages = [
                {
                    "role": "system",
                    "content": "Sen MyAgent asistanisin. Asagidaki arac ciktilarini kullanarak kullaniciya kisa, net ve dogal Turkce bir yanit ver.",
                },
                {
                    "role": "user",
                    "content": f"Soru: {user_query}\nArac adimlari: {json.dumps(tool_trace, ensure_ascii=False)}",
                },
            ]
            synth_res = self.router.generate(synth_messages)
            last_provider = synth_res.provider
            last_model = synth_res.model
            final_reply = synth_res.content

        self.memory.update_task(task_id, "completed", plan_steps)
        stored_query = f"[Gorsel eklendi] {user_query}" if images else user_query
        self.memory.add_memory(session_id, "user", stored_query)
        self.memory.add_memory(session_id, "assistant", final_reply)

        return {
            "provider": last_provider,
            "model": last_model,
            "task_id": task_id,
            "plan": plan_steps,
            "tool_used": last_tool_name,
            "tool_output": last_tool_output,
            "tool_trace": tool_trace,
            "reply": final_reply,
        }
