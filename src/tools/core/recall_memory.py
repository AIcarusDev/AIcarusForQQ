"""Active memory recall tool using the shared formal recall facade."""

import asyncio
from typing import Any, Callable

from pydantic import Field

from tools._async_bridge import run_coroutine_sync
from tools.contract import ToolArgsModel, ToolContract


class RecallMemoryArgs(ToolArgsModel):
    query: str = Field(
        min_length=1,
        description="检索关键词（联想词、近义词、相关概念皆可，会做中文分词）。",
    )


TOOL_CONTRACT = ToolContract(
    name="recall_memory",
    description=(
        "主动回忆某件事。当你直觉上觉得记得某事但细节模糊时使用。"
        "输入联想词或相关概念。"
    ),
    args_model=RecallMemoryArgs,
)

REQUIRES_CONTEXT: list[str] = ["session"]
PARALLEL_SAFE = True
PARALLEL_KEY = "session_read"


def make_handler(session: Any) -> Callable:
    def execute(query: str, **kwargs) -> dict:
        import app_state
        from memory.candidate_bridge import is_candidate_memory_enabled, recall_for_tool
        from memory.recall.recall_query import build_recall_query_facets, recall_events_from_facets

        kw = (query or "").strip()
        if is_candidate_memory_enabled():
            return recall_for_tool(kw, session, limit=5)

        loop: asyncio.AbstractEventLoop | None = app_state.main_loop
        if loop is None or not loop.is_running():
            return {"error": "主事件循环不可用"}

        # 推导 sender_id 与 context_scope
        sender_id = ""
        for m in reversed(session.context_messages):
            if m.get("role") == "user" and m.get("sender_id"):
                sender_id = str(m["sender_id"])
                break
        sender_entity = f"User:qq_{sender_id}" if sender_id else ""

        conv_type = getattr(session, "conv_type", "") or ""
        conv_id = getattr(session, "conv_id", "") or ""
        context_scope = f"{conv_type}:qq_{conv_id}" if conv_type and conv_id else ""

        async def _recall() -> list[dict]:
            return await recall_events_from_facets(
                sender_entity=sender_entity,
                context_scope=context_scope,
                limit=10,
                facets=build_recall_query_facets(
                    latest_user_text=kw,
                    min_query_chars=2,
                ),
            )

        try:
            events = run_coroutine_sync(_recall(), loop, timeout=10)
        except Exception as e:
            return {"error": f"召回失败: {e}"}

        if not events:
            return {"found": 0, "memories": [], "note": "未找到相关记忆"}

        memories = []
        for e in events:
            memories.append({
                "id": e.get("event_id"),
                "kind": e.get("memory_kind", "event"),
                "summary": e.get("summary", ""),
                "event_type": e.get("event_type", ""),
                "modality": e.get("modality", ""),
                "ctx": e.get("context_type", ""),
                "confidence": round(float(e.get("confidence") or 0.0), 2),
            })
        return {"found": len(memories), "memories": memories}

    return execute
