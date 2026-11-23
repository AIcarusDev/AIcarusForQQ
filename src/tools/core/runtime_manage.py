"""Core runtime state management tool."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Annotated, Any, Literal

from pydantic import Field, RootModel

from tools._async_bridge import LoopStoppedError, run_coroutine_sync
from tools.contract import ToolArgsModel, ToolContract

logger = logging.getLogger("AICQ.tools.runtime_manage")

TOOL_KIND = "runtime_manage"
_SLEEP_MAINTENANCE_LOCK = threading.Lock()


class WaitActionArgs(ToolArgsModel):
    action: Literal["wait"] = Field(
        description="等待一小段时间，然后进入下一轮观察。",
    )
    seconds: int | None = Field(
        default=10,
        ge=1,
        le=180,
        description="范围 1~180，单位秒，默认 10。",
    )


class IdleActionArgs(ToolArgsModel):
    action: Literal["idle"] = Field(
        description="闲置，当已经多次等待，已经暂时没什么事情要做的时候可以先闲置。",
    )
    minutes: int | None = Field(
        default=5,
        ge=1,
        le=60,
        description="范围 1~60，单位分钟，默认 5。",
    )


class SleepActionArgs(ToolArgsModel):
    action: Literal["sleep"] = Field(
        description="睡觉，当觉得没有更多要做的事，且之后大概率也不会有什么事时可以睡觉。",
    )
    minutes: int | None = Field(
        default=480,
        ge=30,
        le=600,
        description="范围 30~600，单位分钟，默认 480。",
    )


class RuntimeManageArgs(
    RootModel[
        Annotated[
            WaitActionArgs | IdleActionArgs | SleepActionArgs,
            Field(discriminator="action"),
        ]
    ]
):
    pass


TOOL_CONTRACT = ToolContract(
    name="runtime_manage",
    description=(
        "核心的运行状态管理工具，实现等待、闲置（发呆）、休眠（睡觉）。"
        "idle 期间会概率性地唤醒。"
        "sleep 期间若收到需要注意的事件（例如群聊@/私聊消息）会唤醒。"
        "注意：idle/sleep 在一些情况下，会导致你错过想反应的事件"
        "（例如群聊的连贯社交中，你的交互对象很可能不会专门 @ 你，此时若直接进入 idle/sleep 可能导致他人感觉对话流直接中断）"
        "建议：优先 wait、避免直接 idle/sleep；wait 不要直接写大时长，从 15 秒开始递进延长。"
    ),
    args_model=RuntimeManageArgs,
)


def _coerce_positive_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = int(default)
    return max(minimum, min(maximum, parsed))


def _elapsed_and_remaining(request_started_at: Any, target_seconds: float) -> tuple[float, float]:
    now = time.time()
    try:
        started_at = float(request_started_at)
    except (TypeError, ValueError):
        started_at = now
    if started_at <= 0 or started_at > now + 1:
        started_at = now
    elapsed_since_request = max(0.0, now - started_at)
    remaining = max(0.0, float(target_seconds) - elapsed_since_request)
    return elapsed_since_request, remaining


def _session_meta(session) -> dict[str, Any]:
    return {
        "type": getattr(session, "conv_type", ""),
        "id": getattr(session, "conv_id", ""),
        "name": getattr(session, "conv_name", ""),
    }


def _consume_wake_metadata(session) -> tuple[str, str | None]:
    wake_reason = str(getattr(session, "last_wake_reason", "") or "").strip()
    wake_from = getattr(session, "sleep_wake_from", None)
    session.last_wake_reason = ""
    session.sleep_wake_from = None
    return wake_reason, wake_from


def _consume_pending_wake_if_current(session, pending_wake_after: Any = None) -> bool:
    if not getattr(session, "sleep_pending_wake", False):
        return False

    try:
        pending_at = float(getattr(session, "sleep_pending_wake_at", 0.0) or 0.0)
    except (TypeError, ValueError):
        pending_at = 0.0

    try:
        threshold = float(pending_wake_after)
    except (TypeError, ValueError):
        threshold = 0.0

    if threshold <= 0 or (pending_at > 0 and pending_at >= threshold):
        session.sleep_pending_wake = False
        session.sleep_pending_wake_at = 0.0
        return True

    session.sleep_pending_wake = False
    session.sleep_pending_wake_at = 0.0
    session.last_wake_reason = ""
    session.sleep_wake_from = None
    return False


async def wait_until_attention(session, duration_secs: float, *, pending_wake_after: Any = None) -> str:
    import app_state
    from platforms.focus import current_focus_key

    hub = getattr(app_state, "runtime_event_hub", None)
    target = current_focus_key(getattr(app_state, "current_focus", None)) or ""
    if duration_secs <= 0:
        if _consume_pending_wake_if_current(session, pending_wake_after):
            return "woken"
        if hub is not None:
            events = await hub.wait(timeout=0, target=target)
            if events:
                session._runtime_wake_events = events
                first = events[0]
                if first.get("type") == "attention":
                    session.last_wake_reason = str(first.get("reason") or "")
                    session.sleep_wake_from = first.get("from")
                return "woken"
        return "timeout"

    ev = asyncio.Event()
    session.sleep_wake_event = ev
    session.sleep_arming = False
    if _consume_pending_wake_if_current(session, pending_wake_after):
        ev.set()
    event_task = None
    try:
        session_task = asyncio.create_task(ev.wait())
        tasks: set[asyncio.Task] = {session_task}
        if hub is not None:
            event_task = asyncio.create_task(hub.wait(timeout=duration_secs, target=target))
            tasks.add(event_task)
        done, pending = await asyncio.wait(tasks, timeout=duration_secs, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if not done:
            return "timeout"
        if event_task is not None and event_task in done:
            events = event_task.result()
            if events:
                session._runtime_wake_events = events
                first = events[0]
                if first.get("type") == "attention":
                    session.last_wake_reason = str(first.get("reason") or "")
                    session.sleep_wake_from = first.get("from")
                return "woken"
        return "woken" if session_task in done and session_task.result() else "timeout"
    finally:
        if session.sleep_wake_event is ev:
            session.sleep_wake_event = None
        session.sleep_arming = False


def build_runtime_result(
    session,
    *,
    action: str,
    requested_seconds: float,
    waited_seconds: float,
    elapsed_since_request: float,
    reason: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": True,
        "action": action,
        "resumed": reason,
        "requested_seconds": round(float(requested_seconds), 1),
        "waited_seconds": round(max(0.0, float(waited_seconds)), 1),
        "elapsed_seconds": round(max(0.0, float(elapsed_since_request)), 1),
    }
    if session is not None:
        result["current_session"] = _session_meta(session)
    if reason == "woken" and session is not None:
        events = getattr(session, "_runtime_wake_events", None)
        if isinstance(events, list) and events:
            result["events"] = events
        session._runtime_wake_events = []
        wake_reason, wake_from = _consume_wake_metadata(session)
        if wake_reason:
            result["woke_up_because"] = wake_reason
        if wake_from:
            result["woke_from"] = wake_from
    return result


def repair_schema_args(args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(args, dict):
        return args, []
    repaired = dict(args)
    changes: list[str] = []
    action = str(repaired.get("action") or "").strip().lower()
    if action and repaired.get("action") != action:
        repaired["action"] = action
        changes.append("action: normalized")
    if action == "wait":
        if isinstance(repaired.get("seconds"), str):
            stripped = str(repaired["seconds"]).strip()
            if stripped.isdigit():
                repaired["seconds"] = int(stripped)
                changes.append("seconds: string -> int")
    if action in {"idle", "sleep"}:
        if isinstance(repaired.get("minutes"), str):
            stripped = str(repaired["minutes"]).strip()
            if stripped.isdigit():
                repaired["minutes"] = int(stripped)
                changes.append("minutes: string -> int")
    return repaired, changes


def _execute_wait(seconds: object, request_started_at: object) -> dict[str, Any]:
    import app_state
    from llm.session import sessions
    from platforms.focus import current_focus_key

    requested_seconds = _coerce_positive_int(seconds, 10, 1, 180)
    elapsed_before_wait, remaining = _elapsed_and_remaining(request_started_at, requested_seconds)
    started_wait = time.time()
    focus_key = current_focus_key(app_state.current_focus)
    session = sessions.get(focus_key) if focus_key else None
    try:
        if session is not None and app_state.main_loop is not None and app_state.main_loop.is_running():
            session.sleep_wake_action = "wait"
            session.sleep_arming = True
            reason = run_coroutine_sync(
                wait_until_attention(session, remaining, pending_wake_after=request_started_at),
                app_state.main_loop,
                timeout=None,
            )
        else:
            if remaining > 0:
                time.sleep(remaining)
            reason = "timeout"
    except (KeyboardInterrupt, LoopStoppedError):
        logger.info("[runtime_manage] wait 被外部中断")
        return {"ok": False, "error": "runtime_manage wait 中断：进程被外部关闭"}
    finally:
        if session is not None:
            session.sleep_wake_action = ""
            session.sleep_arming = False

    waited_seconds = time.time() - started_wait
    elapsed_total = elapsed_before_wait + waited_seconds
    logger.info(
        "[runtime_manage] wait 完成 requested=%ss waited=%.1fs elapsed=%.1fs",
        requested_seconds,
        waited_seconds,
        elapsed_total,
    )
    return build_runtime_result(
        session,
        action="wait",
        requested_seconds=requested_seconds,
        waited_seconds=waited_seconds,
        elapsed_since_request=elapsed_total,
        reason=reason,
    )


def _execute_attention_sleep(action: str, minutes: object, request_started_at: object) -> dict[str, Any]:
    import app_state
    from llm.session import sessions
    from platforms.focus import current_focus_key

    loop = app_state.main_loop
    if loop is None or not loop.is_running():
        return {"ok": False, "error": "主事件循环不可用"}

    focus_key = current_focus_key(app_state.current_focus)
    session = sessions.get(focus_key) if focus_key else None
    if session is None:
        return {"ok": False, "error": "无当前焦点会话"}

    if action == "idle":
        requested_minutes = _coerce_positive_int(minutes, 5, 1, 60)
    else:
        requested_minutes = _coerce_positive_int(minutes, 480, 30, 600)
    requested_seconds = requested_minutes * 60
    started_wait = time.time()
    maintenance: dict[str, Any] | None = None
    sleep_finished = threading.Event() if action == "sleep" else None

    try:
        session.sleep_wake_action = action
        session.sleep_arming = True
        maintenance = schedule_sleep_memory_maintenance_for_runtime(action, pause_event=sleep_finished)
        _, remaining = _elapsed_and_remaining(request_started_at, requested_seconds)
        reason = run_coroutine_sync(
            wait_until_attention(
                session,
                remaining,
                pending_wake_after=request_started_at,
            ),
            loop,
            timeout=None,
        )
    except LoopStoppedError:
        session.sleep_arming = False
        session.sleep_wake_action = ""
        logger.info("[runtime_manage] %s 事件循环已停止，提前中断", action)
        return {"ok": False, "error": f"runtime_manage {action} 中断：进程被外部关闭"}
    except Exception as exc:
        session.sleep_arming = False
        session.sleep_wake_action = ""
        logger.warning("[runtime_manage] %s 异常: %s", action, exc)
        return {"ok": False, "error": f"runtime_manage {action} 异常: {exc}"}
    finally:
        session.sleep_wake_action = ""
        if sleep_finished is not None:
            sleep_finished.set()

    waited_seconds = time.time() - started_wait
    elapsed_total = _elapsed_and_remaining(request_started_at, requested_seconds)[0]
    result = build_runtime_result(
        session,
        action=action,
        requested_seconds=requested_seconds,
        waited_seconds=waited_seconds,
        elapsed_since_request=elapsed_total,
        reason=reason,
    )
    if maintenance is not None:
        result["memory_maintenance"] = maintenance
    logger.info(
        "[runtime_manage] %s 完成 requested=%ss waited=%.1fs reason=%s focus=%s",
        action,
        requested_seconds,
        waited_seconds,
        reason,
        focus_key,
    )
    return result


def schedule_sleep_memory_maintenance_for_runtime(
    action: str,
    *,
    pause_event: threading.Event | None = None,
) -> dict[str, Any] | None:
    if action != "sleep":
        return None
    from memory.candidate_bridge import is_candidate_memory_enabled

    if is_candidate_memory_enabled():
        logger.info("[runtime_manage] sleep 旧记忆维护跳过：candidate 记忆模式已启用")
        return {
            "ok": True,
            "scheduled": False,
            "completed": False,
            "skipped": True,
            "reason": "candidate_memory_enabled",
        }
    if not _SLEEP_MAINTENANCE_LOCK.acquire(blocking=False):
        logger.info("[runtime_manage] sleep 记忆维护跳过：已有维护正在运行")
        return {
            "ok": True,
            "scheduled": False,
            "completed": False,
            "skipped": True,
            "reason": "memory_maintenance_already_running",
        }
    result_box: dict[str, Any] = {}
    started_at = time.monotonic()

    def worker() -> None:
        try:
            from memory.maintenance.workflow import run_memory_maintenance

            result_box["result"] = run_memory_maintenance(
                trigger="runtime_manage.sleep",
                pause_event=pause_event,
            )
        except Exception as exc:
            logger.warning("[runtime_manage] sleep 记忆维护失败: %s", exc, exc_info=True)
            result_box["result"] = {"ok": False, "error": str(exc)}
        finally:
            result = result_box.get("result")
            elapsed = max(0.0, time.monotonic() - started_at)
            if isinstance(result, dict):
                _log_sleep_memory_maintenance_result(
                    result,
                    elapsed_seconds=elapsed,
                    background=True,
                )
            else:
                logger.warning(
                    "[runtime_manage] sleep 记忆维护没有返回有效结果 elapsed=%.1fs background=%s",
                    elapsed,
                    True,
                )
            _SLEEP_MAINTENANCE_LOCK.release()

    logger.info("[runtime_manage] sleep 记忆维护已调度，后台运行")
    thread = threading.Thread(
        target=worker,
        name="memory-sleep-maintenance",
        daemon=True,
    )
    thread.start()
    return {
        "ok": True,
        "scheduled": True,
        "completed": False,
        "reason": "memory_maintenance_scheduled",
    }


def _log_sleep_memory_maintenance_result(
    result: dict[str, Any],
    *,
    elapsed_seconds: float,
    background: bool,
) -> None:
    summary = result.get("maintenance_summary", {})
    if not isinstance(summary, dict):
        summary = {}
    logger.info(
        "[runtime_manage] sleep 记忆维护完成 ok=%s elapsed=%.1fs background=%s dry_run=%s solidify=%s algorithmic_storyline=%s algorithmic_storylines=%s pending_candidate_storylines=%s candidate_storylines_written=%s summary_tasks_queued=%s summary_done=%s summaries_ready=%s",
        summary.get("ok", result.get("ok")),
        elapsed_seconds,
        background,
        summary.get("dry_run", result.get("dry_run")),
        summary.get("solidify", result.get("solidify")),
        summary.get("algorithmic_storyline"),
        summary.get("algorithmic_storylines"),
        summary.get("pending_candidate_storylines"),
        summary.get("candidate_storylines_written"),
        summary.get("summary_tasks_queued"),
        summary.get("summary_done"),
        summary.get("summaries_ready"),
    )


def _run_memory_maintenance_for_action(action: str) -> dict[str, Any] | None:
    return schedule_sleep_memory_maintenance_for_runtime(action)


def execute(action: str, seconds: int | None = None, minutes: int | None = None, **kwargs) -> dict:
    action = str(action or "").strip().lower()
    request_started_at = kwargs.get("_request_started_at")
    if action == "wait":
        return _execute_wait(seconds if seconds is not None else 10, request_started_at)
    if action in {"idle", "sleep"}:
        return _execute_attention_sleep(action, minutes, request_started_at)
    return {"ok": False, "error": f"未知 runtime_manage.action: {action!r}"}
