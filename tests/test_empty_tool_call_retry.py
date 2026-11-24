"""Unit tests for progressive nudge retries and short transparent fallback on empty tool-call rounds."""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import app_state
import consciousness.main_loop as main_loop
from consciousness.flow import ConsciousnessFlow
from llm.core.provider import RoundResult
from llm.prompt.sections import PromptPrelude, UserPromptSections
from llm.session import ConversationSession
from tools.core import runtime_manage


class _NoopRateLimiter:
    async def acquire(self) -> None:
        return None


def _setup_round_harness(monkeypatch, *, gen: dict, outcomes: list[RoundResult]):
    """Wire isolated in-memory harness around main_loop._run_one_round."""
    flow = ConsciousnessFlow()
    calls: list[dict] = []
    sleep_observed: dict[str, object] = {}
    outcome_iter = iter(outcomes)

    class _FakeAdapter:
        def call_one_round(
            self,
            system_prompt_builder,
            chat_log,
            generation,
            tool_collection,
            consciousness_flow,
            **kwargs,
        ):
            del system_prompt_builder, tool_collection, consciousness_flow
            calls.append({
                "chat_log": chat_log,
                "generation": copy.deepcopy(generation),
                "assistant_prefill": kwargs.get("assistant_prefill"),
                "usage_feature": kwargs.get("usage_feature"),
                "prompt_sections": kwargs.get("prompt_sections"),
            })
            return next(outcome_iter)

    async def _noop_memory_recall(*_a, **_kw):
        return None

    async def _noop_quote_prefetch(*_a, **_kw):
        return None

    async def _fake_attention_sleep(session, duration_secs, *, pending_wake_after=None):
        del session, pending_wake_after
        sleep_observed["duration_secs"] = duration_secs
        sleep_observed["called"] = sleep_observed.get("called", 0) + 1
        return "timeout"

    def _fake_maintenance(action, *, pause_event=None):
        sleep_observed["maintenance_action"] = action
        if pause_event is not None:
            pause_event.set()
        return {"ok": True, "dry_run": True}

    session = ConversationSession()
    session.set_conversation_meta("group", "12345", "Test Group")
    monkeypatch.setattr(session, "prepare_memory_recall", _noop_memory_recall)
    monkeypatch.setattr(
        session,
        "build_prompt_prelude",
        lambda **_kw: PromptPrelude(system_prompt="SYS"),
    )

    monkeypatch.setattr(app_state, "adapter", _FakeAdapter())
    monkeypatch.setattr(app_state, "consciousness_flow", flow)
    monkeypatch.setattr(app_state, "rate_limiter", _NoopRateLimiter())
    monkeypatch.setattr(app_state, "llm_lock", asyncio.Lock())
    monkeypatch.setattr(app_state, "GEN", gen)

    monkeypatch.setattr(main_loop, "get_platform", lambda _key: SimpleNamespace(prefetch_quoted_messages=_noop_quote_prefetch))
    monkeypatch.setattr(main_loop, "_build_tool_collection", lambda _sess: object())
    monkeypatch.setattr(main_loop, "build_qq_guard_snapshot", lambda _sess: {})
    monkeypatch.setattr(
        main_loop,
        "build_main_user_prompt_sections",
        lambda _sess, generation=None: UserPromptSections(
            world="<world/>",
            output_requirements="BASE_OUTPUT_REQ",
        ),
    )
    monkeypatch.setattr(main_loop._time, "time", lambda: 100.0)
    monkeypatch.setattr(main_loop._time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(runtime_manage, "wait_until_attention", _fake_attention_sleep)
    monkeypatch.setattr(runtime_manage, "schedule_sleep_memory_maintenance_for_runtime", _fake_maintenance)

    return session, flow, calls, sleep_observed


def test_empty_tool_call_recovers_on_first_retry_with_nudge_and_sampling_perturbation(monkeypatch):
    gen = {
        "temperature": 0.7,
        "llm_contents_max_rounds": 10,
        "advanced_sampling": {
            "presence_penalty": {"enabled": True, "value": 0.4},
        },
    }
    orig_gen = copy.deepcopy(gen)

    outcomes = [
        RoundResult(failed=False, had_tool_call=False, cognition="only thinking"),
        RoundResult(
            failed=False,
            had_tool_call=True,
            motive="reply now",
            tool_calls_log=[{
                "namespace": "qq",
                "function": "send_message",
                "arguments": {"message": "hi"},
                "result": {"ok": True},
            }],
        ),
    ]
    session, flow, calls, sleep_observed = _setup_round_harness(monkeypatch, gen=gen, outcomes=outcomes)

    result = asyncio.run(main_loop._run_one_round(session, session.key))

    assert len(calls) == 2
    assert calls[0]["usage_feature"] == "main_round"
    assert calls[0]["prompt_sections"].output_requirements == "BASE_OUTPUT_REQ"

    retry_call = calls[1]
    assert retry_call["usage_feature"] == "main_round_retry_no_tool"
    assert not retry_call["assistant_prefill"]
    nudge = retry_call["prompt_sections"].output_requirements
    assert nudge.startswith("BASE_OUTPUT_REQ")
    assert "[Retry 1/2]" in nudge
    assert "<action>" in nudge
    assert "send_message" in nudge
    assert "runtime_manage" in nudge

    retry_gen = retry_call["generation"]
    assert retry_gen["advanced_sampling"]["presence_penalty"]["enabled"] is False
    assert retry_gen["temperature"] == 0.8
    assert retry_gen["temperature"] <= 1.0
    assert app_state.GEN == orig_gen

    assert result.failed is False
    assert result.had_tool_call is True
    assert sleep_observed == {}
    serialized_flow = json.dumps(flow.dump(), ensure_ascii=False)
    assert "[Retry" not in serialized_flow


def test_empty_tool_call_exhausts_two_retries_then_transparent_3min_fallback(monkeypatch):
    gen = {
        "temperature": 0.7,
        "llm_contents_max_rounds": 10,
        "advanced_sampling": {
            "presence_penalty": {"enabled": True, "value": 0.5},
        },
    }
    orig_gen = copy.deepcopy(gen)

    outcomes = [
        RoundResult(failed=False, had_tool_call=False, cognition="empty 0"),
        RoundResult(failed=False, had_tool_call=False, cognition="empty 1"),
        RoundResult(failed=False, had_tool_call=False, cognition="empty 2"),
    ]
    session, flow, calls, sleep_observed = _setup_round_harness(monkeypatch, gen=gen, outcomes=outcomes)

    result = asyncio.run(main_loop._run_one_round(session, session.key))

    assert len(calls) == 3
    nudge_1 = calls[1]["prompt_sections"].output_requirements
    nudge_2 = calls[2]["prompt_sections"].output_requirements
    assert "[Retry 1/2]" in nudge_1
    assert "[Retry 2/2]" in nudge_2
    assert nudge_1 != nudge_2
    assert calls[1]["generation"]["temperature"] == 0.8
    assert calls[2]["generation"]["temperature"] == 0.9
    assert calls[1]["generation"]["advanced_sampling"]["presence_penalty"]["enabled"] is False
    assert calls[2]["generation"]["advanced_sampling"]["presence_penalty"]["enabled"] is False
    assert not calls[1]["assistant_prefill"]
    assert not calls[2]["assistant_prefill"]
    assert app_state.GEN == orig_gen

    assert sleep_observed["called"] == 1
    assert sleep_observed["duration_secs"] == 3 * 60

    rounds, _meta = flow.dump()
    assert len(rounds) == 1
    stored_round = rounds[0]
    assert stored_round["calls"][0]["name"] == "runtime_manage"
    assert stored_round["calls"][0]["args"] == {"action": "sleep", "minutes": 3}
    resp = stored_round["responses"][0]["response"]
    assert resp["guard"]["error"] == "EMPTY_TOOL_CALL_FALLBACK"
    assert resp["guard"]["fallback"] is True
    assert resp["guard"]["retry_count"] == 2
    assert resp["guard"]["minutes"] == 3
    assert "并非你主动选择休眠" in resp["guard"]["message"]

    serialized_flow = json.dumps(rounds, ensure_ascii=False)
    assert "[Retry 1/2]" not in serialized_flow
    assert "[Retry 2/2]" not in serialized_flow
    assert "zero tool calls" not in serialized_flow

    assert result.had_tool_call is True
    assert result.tool_calls_log[-1]["function"] == "runtime_manage"
    assert result.tool_calls_log[-1]["arguments"] == {"action": "sleep", "minutes": 3}
    assert result.tool_calls_log[-1]["result"]["fallback"] is True
    assert result.tool_calls_log[-1]["result"]["minutes"] == 3
    assert result.tool_calls_log[-1]["result"]["retry_count"] == 2
    assert result.tool_calls_log[-1]["result"]["reason"] == "empty_tool_call_fallback"


def test_empty_tool_call_retry_respects_gen_overrides_without_mutating_gen(monkeypatch):
    gen = {
        "temperature": 0.95,
        "llm_contents_max_rounds": 10,
        "empty_tool_call_max_retries": 1,
        "empty_tool_call_fallback_minutes": 5,
        "advanced_sampling": {
            "presence_penalty": {"enabled": True, "value": 0.3},
        },
    }
    orig_gen = copy.deepcopy(gen)

    outcomes = [
        RoundResult(failed=False, had_tool_call=False, cognition="empty 0"),
        RoundResult(failed=False, had_tool_call=False, cognition="empty 1"),
    ]
    session, flow, calls, sleep_observed = _setup_round_harness(monkeypatch, gen=gen, outcomes=outcomes)

    result = asyncio.run(main_loop._run_one_round(session, session.key))

    assert len(calls) == 2
    assert "[Retry 1/1]" in calls[1]["prompt_sections"].output_requirements
    assert calls[1]["generation"]["temperature"] == 1.0
    assert calls[1]["generation"]["advanced_sampling"]["presence_penalty"]["enabled"] is False
    assert app_state.GEN == orig_gen

    assert sleep_observed["duration_secs"] == 5 * 60
    rounds, _meta = flow.dump()
    assert len(rounds) == 1
    assert rounds[0]["calls"][0]["args"] == {"action": "sleep", "minutes": 5}
    guard = rounds[0]["responses"][0]["response"]["guard"]
    assert guard["minutes"] == 5
    assert guard["retry_count"] == 1
    assert result.tool_calls_log[-1]["arguments"] == {"action": "sleep", "minutes": 5}
    assert result.tool_calls_log[-1]["result"]["minutes"] == 5
    assert result.tool_calls_log[-1]["result"]["retry_count"] == 1
    assert result.tool_calls_log[-1]["result"]["reason"] == "empty_tool_call_fallback"
