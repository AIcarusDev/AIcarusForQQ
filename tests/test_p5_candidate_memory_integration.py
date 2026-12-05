"""End-to-end offline smoke tests for P5 candidate memory wiring in AIcarusForQQ."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_p5_candidate_memory_end_to_end_and_one_click_legacy_rollback(tmp_path, monkeypatch):
    import app_state
    import database
    from llm.prompt.user_prompt_builder import build_main_user_prompt_sections
    from llm.session import ConversationSession, sessions
    from memory.candidate_bridge import reset_candidate_memory_adapter
    from tools.core import recall_memory

    reset_candidate_memory_adapter()
    orig_db_path = database.DB_PATH
    orig_config = app_state.config
    orig_sessions = dict(sessions)
    orig_flow = app_state.consciousness_flow
    orig_ns_state = app_state.namespace_runtime_state
    orig_focus = app_state.current_focus

    aicq_db = tmp_path / "aicq_test.db"
    cand_db = tmp_path / "p5_cand" / "candidate_memory.db"
    cand_blobs = tmp_path / "p5_cand" / "blobs"
    cand_trace = tmp_path / "logs" / "p5_memory_trace.jsonl"

    monkeypatch.setattr(database, "DB_PATH", str(aicq_db))
    monkeypatch.setattr(app_state, "SELF_NAME", "测试Bot")
    monkeypatch.setattr(app_state, "TIMEZONE", ZoneInfo("Asia/Shanghai"))
    monkeypatch.setattr(app_state, "consciousness_flow", None)
    monkeypatch.setattr(app_state, "namespace_runtime_state", None)
    monkeypatch.setattr(app_state, "adapter", None)
    monkeypatch.setattr(app_state, "GEN", None)
    monkeypatch.setattr(
        app_state,
        "config",
        {
            "memory": {
                "engine": "candidate",
                "events": {"recall_limit": 5, "world_query_chunks": 4, "cognition_query_chunks": 2},
                "candidate": {
                    "db_path": str(cand_db),
                    "blob_dir": str(cand_blobs),
                    "trace_log_path": str(cand_trace),
                    "max_bytes": 1024,
                    "top_k": 5,
                    "presence_render_enabled": True,
                    "presence_max_extra_bytes": 128,
                    "chat_min_quota_ratio": 0.5,
                    "active_window_sec": 600.0,
                },
            }
        },
    )

    try:
        asyncio.run(database.init_db())
        sessions.clear()

        s_group_a = ConversationSession()
        s_group_a._timezone = ZoneInfo("Asia/Shanghai")
        s_group_a.set_conversation_meta("group", "10001", "群一", member_count=115)
        sessions[s_group_a.key] = s_group_a

        s_dm = ConversationSession()
        s_dm._timezone = ZoneInfo("Asia/Shanghai")
        s_dm.set_conversation_meta("private", "20002", "私聊友")
        sessions[s_dm.key] = s_dm

        s_group_b = ConversationSession()
        s_group_b._timezone = ZoneInfo("Asia/Shanghai")
        s_group_b.set_conversation_meta("group", "30003", "群二", member_count=42)
        sessions[s_group_b.key] = s_group_b

        async def _ingest_and_recall():
            # 1. Bypass A: silent message in Group A + visible message in Group A + DM message
            await database.save_chat_message(
                s_group_a.key,
                {
                    "role": "user",
                    "message_id": "msg_silent_1",
                    "sender_id": "u_a1",
                    "sender_card": "群友甲",
                    "timestamp": "2026-11-24T01:10:00+08:00",
                    "content": "群里早点提到的白瓷茶壶暗号881。",
                },
            )
            await database.save_chat_message(
                s_group_a.key,
                {
                    "role": "user",
                    "message_id": "msg_seen_2",
                    "sender_id": "u_a2",
                    "sender_card": "群友乙",
                    "timestamp": "2026-11-24T01:12:00+08:00",
                    "content": "我也记住白瓷茶壶要在北门取。",
                },
            )
            await database.save_chat_message(
                s_dm.key,
                {
                    "role": "user",
                    "message_id": "msg_dm_1",
                    "sender_id": "20002",
                    "sender_nickname": "私聊友",
                    "timestamp": "2026-11-24T01:13:00+08:00",
                    "content": "私聊确认白瓷茶壶还配了竹托盘。",
                },
            )

            # 2. Bypass B: bot turn in Group A observing ONLY msg_seen_2 in world_xml + browser + workspace >20KB + control skip + cognition
            big_page = "白瓷茶壶鉴赏背景材料 " + ("博物馆展品说明XYZ " * 1600)
            await database.save_bot_turn(
                turn_id="turn_p5_1",
                conv_type="group",
                conv_id="10001",
                result={"cognition": "群友正在核对白瓷茶壶的配件和地点", "tools": ["browser.web_extract"]},
                tool_calls_log=[
                    {
                        "namespace": "core",
                        "function": "runtime_manage",
                        "call_id": "c0",
                        "arguments": {"action": "wait"},
                        "result": {"ok": True},
                    },
                    {
                        "namespace": "browser",
                        "function": "web_extract",
                        "call_id": "c1",
                        "arguments": {"url": "https://example.org/porcelain"},
                        "result": {"url": "https://example.org/porcelain", "title": "白瓷茶壶图录", "content": big_page},
                    },
                    {
                        "namespace": "workspace",
                        "function": "read_file",
                        "call_id": "c2",
                        "arguments": {"path": "/tmp/porcelain_notes.txt"},
                        "result": {"path": "/tmp/porcelain_notes.txt", "content": "竹托盘尺寸核对笔记", "ok": True},
                    },
                ],
                world_xml='<world><message id="msg_seen_2" timestamp="刚刚"><content>seen</content></message></world>',
            )

            # 3. Cross-channel recall in Group B (global, zero isolation)
            s_group_b.add_to_context(
                {
                    "role": "user",
                    "message_id": "msg_gb_q",
                    "sender_id": "u_b1",
                    "sender_name": "群友丙",
                    "timestamp": "2026-11-24T01:15:00+08:00",
                    "content": "白瓷茶壶和竹托盘后来定在哪取？",
                }
            )
            passive_decision = await s_group_b.prepare_memory_recall(evaluate_activation=True)
            assert passive_decision is not None
            assert passive_decision.activated is False
            assert passive_decision.reason == "p5_option_a_shadow_only"

            normal_decision = await s_group_b.prepare_memory_recall(evaluate_activation=False)
            assert normal_decision is None
            sections = build_main_user_prompt_sections(s_group_b)
            return sections

        sections = asyncio.run(_ingest_and_recall())
        mem_root = ET.fromstring(sections.memory)
        assert mem_root.tag == "memory"
        mem_nodes = mem_root.findall("mem")
        assert len(mem_nodes) >= 2
        assert not any(el.tag == "cog" for el in mem_root)
        chs = {el.attrib["ch"] for el in mem_nodes}
        assert "qq/grp:10001" in chs
        assert "qq/dm:20002" in chs
        with_by_ch = {el.attrib["ch"]: el.attrib.get("with", "") for el in mem_nodes}
        assert with_by_ch["qq/grp:10001"].startswith("115p:")
        assert with_by_ch["qq/dm:20002"] == "2p:私聊友"

        # 4. Active recall_memory tool
        tool_handler = recall_memory.make_handler(s_group_b)
        tool_res = tool_handler("白瓷茶壶 图录")
        assert tool_res["found"] >= 2
        assert any(item["kind"] == "chat" for item in tool_res["memories"])
        assert any(item["kind"] == "browser" for item in tool_res["memories"])

        # 5. Observed-by-bot & diagnostic JSONL checks
        from memory.candidate_bridge import get_candidate_memory_adapter

        adapter = get_candidate_memory_adapter()
        assert adapter.is_observed_by_bot("chat:qq:group:10001:msg_silent_1") is False
        assert adapter.is_observed_by_bot("chat:qq:group:10001:msg_seen_2") is True
        assert adapter.engine.ledger.verify_integrity() is True

        trace_lines = cand_trace.read_text(encoding="utf-8").splitlines()
        assert len(trace_lines) >= 3
        last_trace = json.loads(trace_lines[-1])
        assert 0.0 <= last_trace["with_attr_coverage_ratio"] <= 1.0
        assert "shadow_activation_strength" in last_trace
        assert "annotation_slots" in last_trace
        assert "chat" in last_trace["injected_bytes_by_kind"]

        # 6. Verify AICQ.db stayed untouched by candidate schema & verify 1-click legacy rollback
        with sqlite3.connect(aicq_db) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            assert "events_v2" not in tables

        before_cand_count = adapter.engine.ledger.count()
        monkeypatch.setattr(
            app_state,
            "config",
            {
                "memory": {
                    "engine": "legacy",
                    "events": {"recall_limit": 5, "world_query_chunks": 4, "cognition_query_chunks": 2},
                }
            },
        )
        # Mock legacy recall dependencies so rollback renders cleanly offline
        import memory as _legacy_memory
        import platforms.qq.unread as _qq_unread

        monkeypatch.setattr(_qq_unread, "build_unread_info_xml", lambda *_a, **_kw: "")

        async def _fake_load_events(**_kw):
            return []

        monkeypatch.setattr("memory.repo.events.load_events_for_recall", _fake_load_events)
        monkeypatch.setattr(database, "get_nicknames_by_qq_ids", lambda _ids: asyncio.sleep(0, result={}))

        async def _legacy_roundtrip():
            await database.save_chat_message(
                s_group_a.key,
                {
                    "role": "user",
                    "message_id": "msg_after_rollback",
                    "sender_id": "u_a1",
                    "sender_name": "群友甲",
                    "timestamp": "2026-11-24T01:20:00+08:00",
                    "content": "切回 legacy 后不应再写候选库。",
                },
            )
            await s_group_b.prepare_memory_recall(evaluate_activation=False)
            return build_main_user_prompt_sections(s_group_b)

        rollback_sections = asyncio.run(_legacy_roundtrip())
        assert "<memory>" in rollback_sections.memory
        assert adapter.engine.ledger.count() == before_cand_count
        assert _legacy_memory is not None
    finally:
        reset_candidate_memory_adapter()
        sessions.clear()
        sessions.update(orig_sessions)
        app_state.config = orig_config
        app_state.consciousness_flow = orig_flow
        app_state.namespace_runtime_state = orig_ns_state
        app_state.current_focus = orig_focus
        database.DB_PATH = orig_db_path


def test_p5_candidate_mode_blocks_legacy_archive_and_sleep_maintenance(monkeypatch):
    import app_state
    import memory.maintenance.workflow as maint_wf
    from memory.event_extraction import workflow as extract_wf
    from tools.core.runtime_manage import schedule_sleep_memory_maintenance_for_runtime

    orig_config = app_state.config
    maint_calls: list[str] = []

    def _spy_maint(**kwargs):
        maint_calls.append(str(kwargs.get("trigger", "")))
        return {"ok": True}

    monkeypatch.setattr(maint_wf, "run_memory_maintenance", _spy_maint)
    try:
        # Even if auto_archive & raw_turn_archive_enabled are True in config, candidate mode MUST disable them
        monkeypatch.setattr(
            app_state,
            "config",
            {
                "memory": {
                    "engine": "candidate",
                    "auto_archive": {"enabled": True, "raw_turn_archive_enabled": True},
                }
            },
        )
        assert extract_wf._auto_archive_enabled() is False
        assert extract_wf._raw_turn_archive_enabled() is False

        res = schedule_sleep_memory_maintenance_for_runtime("sleep")
        assert res is not None
        assert res["skipped"] is True
        assert res["reason"] == "candidate_memory_enabled"
        assert maint_calls == []

        # Switching back to legacy restores config semantics without touching extra flags
        monkeypatch.setattr(
            app_state,
            "config",
            {
                "memory": {
                    "engine": "legacy",
                    "auto_archive": {"enabled": True, "raw_turn_archive_enabled": False},
                }
            },
        )
        assert extract_wf._auto_archive_enabled() is True
        assert extract_wf._raw_turn_archive_enabled() is False
    finally:
        app_state.config = orig_config


def test_p5_candidate_hot_path_fault_isolation(tmp_path, monkeypatch):
    import app_state
    import database
    import memory as _legacy_memory
    from llm.prompt.user_prompt_builder import build_main_user_prompt_sections
    from llm.session import ConversationSession, sessions
    from memory.candidate_bridge import reset_candidate_memory_adapter
    from tools.core import recall_memory

    reset_candidate_memory_adapter()
    orig_db_path = database.DB_PATH
    orig_config = app_state.config
    orig_sessions = dict(sessions)
    orig_flow = app_state.consciousness_flow
    orig_ns_state = app_state.namespace_runtime_state

    aicq_db = tmp_path / "aicq_fault.db"
    monkeypatch.setattr(database, "DB_PATH", str(aicq_db))
    monkeypatch.setattr(app_state, "TIMEZONE", ZoneInfo("Asia/Shanghai"))
    monkeypatch.setattr(app_state, "consciousness_flow", None)
    monkeypatch.setattr(app_state, "namespace_runtime_state", None)
    monkeypatch.setattr(app_state, "GEN", None)
    monkeypatch.setattr(
        app_state,
        "config",
        {
            "memory": {
                "engine": "candidate",
                "events": {"recall_limit": 5, "world_query_chunks": 4, "cognition_query_chunks": 2},
                "candidate": {
                    "db_path": str(tmp_path / "cand_fault" / "candidate_memory.db"),
                    "blob_dir": str(tmp_path / "cand_fault" / "blobs"),
                    "trace_log_path": str(tmp_path / "logs" / "p5_fault.jsonl"),
                },
            }
        },
    )

    legacy_render_calls: list[bool] = []
    monkeypatch.setattr(
        _legacy_memory,
        "build_memory_xml",
        lambda *_a, **_kw: legacy_render_calls.append(True) or "<should_not_appear/>",
    )

    class _ExplodingAdapter:
        def ingest_chat_message(self, *_a, **_kw):
            raise RuntimeError("injected_bypass_a_fault")

        def ingest_bot_round(self, *_a, **_kw):
            raise RuntimeError("injected_bypass_b_fault")

        def recall_for_facets(self, *_a, **_kw):
            raise RuntimeError("injected_recall_fault")

        def recall_active_tool(self, *_a, **_kw):
            raise RuntimeError("injected_tool_fault")

        def close(self):
            pass

    monkeypatch.setattr("memory.candidate_bridge.get_candidate_memory_adapter", lambda: _ExplodingAdapter())

    try:
        asyncio.run(database.init_db())
        sessions.clear()
        sess = ConversationSession()
        sess._timezone = ZoneInfo("Asia/Shanghai")
        sess.set_conversation_meta("group", "9090", "故障隔离测试群", member_count=20)
        sess._candidate_memory_body = "stale body from earlier round"
        sessions[sess.key] = sess

        async def _fault_flow():
            # Bypass A failure must NOT crash save_chat_message
            await database.save_chat_message(
                sess.key,
                {
                    "role": "user",
                    "message_id": "m_f1",
                    "sender_id": "u_f",
                    "sender_name": "测试员",
                    "timestamp": "2026-11-24T02:00:00+08:00",
                    "content": "验证故障隔离消息",
                },
            )
            # Bypass B failure must NOT crash save_bot_turn
            await database.save_bot_turn(
                turn_id="turn_fault_1",
                conv_type="group",
                conv_id="9090",
                result={"cognition": "fault check"},
                tool_calls_log=[],
                world_xml="",
            )
            # prepare_memory_recall failure MUST clear stale body & never raise (both passive & normal)
            sess.add_to_context(
                {
                    "role": "user",
                    "message_id": "m_f1",
                    "sender_id": "u_f",
                    "sender_name": "测试员",
                    "timestamp": "2026-11-24T02:00:00+08:00",
                    "content": "验证故障隔离消息",
                }
            )
            dec = await sess.prepare_memory_recall(evaluate_activation=True)
            assert dec is None
            assert sess._candidate_memory_body == ""

            sess._candidate_memory_body = "stale body 2"
            dec2 = await sess.prepare_memory_recall(evaluate_activation=False)
            assert dec2 is None
            assert sess._candidate_memory_body == ""

            # Even without prior prepare_memory_recall (body=None), candidate mode must NEVER fall back to legacy build_memory_xml
            sess._candidate_memory_body = None
            sections = build_main_user_prompt_sections(sess)
            return sections

        sections = asyncio.run(_fault_flow())
        mem_root = ET.fromstring(sections.memory)
        assert mem_root.tag == "memory"
        assert "<should_not_appear" not in sections.memory
        assert legacy_render_calls == []

        # Verify AICQ.db still persisted the chat_message and bot_turn normally despite candidate faults
        with sqlite3.connect(aicq_db) as conn:
            msg_cnt = conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
            turn_cnt = conn.execute("SELECT COUNT(*) FROM bot_turns").fetchone()[0]
            assert msg_cnt == 1
            assert turn_cnt == 1

        # Active recall_memory tool failure returns clean error dict without throwing
        tool_handler = recall_memory.make_handler(sess)
        tool_err = tool_handler("测试故障")
        assert "error" in tool_err
        assert "injected_tool_fault" in tool_err["error"]
    finally:
        reset_candidate_memory_adapter()
        sessions.clear()
        sessions.update(orig_sessions)
        app_state.config = orig_config
        app_state.consciousness_flow = orig_flow
        app_state.namespace_runtime_state = orig_ns_state
        database.DB_PATH = orig_db_path


def test_p5_candidate_mode_guards_all_extraction_and_structuring_entrypoints(tmp_path, monkeypatch):
    import app_state
    import database
    from llm.session import ConversationSession
    from memory.event_extraction import workflow as extract_wf
    from memory.event_structuring import workflow as struct_wf

    orig_config = app_state.config
    orig_db_path = database.DB_PATH
    orig_archive_tasks = app_state.archive_tasks
    orig_extract_adapter = app_state.event_extraction_adapter
    orig_proc_adapter = getattr(app_state, "memory_processing_adapter", None)
    orig_proc_cfg = getattr(app_state, "memory_processing_cfg", None)

    aicq_db = tmp_path / "aicq_guard.db"
    monkeypatch.setattr(database, "DB_PATH", str(aicq_db))
    monkeypatch.setattr(app_state, "archive_tasks", set())

    llm_calls: list[str] = []
    db_writes: list[str] = []

    class _ForbiddenAdapter:
        def call_simple_text(self, *_a, **kwargs):
            llm_calls.append(str(kwargs))
            raise AssertionError("LLM must NOT be called in candidate mode")

    async def _forbidden_enqueue(*_a, **_kw):
        db_writes.append("enqueue_archive_job")
        raise AssertionError("enqueue_archive_job must NOT be called in candidate mode")

    async def _forbidden_delete(*_a, **_kw):
        db_writes.append("delete_archive_job")
        raise AssertionError("delete_archive_job must NOT be called in candidate mode")

    async def _forbidden_write_event(*_a, **_kw):
        db_writes.append("write_prompt_event")
        raise AssertionError("write_prompt_event must NOT be called in candidate mode")

    monkeypatch.setattr(app_state, "event_extraction_adapter", _ForbiddenAdapter())
    monkeypatch.setattr(app_state, "memory_processing_adapter", _ForbiddenAdapter())
    monkeypatch.setattr(
        app_state,
        "memory_processing_cfg",
        {"enabled": True, "event_structuring_enabled": True, "generation": {}},
    )
    monkeypatch.setattr(
        app_state,
        "config",
        {
            "memory": {
                "engine": "candidate",
                "auto_archive": {"enabled": True, "raw_turn_archive_enabled": True},
            }
        },
    )
    monkeypatch.setattr(database, "enqueue_archive_job", _forbidden_enqueue)
    monkeypatch.setattr(database, "delete_archive_job", _forbidden_delete)
    monkeypatch.setattr("memory.repo.events.write_prompt_event", _forbidden_write_event)
    monkeypatch.setattr(extract_wf, "_ensure_sig_loaded", lambda: asyncio.sleep(0))

    try:
        asyncio.run(database.init_db())

        sess = ConversationSession()
        sess._timezone = ZoneInfo("Asia/Shanghai")
        sess.set_conversation_meta("group", "8080", "守护测试群", member_count=10)
        sess.add_to_context(
            {
                "role": "user",
                "message_id": "m_guard_1",
                "sender_id": "u_g",
                "sender_name": "测试人",
                "timestamp": "2026-11-24T03:00:00+08:00",
                "content": "触发旧提取测试消息",
            }
        )

        # Create isolated legacy event rows BEFORE candidate structuring check so load_event_atoms has real rows
        from memory.repo import events as events_repo
        from memory.repo.events import ensure_schema, write_event

        monkeypatch.setattr(events_repo, "_SCHEMA_READY", False)

        async def _seed_and_run_guards():
            await ensure_schema()
            eid1 = await write_event(
                event_type="observation",
                summary="前置事件一",
                roles=[{"role": "agent", "entity": "self"}],
                conv_type="qq",
                conv_id="8080",
                occurred_at=100,
            )
            eid2 = await write_event(
                event_type="observation",
                summary="前置事件二",
                roles=[{"role": "agent", "entity": "self"}],
                conv_type="qq",
                conv_id="8080",
                occurred_at=101,
            )

            # 1. schedule_cognition_flow_range_extraction skips without scheduling task
            rounds = [([{"name": "runtime_manage", "args": {"action": "wait"}}], [{"response": {"ok": True}}], {"motive": "思考", "timestamp": 100.0})]
            sched_ret = extract_wf.schedule_cognition_flow_range_extraction(
                rounds,
                coverage_start_seq=1,
                coverage_end_seq=2,
            )
            assert sched_ret is None
            assert len(app_state.archive_tasks) == 0

            # 2. extract_cognition_flow_range skips cleanly
            await extract_wf.extract_cognition_flow_range(
                rounds,
                coverage_start_seq=1,
                coverage_end_seq=2,
            )

            # 3. extract_turn_memories skips cleanly
            await extract_wf.extract_turn_memories(sess, sender_id="u_g", tool_calls_log=[])

            # 4. _run_event_extraction_job skips cleanly without running LLM or deleting job
            await extract_wf._run_event_extraction_job(
                {
                    "job_id": 999,
                    "conv_type": "flow",
                    "conv_id": "cognition_flow_range:1-2",
                    "conv_name": "Cognition flow range 1-2",
                    "sender_id": "",
                    "dialogue": "<task><cognition id='1'>不应执行</cognition></task>",
                    "signature": "sig1",
                    "prev_signature": "",
                    "valid_candidate_ids": [],
                }
            )
            return eid1, eid2

        eid1, eid2 = asyncio.run(_seed_and_run_guards())

        # 5. _event_structuring_enabled & run_event_structuring skip in candidate mode
        assert struct_wf._event_structuring_enabled() is False
        stats = struct_wf.run_event_structuring(
            aicq_db,
            new_event_ids=[eid2],
            candidate_event_ids=[eid1],
            now_ms=200,
        )
        assert stats["structuring_mode"] == "disabled"
        assert stats["links_written"] == 0
        assert stats["candidate_storylines_staged"] == 0
        assert llm_calls == []
        assert db_writes == []

        with sqlite3.connect(aicq_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM MemoryEvents").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM MemoryRelations").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM MemoryCandidateStorylines").fetchone()[0] == 0

        # Switching back to legacy re-enables _event_structuring_enabled without touching memory_processing_cfg
        monkeypatch.setattr(
            app_state,
            "config",
            {"memory": {"engine": "legacy", "auto_archive": {"enabled": True}}},
        )
        assert struct_wf._event_structuring_enabled() is True
    finally:
        app_state.config = orig_config
        app_state.archive_tasks = orig_archive_tasks
        app_state.event_extraction_adapter = orig_extract_adapter
        app_state.memory_processing_adapter = orig_proc_adapter
        app_state.memory_processing_cfg = orig_proc_cfg
        database.DB_PATH = orig_db_path


def test_p5_bridge_resolve_media_meta_readonly_lru_and_failsafe(tmp_path, monkeypatch):
    import database
    from llm.media import image_store
    from memory import candidate_bridge

    orig_db_path = database.DB_PATH
    aicq_db = tmp_path / "aicq_media_meta.db"
    monkeypatch.setattr(database, "DB_PATH", str(aicq_db))
    candidate_bridge._clear_media_meta_cache()

    sha_ok_1 = "1" * 64
    sha_ok_2 = "2" * 64
    sha_ok_3 = "3" * 64
    sha_later = "4" * 64

    try:
        with sqlite3.connect(aicq_db) as conn:
            conn.executescript(image_store.SCHEMA)
            conn.execute(
                """INSERT INTO media_images
                   (image_ref, sha256, locator, mime, width, height, frame_count, source_type, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("261201_c1", sha_ok_1, "/media/c1.jpg", "image/jpeg", 800, 600, 1, "chat", 1700000000000),
            )
            conn.execute(
                """INSERT INTO media_images
                   (image_ref, sha256, locator, mime, width, height, frame_count, source_type, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("261201_c2", sha_ok_2, "/media/c2.gif", "image/gif", 240, 240, 12, "chat", 1700000001000),
            )
            conn.execute(
                """INSERT INTO media_images
                   (image_ref, sha256, locator, mime, width, height, frame_count, source_type, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("261201_c3", sha_ok_3, "/media/c3.png", "image/png", 1280, 720, 1, "browser", 1700000002000),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_c1", sha_ok_1, "261201_c1", "ok"),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_alias1", sha_ok_1, "261201_c1", "pending"),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_c2", sha_ok_2, "261201_c2", "ok"),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_c3", sha_ok_3, "261201_c3", "ok"),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_failed", None, None, "failed"),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_pending", None, None, "pending"),
            )
            conn.commit()

        connect_calls: list[tuple[str, bool]] = []
        real_connect = sqlite3.connect

        def _spy_connect(target, *args, **kwargs):
            connect_calls.append((str(target), bool(kwargs.get("uri", False))))
            return real_connect(target, *args, **kwargs)

        monkeypatch.setattr(candidate_bridge.sqlite3, "connect", _spy_connect)

        # 1. Read-only lookup via media_refs LEFT JOIN media_images (including alias ref)
        meta1 = candidate_bridge._resolve_media_meta("261201_alias1")
        assert meta1 == {
            "sha256": sha_ok_1,
            "mime": "image/jpeg",
            "width": 800,
            "height": 600,
            "frame_count": 1,
            "source_type": "chat",
            "status": "ok",
        }
        assert len(connect_calls) == 1
        assert connect_calls[0][1] is True
        assert "?mode=ro" in connect_calls[0][0]

        # 2. Second lookup hits LRU cache (zero extra SQLite opens) & returns defensive copy
        meta1["sha256"] = "mutated"
        meta1_cached = candidate_bridge._resolve_media_meta("261201_alias1")
        assert meta1_cached is not None and meta1_cached["sha256"] == sha_ok_1
        assert len(connect_calls) == 1

        # 3. Missing & failed & pending refs degrade cleanly and are NOT poison-cached
        assert candidate_bridge._resolve_media_meta("261201_missing") is None
        failed_meta = candidate_bridge._resolve_media_meta("261201_failed")
        assert failed_meta is not None and failed_meta["sha256"] is None and failed_meta["status"] == "failed"

        pending_meta = candidate_bridge._resolve_media_meta("261201_pending")
        assert pending_meta is not None and pending_meta["sha256"] is None and pending_meta["status"] == "pending"
        # Simulate async download finishing for 261201_pending
        with real_connect(aicq_db) as conn:
            conn.execute(
                """INSERT INTO media_images
                   (image_ref, sha256, locator, mime, width, height, frame_count, source_type, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("261201_pending", sha_later, "/media/later.png", "image/png", 320, 240, 1, "chat", 1700000003000),
            )
            conn.execute(
                "UPDATE media_refs SET sha256=?, canonical_ref=?, status='ok' WHERE ref=?",
                (sha_later, "261201_pending", "261201_pending"),
            )
            conn.commit()
        resolved_later = candidate_bridge._resolve_media_meta("261201_pending")
        assert resolved_later is not None and resolved_later["sha256"] == sha_later and resolved_later["status"] == "ok"

        # 4. Bounded LRU cache eviction
        candidate_bridge._clear_media_meta_cache()
        monkeypatch.setattr(candidate_bridge, "_MEDIA_META_CACHE_MAX_SIZE", 2)
        assert candidate_bridge._resolve_media_meta("261201_c1")["sha256"] == sha_ok_1
        assert candidate_bridge._resolve_media_meta("261201_c2")["sha256"] == sha_ok_2
        assert candidate_bridge._resolve_media_meta("261201_c3")["sha256"] == sha_ok_3
        assert len(candidate_bridge._MEDIA_META_CACHE) == 2
        assert (str(aicq_db), "261201_c1") not in candidate_bridge._MEDIA_META_CACHE
        assert (str(aicq_db), "261201_c2") in candidate_bridge._MEDIA_META_CACHE
        assert (str(aicq_db), "261201_c3") in candidate_bridge._MEDIA_META_CACHE

        # 5. DB error fail-safe returns None without raising
        candidate_bridge._clear_media_meta_cache()

        def _broken_connect(*_a, **_kw):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(candidate_bridge.sqlite3, "connect", _broken_connect)
        assert candidate_bridge._resolve_media_meta("261201_c1") is None

        monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "does_not_exist.db"))
        assert candidate_bridge._resolve_media_meta("261201_c1") is None
    finally:
        candidate_bridge._clear_media_meta_cache()
        database.DB_PATH = orig_db_path


def test_p5_bridge_media_coordinates_end_to_end_and_legacy_unaffected(tmp_path, monkeypatch):
    import app_state
    import database
    from llm.media import image_store
    from llm.session import ConversationSession, sessions
    from memory import candidate_bridge

    candidate_bridge.reset_candidate_memory_adapter()
    orig_db_path = database.DB_PATH
    orig_config = app_state.config
    orig_sessions = dict(sessions)

    aicq_db = tmp_path / "aicq_media_e2e.db"
    cand_db = tmp_path / "p5_media_cand" / "candidate_memory.db"
    cand_blobs = tmp_path / "p5_media_cand" / "blobs"
    cand_trace = tmp_path / "logs" / "p5_media_trace.jsonl"

    sha_chat = "a1" * 32
    sha_browser = "b2" * 32

    monkeypatch.setattr(database, "DB_PATH", str(aicq_db))
    monkeypatch.setattr(app_state, "SELF_NAME", "测试Bot")
    monkeypatch.setattr(app_state, "TIMEZONE", ZoneInfo("Asia/Shanghai"))
    monkeypatch.setattr(
        app_state,
        "config",
        {
            "memory": {
                "engine": "candidate",
                "candidate": {
                    "db_path": str(cand_db),
                    "blob_dir": str(cand_blobs),
                    "trace_log_path": str(cand_trace),
                    "store_media_coordinates": True,
                },
            }
        },
    )

    try:
        asyncio.run(database.init_db())
        with sqlite3.connect(aicq_db) as conn:
            conn.executescript(image_store.SCHEMA)
            conn.execute(
                """INSERT INTO media_images
                   (image_ref, sha256, locator, mime, width, height, frame_count, source_type, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("261201_chat1", sha_chat, "/media/chat1.jpg", "image/jpeg", 1080, 1440, 1, "chat", 1700000000000),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_chat1", sha_chat, "261201_chat1", "ok"),
            )
            conn.execute(
                """INSERT INTO media_images
                   (image_ref, sha256, locator, mime, width, height, frame_count, source_type, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("261201_web1", sha_browser, "/media/web1.png", "image/png", 1280, 720, 1, "browser", 1700000001000),
            )
            conn.execute(
                "INSERT INTO media_refs(ref, sha256, canonical_ref, status) VALUES (?,?,?,?)",
                ("261201_web1", sha_browser, "261201_web1", "ok"),
            )
            conn.commit()

        sessions.clear()
        sess = ConversationSession()
        sess._timezone = ZoneInfo("Asia/Shanghai")
        sess.set_conversation_meta("group", "70007", "媒体坐标测试群", member_count=15)
        sessions[sess.key] = sess

        async def _run_candidate_flow():
            await database.save_chat_message(
                sess.key,
                {
                    "role": "user",
                    "message_id": "m_media_1",
                    "sender_id": "u_m1",
                    "sender_card": "发图友",
                    "timestamp": "2026-12-01T10:00:00+08:00",
                    "content": "看这张云雾照片 \x00261201_chat1:图片\x00",
                    "content_type": "text",
                    "content_segments": [
                        {"type": "text", "text": "看这张云雾照片 "},
                        {"type": "image", "image_ref": "261201_chat1"},
                    ],
                    "images": {
                        "261201_chat1": {"image_ref": "261201_chat1", "mime": "image/jpeg", "label": "图片"}
                    },
                },
            )
            await database.save_chat_message(
                sess.key,
                {
                    "role": "user",
                    "message_id": "m_video_1",
                    "sender_id": "u_m2",
                    "sender_card": "视频友",
                    "timestamp": "2026-12-01T10:02:00+08:00",
                    "content": "[视频] [语音]",
                    "content_type": "video",
                    "content_segments": [
                        {"type": "video", "label": "视频", "duration": 9.5},
                        {"type": "voice", "label": "语音", "duration": 2.0},
                    ],
                },
            )
            await database.save_bot_turn(
                turn_id="turn_media_bridge_1",
                conv_type="group",
                conv_id="70007",
                result={"cognition": "查看了群友云雾照片并打开了网页截图"},
                tool_calls_log=[
                    {
                        "namespace": "core",
                        "function": "view_image",
                        "call_id": "cm1",
                        "arguments": {"image_ref": "261201_chat1"},
                        "result": {"ok": True, "image_ref": "261201_chat1", "mime_type": "image/jpeg"},
                    },
                    {
                        "namespace": "browser_use",
                        "function": "browser_control",
                        "call_id": "cm2",
                        "arguments": {"action": "open", "url": "https://example.org/cloud"},
                        "result": {"ok": True, "url": "https://example.org/cloud", "screenshot_ref": "261201_web1"},
                    },
                ],
                world_xml='<world><message id="m_media_1"><content>ok</content></message></world>',
            )

        asyncio.run(_run_candidate_flow())

        adapter = candidate_bridge.get_candidate_memory_adapter()
        assert adapter.config.store_media_coordinates is True

        rec_chat = adapter.engine.get_record(f"chat:{sess.key}:m_media_1")
        assert rec_chat is not None
        assert rec_chat.raw_ref_or_text == "看这张云雾照片 [图:图片]"
        assert "[img:" not in rec_chat.index_text
        assert rec_chat.metadata["media_sha256s"] == [sha_chat]
        assert rec_chat.metadata["media_attachments"][0]["width"] == 1080
        assert rec_chat.metadata["media_attachments"][0]["height"] == 1440
        assert rec_chat.metadata["media_attachments"][0]["status"] == "ok"
        assert any(ev.ref_type == "media" and ev.ref_uri == f"media://sha256:{sha_chat}" for ev in rec_chat.evidence_refs)

        rec_vid = adapter.engine.get_record(f"chat:{sess.key}:m_video_1")
        assert rec_vid is not None
        assert [a["media_type"] for a in rec_vid.metadata["media_attachments"]] == ["video", "voice"]
        assert rec_vid.metadata["media_sha256s"] == []

        rec_view = adapter.engine.get_record("tool:turn_media_bridge_1:0")
        rec_web = adapter.engine.get_record("tool:turn_media_bridge_1:1")
        assert rec_view is not None and rec_view.metadata["media_sha256s"] == [sha_chat]
        assert rec_web is not None and rec_web.metadata["media_sha256s"] == [sha_browser]
        assert adapter.engine.ledger.verify_integrity() is True

        # Legacy mode remains 100% unaffected: zero candidate writes & zero resolver calls
        before_count = adapter.engine.ledger.count()
        resolver_called: list[str] = []
        monkeypatch.setattr(
            candidate_bridge,
            "_resolve_media_meta",
            lambda ref: resolver_called.append(ref) or None,
        )
        monkeypatch.setattr(app_state, "config", {"memory": {"engine": "legacy"}})

        async def _run_legacy_flow():
            await database.save_chat_message(
                sess.key,
                {
                    "role": "user",
                    "message_id": "m_legacy_img",
                    "sender_id": "u_leg",
                    "sender_name": "旧模式友",
                    "timestamp": "2026-12-01T10:10:00+08:00",
                    "content": "旧模式图片 \x00261201_chat1:图片\x00",
                    "images": {"261201_chat1": {"image_ref": "261201_chat1", "mime": "image/jpeg", "label": "图片"}},
                },
            )

        asyncio.run(_run_legacy_flow())
        assert resolver_called == []
        assert adapter.engine.ledger.count() == before_count
    finally:
        candidate_bridge.reset_candidate_memory_adapter()
        sessions.clear()
        sessions.update(orig_sessions)
        app_state.config = orig_config
        database.DB_PATH = orig_db_path
