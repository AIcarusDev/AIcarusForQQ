"""Lazy fail-safe bridge connecting AIcarusForQQ to P5 CandidateMemoryAdapter.

Strictly preserves legacy behavior whenever memory.engine != "candidate".
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import app_state

logger = logging.getLogger("AICQ.memory.candidate_bridge")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BRIDGE_LOCK = threading.RLock()
_MEDIA_META_CACHE_MAX_SIZE = 4096
_MEDIA_META_CACHE_LOCK = threading.RLock()
_MEDIA_META_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()


def _resolve_root_path(raw: str | Path, default_rel: str) -> Path:
    val = str(raw or "").strip() or default_rel
    p = Path(val)
    return p if p.is_absolute() else (_PROJECT_ROOT / p)


def is_candidate_memory_enabled(config: Mapping[str, Any] | None = None) -> bool:
    """Return True only when config['memory']['engine'] is explicitly set to 'candidate'."""
    cfg = config if config is not None else getattr(app_state, "config", None)
    if not isinstance(cfg, Mapping):
        return False
    mem = cfg.get("memory")
    if not isinstance(mem, Mapping):
        return False
    return str(mem.get("engine") or "").strip().lower() == "candidate"


def _build_adapter_from_config(config: Mapping[str, Any] | None = None):
    from social_memory_engine.candidate import CandidateAdapterConfig, CandidateMemoryAdapter

    cfg = config if config is not None else (getattr(app_state, "config", None) or {})
    mem = cfg.get("memory") if isinstance(cfg, Mapping) else {}
    mem_map = mem if isinstance(mem, Mapping) else {}
    cand = mem_map.get("candidate") if isinstance(mem_map.get("candidate"), Mapping) else {}

    db_path = _resolve_root_path(cand.get("db_path", ""), "data/p5_candidate_memory/candidate_memory.db")
    blob_dir = _resolve_root_path(cand.get("blob_dir", ""), "data/p5_candidate_memory/blobs")
    trace_path = _resolve_root_path(cand.get("trace_log_path", ""), "logs/p5_memory_trace.jsonl")

    bot_label = str(cand.get("bot_label") or getattr(app_state, "SELF_NAME", "") or "bot").strip() or "bot"
    adapter_cfg = CandidateAdapterConfig(
        db_path=db_path,
        blob_dir=blob_dir,
        trace_log_path=trace_path,
        max_bytes=int(cand.get("max_bytes", 1024)),
        top_k=int(cand.get("top_k", 5)),
        presence_render_enabled=bool(cand.get("presence_render_enabled", True)),
        presence_max_extra_bytes=int(cand.get("presence_max_extra_bytes", 128)),
        chat_min_quota_ratio=float(cand.get("chat_min_quota_ratio", 0.5)),
        active_window_sec=float(cand.get("active_window_sec", 600.0)),
        max_inline_blob_bytes=int(cand.get("max_inline_blob_bytes", 256 * 1024)),
        bot_label=bot_label,
        store_media_coordinates=bool(cand.get("store_media_coordinates", True)),
    )
    return CandidateMemoryAdapter(adapter_cfg)


def get_candidate_memory_adapter():
    """Return process-wide CandidateMemoryAdapter singleton (lazily initialized)."""
    with _BRIDGE_LOCK:
        existing = getattr(app_state, "candidate_memory_adapter", None)
        if existing is not None:
            return existing
        adapter = _build_adapter_from_config()
        app_state.candidate_memory_adapter = adapter
        return adapter


def _clear_media_meta_cache() -> None:
    """Clear the bounded read-only media metadata LRU cache."""
    with _MEDIA_META_CACHE_LOCK:
        _MEDIA_META_CACHE.clear()


def _resolve_media_meta(image_ref: str) -> dict[str, Any] | None:
    """Read-only lookup of media_refs LEFT JOIN media_images in AICQ.db with bounded 4,096-entry LRU cache.

    Strictly read-only (`?mode=ro`), fail-safe on all errors (returns None without blocking ingestion).
    Only caches resolved `status == "ok"` entries keyed by `(db_path, image_ref)`.
    """
    ref = str(image_ref or "").strip()
    if not ref:
        return None
    try:
        import database

        db_path = str(getattr(database, "DB_PATH", "") or "").strip()
        if not db_path or not os.path.exists(db_path):
            return None

        cache_key = (db_path, ref)
        with _MEDIA_META_CACHE_LOCK:
            cached = _MEDIA_META_CACHE.get(cache_key)
            if cached is not None:
                _MEDIA_META_CACHE.move_to_end(cache_key)
                return dict(cached)

        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as conn:
            row = conn.execute(
                """
                SELECT r.sha256,
                       r.canonical_ref,
                       r.status,
                       i.sha256,
                       i.mime,
                       i.width,
                       i.height,
                       i.frame_count,
                       i.source_type
                FROM media_refs r
                LEFT JOIN media_images i
                  ON i.image_ref = COALESCE(r.canonical_ref, r.ref)
                WHERE r.ref = ?
                """,
                (ref,),
            ).fetchone()

        if row is None:
            return None

        ref_sha = str(row[0] or "").strip().lower() or None
        raw_status = str(row[2] or "pending").strip().lower()
        img_sha = str(row[3] or "").strip().lower() or None

        if img_sha:
            resolved = {
                "sha256": img_sha,
                "mime": row[4],
                "width": row[5],
                "height": row[6],
                "frame_count": row[7],
                "source_type": row[8],
                "status": "ok",
            }
            with _MEDIA_META_CACHE_LOCK:
                _MEDIA_META_CACHE[cache_key] = dict(resolved)
                _MEDIA_META_CACHE.move_to_end(cache_key)
                while len(_MEDIA_META_CACHE) > _MEDIA_META_CACHE_MAX_SIZE:
                    _MEDIA_META_CACHE.popitem(last=False)
            return resolved

        eff_status = "unavailable" if (raw_status == "pending" and ref_sha) else (raw_status or "pending")
        return {
            "sha256": None,
            "mime": None,
            "width": None,
            "height": None,
            "frame_count": None,
            "source_type": None,
            "status": eff_status,
        }
    except Exception:
        return None


def close_candidate_memory_adapter() -> None:
    """Close and clear the singleton CandidateMemoryAdapter cleanly."""
    with _BRIDGE_LOCK:
        adapter = getattr(app_state, "candidate_memory_adapter", None)
        app_state.candidate_memory_adapter = None
        _clear_media_meta_cache()
        if adapter is not None:
            try:
                adapter.close()
            except Exception:
                logger.warning("[candidate_bridge] 关闭适配器失败", exc_info=True)


def reset_candidate_memory_adapter() -> None:
    """Alias for tests to tear down and reset singleton adapter."""
    close_candidate_memory_adapter()


def _lookup_session_meta(session_key: str) -> tuple[int, str]:
    member_count = 0
    peer_name = ""
    try:
        from llm.session import sessions

        sess = sessions.get(session_key)
        if sess is not None:
            member_count = int(getattr(sess, "conv_member_count", 0) or 0)
            peer_name = str(getattr(sess, "conv_name", "") or "").strip()
    except Exception:
        pass

    if member_count <= 0 and ":group:" in session_key:
        parts = session_key.split(":", 2)
        if len(parts) == 3 and parts[1] == "group" and parts[2]:
            try:
                import database

                db_path = getattr(database, "DB_PATH", "")
                if db_path and os.path.exists(db_path):
                    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
                    with sqlite3.connect(uri, uri=True, timeout=1.0) as conn:
                        row = conn.execute(
                            "SELECT member_count FROM groups WHERE platform=? AND group_id=?",
                            (parts[0], parts[2]),
                        ).fetchone()
                        if row and row[0]:
                            member_count = int(row[0] or 0)
            except Exception:
                pass
    return member_count, peer_name


def ingest_chat_message_if_enabled(
    session_key: str,
    entry: Mapping[str, Any],
    *,
    member_count: int = 0,
    peer_name: str = "",
) -> str | None:
    """Bypass A fail-safe hook called from save_chat_message()."""
    if not is_candidate_memory_enabled():
        return None
    try:
        mc = int(member_count or 0)
        pn = str(peer_name or "").strip()
        if mc <= 0 or not pn:
            looked_mc, looked_pn = _lookup_session_meta(session_key)
            if mc <= 0:
                mc = looked_mc
            if not pn:
                pn = looked_pn
        adapter = get_candidate_memory_adapter()
        return adapter.ingest_chat_message(
            session_key,
            entry,
            member_count=mc,
            peer_name=pn,
            media_resolver=_resolve_media_meta,
        )
    except Exception:
        logger.warning("[candidate_bridge] 旁路 A 写入失败 conv=%s", session_key, exc_info=True)
        return None


def ingest_bot_round_if_enabled(
    *,
    turn_id: str,
    conv_key: str,
    conv_type: str,
    conv_id: str,
    result: Mapping[str, Any] | None,
    tool_calls_log: Iterable[Mapping[str, Any]],
    world_xml: str = "",
) -> dict[str, Any] | None:
    """Bypass B fail-safe hook called from save_bot_turn()."""
    if not is_candidate_memory_enabled():
        return None
    try:
        mc, pn = _lookup_session_meta(conv_key) if conv_key else (0, "")
        adapter = get_candidate_memory_adapter()
        return adapter.ingest_bot_round(
            turn_id=turn_id,
            conv_key=conv_key,
            conv_type=conv_type,
            conv_id=conv_id,
            result_summary=result,
            tool_calls_log=tool_calls_log,
            world_xml=world_xml,
            member_count=mc,
            peer_name=pn,
            media_resolver=_resolve_media_meta,
        )
    except Exception:
        logger.warning("[candidate_bridge] 旁路 B 写入失败 turn=%s", turn_id, exc_info=True)
        return None


def prepare_candidate_recall(
    session: Any,
    facets: Iterable[Any],
    *,
    evaluate_activation: bool = False,
    fallback_query: str = "",
):
    """Execute P5 candidate recall & Option A shadow activation decision (never wakes group passively)."""
    from memory.recall.activation import RecallActivationDecision

    conv_type = str(getattr(session, "conv_type", "") or "").strip().lower()
    if evaluate_activation:
        trigger_mode = "activation"
    elif conv_type in {"private", "temp"}:
        trigger_mode = "private"
    else:
        trigger_mode = "mention"

    conv_key = str(getattr(session, "key", "") or "")
    if not conv_key and conv_type:
        conv_key = f"qq:{conv_type}:{getattr(session, 'conv_id', '') or 'unknown'}"

    adapter = get_candidate_memory_adapter()
    res = adapter.recall_for_facets(
        conv_key=conv_key,
        facets=facets,
        trigger_mode=trigger_mode,
        fallback_query=fallback_query,
    )
    session._candidate_memory_body = res.memory_body
    session._candidate_recall_result = res

    if evaluate_activation:
        # Contract §3.1 Option A: shadow log only, never trigger uncalibrated BM25 wakeups
        return RecallActivationDecision(
            strength=res.shadow_activation_strength,
            threshold=None,
            activated=False,
            reason="p5_option_a_shadow_only",
            sample_count=0,
        )
    return None


def recall_for_tool(query: str, session: Any, *, limit: int = 5) -> dict[str, Any]:
    """Execute active recall_memory tool against P5 CandidateMemoryAdapter."""
    try:
        conv_key = str(getattr(session, "key", "") or "")
        if not conv_key:
            conv_type = str(getattr(session, "conv_type", "") or "group")
            conv_id = str(getattr(session, "conv_id", "") or "unknown")
            conv_key = f"qq:{conv_type}:{conv_id}"
        adapter = get_candidate_memory_adapter()
        return adapter.recall_active_tool(conv_key=conv_key, query=query, top_k=limit)
    except Exception as exc:
        logger.warning("[candidate_bridge] recall_for_tool 失败 query=%s", query, exc_info=True)
        return {"error": f"候选记忆召回失败: {exc}"}
