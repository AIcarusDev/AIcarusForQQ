"""Read-only, prospective shadow recorder for memory research.

The collector never imports the bot or writes to its database. Its own SQLite
file holds immutable observations and predictions plus separately stored labels.
"""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DEFAULT = ROOT / "data" / "AICQ.db"
STUDY_DEFAULT = ROOT / "data" / "prospective_research.sqlite3"
SCHEMA_VERSION = "prospective-memory-v1"
EVIDENCE_SCHEMA_VERSION = "multimodal-evidence-v1"
CHECKPOINT_GAP_MS = 5 * 60_000
MIN_CANDIDATE_AGE_MS = 30 * 60_000
HORIZON_MS = 24 * 60 * 60_000
FUTURE_USER_LIMIT = 20
BATCH_SIZE = 500
CANDIDATES_PER_BAND = 32
MEDIA_REF_RE = re.compile(r"^\d{6}_[a-zA-Z0-9]{4,12}$")
WORLD_MEDIA_REF_RE = re.compile(r'(?P<role>viewport_ref|image_ref)="(?P<ref>[^"]+)"')


def clock_ms() -> int:
    return time.time_ns() // 1_000_000


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def occurred_at_ms(timestamp: str) -> int:
    try:
        moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        return int(moment.timestamp() * 1000) if moment.tzinfo is not None else 0
    except (ValueError, OverflowError):
        return 0


def open_source(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def open_study(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        return db
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=5000")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS messages (
            source_id INTEGER PRIMARY KEY,
            first_seen_at_ms INTEGER NOT NULL,
            persisted_at_ms INTEGER NOT NULL,
            occurred_at_ms INTEGER NOT NULL,
            session_key TEXT NOT NULL,
            role TEXT NOT NULL,
            message_id TEXT NOT NULL,
            sender_id TEXT NOT NULL,
            content TEXT NOT NULL,
            content_type TEXT NOT NULL,
            content_segments_json TEXT NOT NULL,
            reply_to TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_study_messages_session_time
            ON messages(session_key, persisted_at_ms DESC, source_id DESC);
        CREATE TABLE IF NOT EXISTS turns (
            source_rowid INTEGER PRIMARY KEY,
            first_seen_at_ms INTEGER NOT NULL,
            persisted_at_ms INTEGER NOT NULL,
            turn_id TEXT NOT NULL,
            session_key TEXT NOT NULL,
            prompt_snapshot_id TEXT NOT NULL,
            request_started_at TEXT NOT NULL,
            action_finished_at TEXT NOT NULL,
            tool_names_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS turn_evidence (
            source_rowid INTEGER PRIMARY KEY REFERENCES turns(source_rowid),
            captured_at_ms INTEGER NOT NULL,
            capture_kind TEXT NOT NULL,
            result_json TEXT NOT NULL,
            tool_calls_json TEXT NOT NULL,
            world_xml TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS media_links (
            source_kind TEXT NOT NULL,
            source_id INTEGER NOT NULL,
            asset_ref TEXT NOT NULL,
            role TEXT NOT NULL,
            captured_at_ms INTEGER NOT NULL,
            capture_kind TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            mime TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            archive_path TEXT NOT NULL,
            status TEXT NOT NULL,
            PRIMARY KEY(source_kind, source_id, asset_ref, role)
        );
        CREATE TABLE IF NOT EXISTS checkpoints (
            id INTEGER PRIMARY KEY,
            created_at_ms INTEGER NOT NULL,
            session_key TEXT NOT NULL,
            message_cursor INTEGER NOT NULL,
            turn_cursor INTEGER NOT NULL,
            query_source_ids_json TEXT NOT NULL,
            candidate_source_ids_json TEXT NOT NULL,
            recency_ranking_json TEXT NOT NULL,
            lexical_ranking_json TEXT NOT NULL,
            speaker_predictions_json TEXT NOT NULL,
            protocol_version TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_study_checkpoints_session_time
            ON checkpoints(session_key, created_at_ms DESC);
        CREATE TABLE IF NOT EXISTS outcomes (
            checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id),
            task TEXT NOT NULL,
            resolved_at_ms INTEGER NOT NULL,
            label_json TEXT NOT NULL,
            evidence_source_id INTEGER,
            PRIMARY KEY (checkpoint_id, task)
        );
        """
    )
    return db


def metadata(db: sqlite3.Connection, key: str) -> str:
    row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    if row is None:
        raise RuntimeError(f"Missing study metadata: {key}")
    return str(row[0])


def set_metadata(db: sqlite3.Connection, key: str, value: object) -> None:
    db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, str(value)))


def _json_or_empty(raw: str) -> object:
    try:
        return json.loads(raw or "null")
    except (TypeError, ValueError):
        return None


def _message_media_refs(segments_json: str, images_json: str) -> set[tuple[str, str]]:
    refs: set[tuple[str, str]] = set()

    def visit(value: object) -> None:
        if isinstance(value, dict):
            ref = str(value.get("image_ref") or "")
            if MEDIA_REF_RE.fullmatch(ref):
                refs.add((ref, "message_image"))
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(_json_or_empty(segments_json))
    images = _json_or_empty(images_json)
    if isinstance(images, dict):
        for ref in images:
            if MEDIA_REF_RE.fullmatch(str(ref)):
                refs.add((str(ref), "message_image"))
    elif isinstance(images, list):
        for image in images:
            if isinstance(image, dict) and MEDIA_REF_RE.fullmatch(str(image.get("ref") or "")):
                refs.add((str(image["ref"]), "message_image"))
    visit(images)
    return refs


def _turn_media_refs(world_xml: str, tool_calls_json: str) -> set[tuple[str, str]]:
    refs = {
        (match.group("ref"), "browser_viewport" if match.group("role") == "viewport_ref" else "world_image")
        for match in WORLD_MEDIA_REF_RE.finditer(world_xml)
        if MEDIA_REF_RE.fullmatch(match.group("ref"))
    }

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"image_ref", "viewport_ref", "viewport_image_ref"}:
                    ref = str(item or "")
                    if MEDIA_REF_RE.fullmatch(ref):
                        refs.add((ref, "tool_image"))
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(_json_or_empty(tool_calls_json))
    return refs


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_media_ref(
    source: sqlite3.Connection, study: sqlite3.Connection, ref: str
) -> tuple[str, str, str, int, str]:
    """Pin exact original bytes without writing to the bot's media store."""
    try:
        row = source.execute(
            """SELECT COALESCE(NULLIF(i.sha256,''),r.sha256), i.mime, i.locator
               FROM media_refs AS r LEFT JOIN media_images AS i
                 ON i.image_ref=r.canonical_ref WHERE r.ref=?""",
            (ref,),
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    if row is None:
        return "unregistered", "", "", 0, ""
    sha = str(row[0] or "").lower()
    mime = str(row[1] or "")
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or not row[2]:
        return "unavailable", sha, mime, 0, ""

    source_root = (Path(metadata(study, "source_path")).parent / "media").resolve()
    original = Path(row[2]).resolve()
    if not original.is_relative_to(source_root):
        return "outside_media_root", sha, mime, 0, ""
    try:
        size = original.stat().st_size
        if _file_sha256(original) != sha:
            return "hash_mismatch", sha, mime, size, ""
    except OSError:
        return "missing", sha, mime, 0, ""

    study_path = Path(study.execute("PRAGMA database_list").fetchone()[2])
    archive = study_path.parent / "prospective_media" / sha[:2] / sha
    try:
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            try:
                os.link(original, archive)
            except OSError:
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as stream:
                        temporary = Path(stream.name)
                        with original.open("rb") as input_stream:
                            shutil.copyfileobj(input_stream, stream)
                    if _file_sha256(temporary) != sha:
                        return "hash_mismatch", sha, mime, size, ""
                    os.replace(temporary, archive)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        if _file_sha256(archive) != sha:
            return "hash_mismatch", sha, mime, size, ""
    except OSError:
        return "archive_failed", sha, mime, size, ""
    return "archived", sha, mime, size, str(archive.relative_to(study_path.parent))


def _capture_media_links(
    source: sqlite3.Connection,
    study: sqlite3.Connection,
    source_kind: str,
    source_id: int,
    refs: set[tuple[str, str]],
    captured_at_ms: int,
    capture_kind: str,
) -> None:
    details: dict[str, tuple[str, str, str, int, str]] = {}
    for ref, role in sorted(refs):
        if ref not in details:
            details[ref] = _archive_media_ref(source, study, ref)
        status, sha, mime, size, path = details[ref]
        study.execute(
            """INSERT OR IGNORE INTO media_links VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (source_kind, source_id, ref, role, captured_at_ms, capture_kind,
             sha, mime, size, path, status),
        )


def _capture_turn_evidence(
    source: sqlite3.Connection,
    study: sqlite3.Connection,
    row: sqlite3.Row,
    captured_at_ms: int,
    capture_kind: str,
) -> None:
    world_xml = str(row["world_xml"] or "")
    tool_calls_json = str(row["tool_calls"] or "[]")
    study.execute(
        """INSERT OR IGNORE INTO turn_evidence VALUES (?,?,?,?,?,?)""",
        (row["rowid"], captured_at_ms, capture_kind,
         str(row["result_json"] or "{}"), tool_calls_json, world_xml),
    )
    _capture_media_links(
        source, study, "turn", int(row["rowid"]),
        _turn_media_refs(world_xml, tool_calls_json), captured_at_ms, capture_kind,
    )


def _backfill_evidence_after_upgrade(source: sqlite3.Connection, study: sqlite3.Connection) -> None:
    version = study.execute(
        "SELECT value FROM metadata WHERE key='evidence_schema_version'"
    ).fetchone()
    if version is not None:
        if version[0] != EVIDENCE_SCHEMA_VERSION:
            raise RuntimeError(f"Evidence schema mismatch: {version[0]}")
        return

    captured_at = clock_ms()
    turn_cursor = int(metadata(study, "initial_turn_cursor"))
    turn_end = int(metadata(study, "turn_cursor"))
    message_cursor = int(metadata(study, "initial_message_cursor"))
    message_end = int(metadata(study, "message_cursor"))
    source.execute("BEGIN")
    try:
        while turn_cursor < turn_end:
            rows = source.execute(
                """SELECT rowid,result_json,tool_calls,world_xml FROM bot_turns
                   WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT ?""",
                (turn_cursor, turn_end, BATCH_SIZE),
            ).fetchall()
            if not rows:
                break
            with study:
                for row in rows:
                    _capture_turn_evidence(
                        source, study, row, captured_at, "recovered_after_upgrade"
                    )
            turn_cursor = int(rows[-1]["rowid"])

        while message_cursor < message_end:
            rows = source.execute(
                """SELECT id,images,content_segments FROM chat_messages
                   WHERE id>? AND id<=? ORDER BY id LIMIT ?""",
                (message_cursor, message_end, BATCH_SIZE),
            ).fetchall()
            if not rows:
                break
            with study:
                for row in rows:
                    frozen = study.execute(
                        "SELECT content_segments_json FROM messages WHERE source_id=?",
                        (row["id"],),
                    ).fetchone()
                    if frozen is None:
                        continue
                    refs = _message_media_refs(frozen[0], str(row["images"] or "[]"))
                    _capture_media_links(
                        source, study, "message", int(row["id"]), refs,
                        captured_at, "recovered_after_upgrade",
                    )
            message_cursor = int(rows[-1]["id"])
    finally:
        source.rollback()
    with study:
        set_metadata(study, "evidence_schema_version", EVIDENCE_SCHEMA_VERSION)
        set_metadata(study, "evidence_backfill_at_ms", captured_at)


def initialize(source: sqlite3.Connection, study: sqlite3.Connection, source_path: Path) -> None:
    existing = study.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
    if existing is not None:
        if existing[0] != SCHEMA_VERSION:
            raise RuntimeError(f"Study schema mismatch: {existing[0]}")
        if metadata(study, "source_path") != str(source_path.resolve()):
            raise RuntimeError("Study database is bound to another source database")
        _backfill_evidence_after_upgrade(source, study)
        return

    # The initial cursors are a strict boundary: earlier rows are never replayed
    # as prospective observations, even when a collector is started much later.
    source.execute("BEGIN")
    try:
        message_cursor = int(source.execute("SELECT COALESCE(MAX(id),0) FROM chat_messages").fetchone()[0])
        turn_cursor = int(source.execute("SELECT COALESCE(MAX(rowid),0) FROM bot_turns").fetchone()[0])
    finally:
        source.rollback()
    started_at_ms = clock_ms()
    with study:
        for key, value in {
            "schema_version": SCHEMA_VERSION,
            "source_path": source_path.resolve(),
            "started_at_ms": started_at_ms,
            "initial_message_cursor": message_cursor,
            "initial_turn_cursor": turn_cursor,
            "message_cursor": message_cursor,
            "turn_cursor": turn_cursor,
            "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
            "evidence_backfill_at_ms": started_at_ms,
        }.items():
            set_metadata(study, key, value)


def _record_messages(
    source: sqlite3.Connection, study: sqlite3.Connection, source_max: int
) -> set[str]:
    active_sessions: set[str] = set()
    started_at_ms = int(metadata(study, "started_at_ms"))
    cursor = int(metadata(study, "message_cursor"))
    while cursor < source_max:
        rows = source.execute(
            """SELECT id, created_at, timestamp, session_key, role, message_id,
                      sender_id, content, content_type, content_segments, images, reply_to
               FROM chat_messages WHERE id>? AND id<=? ORDER BY id LIMIT ?""",
            (cursor, source_max, BATCH_SIZE),
        ).fetchall()
        if not rows:
            # Deleted source rows may leave gaps. The high-water mark remains safe.
            cursor = source_max
            with study:
                set_metadata(study, "message_cursor", cursor)
            break
        seen_at = clock_ms()
        with study:
            for row in rows:
                persisted = int(row["created_at"] or 0)
                occurred = occurred_at_ms(str(row["timestamp"] or ""))
                study.execute(
                    """INSERT OR IGNORE INTO messages VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        row["id"], seen_at, persisted,
                        occurred,
                        str(row["session_key"] or ""), str(row["role"] or ""),
                        str(row["message_id"] or ""), str(row["sender_id"] or ""),
                        str(row["content"] or ""), str(row["content_type"] or ""),
                        str(row["content_segments"] or "[]"), str(row["reply_to"] or ""),
                    ),
                )
                _capture_media_links(
                    source, study, "message", int(row["id"]),
                    _message_media_refs(
                        str(row["content_segments"] or "[]"), str(row["images"] or "[]")
                    ),
                    seen_at, "live",
                )
                if row["role"] == "user" and persisted >= started_at_ms and occurred >= started_at_ms:
                    active_sessions.add(str(row["session_key"] or ""))
            cursor = int(rows[-1]["id"])
            set_metadata(study, "message_cursor", cursor)
    return active_sessions


def _tool_names(raw_json: str) -> list[str]:
    try:
        items = json.loads(raw_json)
    except (TypeError, ValueError):
        return []
    if not isinstance(items, list):
        return []
    names = []
    for item in items:
        if isinstance(item, dict):
            namespace = str(item.get("namespace") or "")
            function = str(item.get("function") or "")
            if function:
                names.append(f"{namespace}.{function}" if namespace else function)
    return names


def _record_turns(source: sqlite3.Connection, study: sqlite3.Connection, source_max: int) -> None:
    cursor = int(metadata(study, "turn_cursor"))
    while cursor < source_max:
        rows = source.execute(
            """SELECT rowid, turn_id, created_at, focus_platform, focus_type,
                      focus_id, conv_type, conv_id, result_json, tool_calls, world_xml
               FROM bot_turns WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT ?""",
            (cursor, source_max, BATCH_SIZE),
        ).fetchall()
        if not rows:
            cursor = source_max
            with study:
                set_metadata(study, "turn_cursor", cursor)
            break
        seen_at = clock_ms()
        with study:
            for row in rows:
                try:
                    result = json.loads(row["result_json"] or "{}")
                except (TypeError, ValueError):
                    result = {}
                if not isinstance(result, dict):
                    result = {}
                platform = str(row["focus_platform"] or "qq")
                focus_type = str(row["focus_type"] or row["conv_type"] or "")
                focus_id = str(row["focus_id"] or row["conv_id"] or "")
                study.execute(
                    """INSERT OR IGNORE INTO turns VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        row["rowid"], seen_at, int(row["created_at"] or 0),
                        str(row["turn_id"] or ""), f"{platform}:{focus_type}:{focus_id}",
                        str(result.get("prompt_snapshot_id") or ""),
                        str(result.get("request_started_at") or ""),
                        str(result.get("action_finished_at") or ""),
                        json_text(_tool_names(row["tool_calls"])),
                    ),
                )
                _capture_turn_evidence(source, study, row, seen_at, "live")
            cursor = int(rows[-1]["rowid"])
            set_metadata(study, "turn_cursor", cursor)


def _terms(content: str) -> set[str]:
    result: set[str] = set()
    for run in re.findall(r"[\u3400-\u9fff]+|[a-z0-9_]+", content.lower()):
        if "\u3400" <= run[0] <= "\u9fff":
            result.update(run[i : i + 2] for i in range(len(run) - 1))
        elif len(run) >= 3:
            result.add(run)
    return result


def _speaker_predictions(rows: list[sqlite3.Row]) -> dict:
    # Fixed, deliberately simple controls. OTHER absorbs people unseen in the
    # trailing 100 messages, which is essential in busy group conversations.
    counts: dict[str, float] = {}
    decay: dict[str, float] = {}
    for index, row in enumerate(rows):
        sender = str(row["sender_id"] or "")
        if not sender:
            continue
        counts[sender] = counts.get(sender, 0) + 1
        decay[sender] = decay.get(sender, 0) + 0.5 ** (index / 20)

    def normalize(weights: dict[str, float]) -> dict[str, float]:
        adjusted = {sender: weight + 1 for sender, weight in weights.items()}
        adjusted["__OTHER__"] = 1
        total = sum(adjusted.values())
        return {key: value / total for key, value in sorted(adjusted.items())}

    return {
        "count_v1": normalize(counts),
        "decay20_v1": normalize(decay),
        "last_sender": str(rows[0]["sender_id"] or "") if rows else "",
    }


def _candidate_rows(study: sqlite3.Connection, session_key: str, now_ms: int) -> list[sqlite3.Row]:
    started_at_ms = int(metadata(study, "started_at_ms"))
    bounds = (
        (now_ms - 6 * 60 * 60_000, now_ms - MIN_CANDIDATE_AGE_MS),
        (now_ms - HORIZON_MS, now_ms - 6 * 60 * 60_000),
        (now_ms - 7 * HORIZON_MS, now_ms - HORIZON_MS),
        (0, now_ms - 7 * HORIZON_MS),
    )
    selected = []
    for lower, upper in bounds:
        if upper <= lower:
            continue
        selected.extend(
            study.execute(
                """SELECT source_id, message_id, content, persisted_at_ms
                   FROM messages
                   WHERE session_key=? AND role='user' AND content_type='text'
                     AND length(trim(content))>=4
                     AND persisted_at_ms>=? AND persisted_at_ms<?
                     AND occurred_at_ms>=?
                     AND first_seen_at_ms<=?
                   ORDER BY persisted_at_ms DESC, source_id DESC LIMIT ?""",
                (session_key, lower, upper, started_at_ms, now_ms, CANDIDATES_PER_BAND),
            ).fetchall()
        )
    return selected


def _create_checkpoints(study: sqlite3.Connection, active_sessions: set[str], now_ms: int) -> None:
    for session_key in sorted(active_sessions):
        if ":group:" not in session_key:
            continue
        previous = study.execute(
            "SELECT created_at_ms FROM checkpoints WHERE session_key=? ORDER BY id DESC LIMIT 1",
            (session_key,),
        ).fetchone()
        if previous and now_ms - int(previous[0]) < CHECKPOINT_GAP_MS:
            continue
        recent = study.execute(
            """SELECT source_id, sender_id, content FROM messages
               WHERE session_key=? AND role='user' AND persisted_at_ms<=?
                 AND occurred_at_ms>=?
               ORDER BY persisted_at_ms DESC, source_id DESC LIMIT 100""",
            (session_key, now_ms, int(metadata(study, "started_at_ms"))),
        ).fetchall()
        if not recent:
            continue
        query = recent[:3]
        query_terms = _terms(" ".join(str(row["content"] or "") for row in query))
        candidates = _candidate_rows(study, session_key, now_ms)
        recency = [int(row["source_id"]) for row in sorted(
            candidates, key=lambda row: (-int(row["persisted_at_ms"]), -int(row["source_id"]))
        )]

        def lexical_score(row: sqlite3.Row) -> float:
            terms = _terms(str(row["content"] or ""))
            if not terms or not query_terms:
                return 0.0
            return len(terms & query_terms) / math.sqrt(len(terms) * len(query_terms))

        lexical = [int(row["source_id"]) for row in sorted(
            candidates,
            key=lambda row: (-lexical_score(row), -int(row["persisted_at_ms"]), -int(row["source_id"])),
        )]
        with study:
            study.execute(
                """INSERT INTO checkpoints
                   (created_at_ms,session_key,message_cursor,turn_cursor,
                    query_source_ids_json,candidate_source_ids_json,
                    recency_ranking_json,lexical_ranking_json,
                    speaker_predictions_json,protocol_version)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    now_ms, session_key, int(metadata(study, "message_cursor")),
                    int(metadata(study, "turn_cursor")),
                    json_text([int(row["source_id"]) for row in query]),
                    json_text([int(row["source_id"]) for row in candidates]),
                    json_text(recency), json_text(lexical),
                    json_text(_speaker_predictions(recent)), SCHEMA_VERSION,
                ),
            )


def _resolve_outcomes(study: sqlite3.Connection, now_ms: int) -> None:
    pending = study.execute(
        """SELECT c.* FROM checkpoints AS c
           WHERE (SELECT COUNT(*) FROM outcomes WHERE checkpoint_id=c.id)<2
           ORDER BY c.id"""
    ).fetchall()
    for checkpoint in pending:
        checkpoint_id = int(checkpoint["id"])
        deadline = int(checkpoint["created_at_ms"]) + HORIZON_MS
        candidates = json.loads(checkpoint["candidate_source_ids_json"])
        candidate_message_ids = {
            str(row["message_id"]): int(row["source_id"])
            for row in study.execute(
                f"SELECT source_id,message_id FROM messages WHERE source_id IN ({','.join('?' for _ in candidates)})",
                candidates,
            ).fetchall()
            if row["message_id"]
        } if candidates else {}
        future = study.execute(
            """SELECT source_id, sender_id, reply_to FROM messages
               WHERE session_key=? AND role='user' AND source_id>?
                 AND persisted_at_ms>? AND persisted_at_ms<=?
                 AND occurred_at_ms>?
               ORDER BY persisted_at_ms, source_id LIMIT ?""",
            (
                checkpoint["session_key"], checkpoint["message_cursor"],
                checkpoint["created_at_ms"], deadline,
                checkpoint["created_at_ms"], FUTURE_USER_LIMIT,
            ),
        ).fetchall()
        existing = {
            row[0] for row in study.execute(
                "SELECT task FROM outcomes WHERE checkpoint_id=?", (checkpoint_id,)
            )
        }
        with study:
            if "next_speaker" not in existing and future:
                first = future[0]
                study.execute(
                    "INSERT INTO outcomes VALUES (?,?,?,?,?)",
                    (checkpoint_id, "next_speaker", now_ms,
                     json_text({"sender_id": first["sender_id"] or "__OTHER__"}),
                     first["source_id"]),
                )
            elif "next_speaker" not in existing and now_ms >= deadline:
                study.execute(
                    "INSERT INTO outcomes VALUES (?,?,?,?,NULL)",
                    (checkpoint_id, "next_speaker", now_ms, json_text({"status": "censored"})),
                )
            if "direct_reply" not in existing:
                hit = next(
                    (row for row in future if row["reply_to"] in candidate_message_ids), None
                )
                if hit:
                    study.execute(
                        "INSERT INTO outcomes VALUES (?,?,?,?,?)",
                        (checkpoint_id, "direct_reply", now_ms,
                         json_text({"candidate_source_id": candidate_message_ids[hit["reply_to"]]}),
                         hit["source_id"]),
                    )
                elif len(future) >= FUTURE_USER_LIMIT or now_ms >= deadline:
                    study.execute(
                        "INSERT INTO outcomes VALUES (?,?,?,?,NULL)",
                        (checkpoint_id, "direct_reply", now_ms,
                         json_text({"candidate_source_id": None})),
                    )


def collect_once(source: sqlite3.Connection, study: sqlite3.Connection) -> None:
    source.execute("BEGIN")
    try:
        source_message_max = int(source.execute("SELECT COALESCE(MAX(id),0) FROM chat_messages").fetchone()[0])
        source_turn_max = int(source.execute("SELECT COALESCE(MAX(rowid),0) FROM bot_turns").fetchone()[0])
        if (source_message_max < int(metadata(study, "message_cursor"))
                or source_turn_max < int(metadata(study, "turn_cursor"))):
            raise RuntimeError("Source database timeline moved backward; stop and version a new study")
        active_sessions = _record_messages(source, study, source_message_max)
        _record_turns(source, study, source_turn_max)
    finally:
        source.rollback()
    now_ms = clock_ms()
    _resolve_outcomes(study, now_ms)
    _create_checkpoints(study, active_sessions, now_ms)


def status(study: sqlite3.Connection) -> dict:
    result = {key: metadata(study, key) for key in (
        "schema_version", "evidence_schema_version", "source_path",
        "started_at_ms", "message_cursor", "turn_cursor"
    )}
    for table in ("messages", "turns", "turn_evidence", "media_links", "checkpoints", "outcomes"):
        result[table] = int(study.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    result["archived_media_links"] = int(study.execute(
        "SELECT COUNT(*) FROM media_links WHERE status='archived'"
    ).fetchone()[0])
    result["direct_reply_hits"] = int(study.execute(
        """SELECT COUNT(*) FROM outcomes WHERE task='direct_reply'
           AND json_extract(label_json,'$.candidate_source_id') IS NOT NULL"""
    ).fetchone()[0])
    return result


@contextmanager
def single_instance(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("r+b" if lock_path.exists() else "w+b") as handle:
        handle.seek(0)
        handle.write(b"0")
        handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Prospective collector is already running") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Prospective collector is already running") from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("once", "watch", "status"))
    parser.add_argument("--source", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--study", type=Path, default=STUDY_DEFAULT)
    parser.add_argument("--interval", type=float, default=30)
    args = parser.parse_args(argv)
    if args.action == "status":
        if not args.study.is_file():
            parser.error(f"Study database does not exist: {args.study}")
        with closing(open_study(args.study, readonly=True)) as study:
            print(json_text(status(study)))
        return 0
    if args.interval < 1:
        parser.error("--interval must be at least one second")
    with single_instance(args.study):
        with closing(open_study(args.study)) as study:
            with closing(open_source(args.source)) as source:
                initialize(source, study, args.source)
            while True:
                try:
                    with closing(open_source(args.source)) as source:
                        collect_once(source, study)
                    print(json_text({"at_ms": clock_ms(), **status(study)}), flush=True)
                except (OSError, sqlite3.OperationalError) as exc:
                    if args.action == "once":
                        raise
                    print(f"Collector read failed; retrying: {exc}", file=sys.stderr, flush=True)
                if args.action == "once":
                    break
                time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
