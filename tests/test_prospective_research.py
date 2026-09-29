"""Causal-boundary checks for the independent shadow recorder."""

import json
import hashlib
import sqlite3

import pytest

from scripts import prospective_research as study


T0 = 2_000_000_000_000


@pytest.mark.parametrize("retired_action", ["once", "watch"])
def test_retired_cli_cannot_restart_collection(tmp_path, retired_action):
    study_path = tmp_path / "study.db"
    with pytest.raises(SystemExit) as error:
        study.main([retired_action, "--study", str(study_path)])
    assert error.value.code == 2
    assert not study_path.exists()


def _source(path):
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE chat_messages (
            id INTEGER PRIMARY KEY, created_at INTEGER, timestamp TEXT,
            session_key TEXT, role TEXT, message_id TEXT, sender_id TEXT,
            content TEXT, content_type TEXT, content_segments TEXT, images TEXT,
            reply_to TEXT
        );
        CREATE TABLE bot_turns (
            turn_id TEXT PRIMARY KEY, created_at INTEGER, focus_platform TEXT,
            focus_type TEXT, focus_id TEXT, conv_type TEXT, conv_id TEXT,
            result_json TEXT, tool_calls TEXT, world_xml TEXT
        );
        """
    )
    return db


def _message(db, source_id, *, at, message_id, reply_to="", sender="alice", content="研究需要时间"):
    from datetime import datetime, timezone

    timestamp = datetime.fromtimestamp(at / 1000, tz=timezone.utc).isoformat()
    db.execute(
        "INSERT INTO chat_messages VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (source_id, at, timestamp, "qq:group:1", "user", message_id, sender,
         content, "text", "[]", "[]", reply_to),
    )
    db.commit()


def test_boundary_prediction_and_late_backfill(tmp_path, monkeypatch):
    source_path = tmp_path / "source.db"
    study_path = tmp_path / "study.db"
    writer = _source(source_path)
    _message(writer, 1, at=T0 - 60_000, message_id="historical")

    monkeypatch.setattr(study, "clock_ms", lambda: T0)
    with study.open_source(source_path) as source, study.open_study(study_path) as record:
        study.initialize(source, record, source_path)
        assert study.status(record)["messages"] == 0
        assert study.metadata(record, "initial_message_cursor") == "1"

        _message(writer, 2, at=T0 + 60_000, message_id="candidate")
        monkeypatch.setattr(study, "clock_ms", lambda: T0 + 120_000)
        study.collect_once(source, record)
        assert study.status(record)["messages"] == 1
        assert study.status(record)["checkpoints"] == 1

        _message(writer, 3, at=T0 + 32 * 60_000, message_id="query")
        monkeypatch.setattr(study, "clock_ms", lambda: T0 + 33 * 60_000)
        study.collect_once(source, record)
        checkpoint = record.execute("SELECT * FROM checkpoints ORDER BY id DESC LIMIT 1").fetchone()
        assert json.loads(checkpoint["candidate_source_ids_json"]) == [2]
        assert json.loads(checkpoint["recency_ranking_json"]) == [2]
        assert json.loads(checkpoint["lexical_ranking_json"]) == [2]
        assert checkpoint["message_cursor"] == 3

        # A recovered older message is visible now, but it is not a future
        # outcome: its occurrence timestamp precedes the prediction.
        _message(writer, 4, at=T0 - 10_000, message_id="late", reply_to="candidate")
        writer.execute("UPDATE chat_messages SET created_at=? WHERE id=4", (T0 + 34 * 60_000,))
        _message(writer, 5, at=T0 + 34 * 60_000, message_id="unknown-time", reply_to="candidate")
        writer.execute("UPDATE chat_messages SET timestamp='' WHERE id=5")
        writer.commit()
        monkeypatch.setattr(study, "clock_ms", lambda: T0 + 35 * 60_000)
        study.collect_once(source, record)
        assert record.execute(
            "SELECT COUNT(*) FROM outcomes WHERE checkpoint_id=? AND task='direct_reply'",
            (checkpoint["id"],),
        ).fetchone()[0] == 0

        _message(writer, 6, at=T0 + 36 * 60_000, message_id="real", reply_to="candidate", sender="bob")
        monkeypatch.setattr(study, "clock_ms", lambda: T0 + 37 * 60_000)
        study.collect_once(source, record)
        outcome = record.execute(
            "SELECT label_json,evidence_source_id FROM outcomes WHERE checkpoint_id=? AND task='direct_reply'",
            (checkpoint["id"],),
        ).fetchone()
        assert json.loads(outcome[0]) == {"candidate_source_id": 2}
        assert outcome[1] == 6
        speaker = record.execute(
            "SELECT label_json,evidence_source_id FROM outcomes WHERE checkpoint_id=? AND task='next_speaker'",
            (checkpoint["id"],),
        ).fetchone()
        assert json.loads(speaker[0]) == {"sender_id": "bob"}
        assert speaker[1] == 6

        before = study.status(record)
        study.collect_once(source, record)
        assert study.status(record) == before
    writer.close()


def test_resume_keeps_original_boundary_and_schema(tmp_path, monkeypatch):
    source_path = tmp_path / "source.db"
    study_path = tmp_path / "study.db"
    writer = _source(source_path)
    _message(writer, 1, at=T0 - 1, message_id="old")
    monkeypatch.setattr(study, "clock_ms", lambda: T0)
    with study.open_source(source_path) as source, study.open_study(study_path) as record:
        study.initialize(source, record, source_path)
    _message(writer, 2, at=T0 + 1_000, message_id="new")
    monkeypatch.setattr(study, "clock_ms", lambda: T0 + 2_000)
    with study.open_source(source_path) as source, study.open_study(study_path) as record:
        study.initialize(source, record, source_path)
        study.collect_once(source, record)
        assert study.status(record)["messages"] == 1
        assert study.metadata(record, "started_at_ms") == str(T0)
    writer.close()


def test_source_rewind_stops_instead_of_reusing_ids(tmp_path, monkeypatch):
    source_path = tmp_path / "source.db"
    study_path = tmp_path / "study.db"
    writer = _source(source_path)
    _message(writer, 1, at=T0 - 1, message_id="old")
    monkeypatch.setattr(study, "clock_ms", lambda: T0)
    with study.open_source(source_path) as source, study.open_study(study_path) as record:
        study.initialize(source, record, source_path)
        writer.execute("DELETE FROM chat_messages WHERE id=1")
        writer.commit()
        with pytest.raises(RuntimeError, match="timeline moved backward"):
            study.collect_once(source, record)
    writer.close()


def test_multimodal_evidence_is_pinned_and_upgrade_is_time_marked(tmp_path, monkeypatch):
    source_path = tmp_path / "source.db"
    study_path = tmp_path / "study.db"
    writer = _source(source_path)
    writer.executescript(
        """
        CREATE TABLE media_refs (ref TEXT PRIMARY KEY, sha256 TEXT, canonical_ref TEXT);
        CREATE TABLE media_images (image_ref TEXT PRIMARY KEY, sha256 TEXT, mime TEXT, locator TEXT);
        """
    )
    raw = b"exact original image bytes"
    digest = hashlib.sha256(raw).hexdigest()
    image_ref = "260928_abcd1"
    original = tmp_path / "media" / "2026" / "09" / "image.png"
    original.parent.mkdir(parents=True)
    original.write_bytes(raw)
    writer.execute("INSERT INTO media_refs VALUES (?,?,?)", (image_ref, digest, image_ref))
    writer.execute("INSERT INTO media_images VALUES (?,?,?,?)", (image_ref, digest, "image/png", str(original)))
    writer.execute(
        "INSERT INTO bot_turns VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("old", T0 - 1, "core", "home", "default", "home", "default",
         json.dumps({"cognition": "old"}), "[]", "<world/>")
    )
    writer.commit()

    monkeypatch.setattr(study, "clock_ms", lambda: T0)
    with study.open_source(source_path) as source, study.open_study(study_path) as record:
        study.initialize(source, record, source_path)
        _message(writer, 1, at=T0 + 1_000, message_id="with-image")
        writer.execute(
            "UPDATE chat_messages SET content_type='image',content_segments=?,images=? WHERE id=1",
            (json.dumps([{"type": "image", "image_ref": image_ref}]),
             json.dumps({image_ref: {"image_ref": image_ref}})),
        )
        writer.execute(
            "INSERT INTO bot_turns VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "game", T0 + 1_000, "core", "home", "default", "home", "default",
                json.dumps({"cognition": "The scene changed", "prompt_snapshot_id": "snap-1"}),
                json.dumps([{"namespace": "browser_use", "function": "browser_control",
                             "result": {"viewport_image_ref": image_ref}}]),
                f'<world><browser><viewport_image viewport_ref="{image_ref}"/></browser></world>',
            ),
        )
        writer.commit()
        monkeypatch.setattr(study, "clock_ms", lambda: T0 + 2_000)
        study.collect_once(source, record)

        evidence = record.execute(
            "SELECT captured_at_ms,capture_kind,result_json,world_xml FROM turn_evidence"
        ).fetchone()
        assert evidence[0:2] == (T0 + 2_000, "live")
        assert json.loads(evidence[2])["cognition"] == "The scene changed"
        assert image_ref in evidence[3]
        assert json.loads(record.execute(
            "SELECT tool_calls_json FROM turn_evidence"
        ).fetchone()[0])[0]["result"]["viewport_image_ref"] == image_ref
        assert record.execute("SELECT COUNT(*) FROM turn_evidence").fetchone()[0] == 1
        links = record.execute(
            "SELECT source_kind,role,sha256,archive_path,status FROM media_links ORDER BY source_kind,role"
        ).fetchall()
        assert {(row[0], row[1]) for row in links} == {
            ("message", "message_image"), ("turn", "browser_viewport"), ("turn", "tool_image")
        }
        assert study._message_media_refs(
            json.dumps([{"forward": {"nodes": [{"image_ref": image_ref}]}}]), "[]"
        ) == {(image_ref, "message_image")}
        assert all(row[2] == digest and row[4] == "archived" for row in links)
        assert (study_path.parent / links[0][3]).read_bytes() == raw

        bad_ref = "260928_bad99"
        writer.execute("INSERT INTO media_refs VALUES (?,?,?)", (bad_ref, "0" * 64, bad_ref))
        writer.execute(
            "INSERT INTO media_images VALUES (?,?,?,?)",
            (bad_ref, "0" * 64, "image/png", str(original)),
        )
        writer.commit()
        assert study._archive_media_ref(source, record, bad_ref)[0] == "hash_mismatch"

        # Simulate an existing v1 study upgraded after these turns were first
        # observed. Recovery records its actual later capture time.
        record.execute("DELETE FROM turn_evidence")
        record.execute("DELETE FROM media_links")
        record.execute("DELETE FROM metadata WHERE key IN ('evidence_schema_version','evidence_backfill_at_ms')")
        record.commit()
        monkeypatch.setattr(study, "clock_ms", lambda: T0 + 3_000)
        study.initialize(source, record, source_path)
        recovered = record.execute(
            "SELECT source_rowid,captured_at_ms,capture_kind FROM turn_evidence"
        ).fetchall()
        assert [tuple(row) for row in recovered] == [(2, T0 + 3_000, "recovered_after_upgrade")]
        assert record.execute(
            "SELECT COUNT(*) FROM media_links WHERE capture_kind='recovered_after_upgrade'"
        ).fetchone()[0] == 3
    writer.close()
