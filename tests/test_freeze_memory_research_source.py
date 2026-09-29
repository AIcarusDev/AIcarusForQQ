"""The one-shot research freeze must preserve source rows and never overwrite."""

import hashlib
import json
import sqlite3

import pytest

from scripts.freeze_memory_research_source import freeze


def test_freeze_is_consistent_and_refuses_to_overwrite(tmp_path):
    source = tmp_path / "AICQ.db"
    study = tmp_path / "study.db"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE chat_messages (id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE bot_turns (turn_id TEXT)")
        db.execute("INSERT INTO chat_messages VALUES (7)")
        db.execute("INSERT INTO bot_turns VALUES ('turn')")
    with sqlite3.connect(study) as db:
        db.execute("CREATE TABLE messages (id INTEGER)")
        db.execute("CREATE TABLE checkpoints (id INTEGER)")
        db.execute("INSERT INTO messages VALUES (1)")

    output = tmp_path / "frozen"
    manifest = freeze(source, study, output)
    details = json.loads(manifest.read_text(encoding="utf-8"))
    assert details["source"]["max_message_id"] == 7
    assert details["source"]["max_turn_rowid"] == 1
    assert details["prospective_v1"]["messages"] == 1
    for entry in (details["source"], details["prospective_v1"]):
        frozen = output / entry["file"]
        assert entry["sha256"] == hashlib.sha256(frozen.read_bytes()).hexdigest()
        with sqlite3.connect(frozen) as db:
            assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"

    before = manifest.read_bytes()
    with pytest.raises(FileExistsError):
        freeze(source, study, output)
    assert manifest.read_bytes() == before
