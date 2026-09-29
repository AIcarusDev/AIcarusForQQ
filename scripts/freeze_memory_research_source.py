"""Freeze consistent, local SQLite sources for the retired-collector study.

This is a one-shot offline backup, not a collector. Private data remains under
the git-ignored data directory. Existing snapshots are never overwritten.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _backup(source: Path, target: Path, *, kind: str) -> dict[str, object]:
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        raise FileExistsError(target)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(temporary)) as frozen:
                original.backup(frozen, pages=1000, sleep=0.02)
        with closing(sqlite3.connect(f"{temporary.resolve().as_uri()}?mode=ro", uri=True)) as frozen:
            if frozen.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError(f"SQLite quick_check failed: {source}")
            if kind == "source":
                counts = {
                    "max_message_id": frozen.execute(
                        "SELECT COALESCE(MAX(id), 0) FROM chat_messages"
                    ).fetchone()[0],
                    "max_turn_rowid": frozen.execute(
                        "SELECT COALESCE(MAX(rowid), 0) FROM bot_turns"
                    ).fetchone()[0],
                }
            else:
                counts = {
                    "messages": frozen.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
                    "checkpoints": frozen.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0],
                }
        info = {
            "source": str(source.resolve()),
            "file": target.name,
            "bytes": temporary.stat().st_size,
            "sha256": _sha256(temporary),
            **counts,
        }
        temporary.rename(target)
        return info
    finally:
        temporary.unlink(missing_ok=True)


def freeze(source: Path, study: Path, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    targets = (output / "source.sqlite3", output / "prospective_v1.sqlite3", manifest)
    if any(path.exists() for path in targets):
        raise FileExistsError("Research snapshot already exists; refusing to overwrite it")

    source_info = _backup(source, targets[0], kind="source")
    study_info = _backup(study, targets[1], kind="study")
    details = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "retrospective development; historical availability remains approximate",
        "media_note": "Image originals are not copied by this SQLite snapshot",
        "source": source_info,
        "prospective_v1": study_info,
    }
    manifest.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "AICQ.db")
    parser.add_argument("--study", type=Path, default=ROOT / "data" / "prospective_research.sqlite3")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "research_v2")
    args = parser.parse_args()
    print(freeze(args.source, args.study, args.output))


if __name__ == "__main__":
    main()
