"""Verify and hard-link registered image originals for a frozen study source.

The archive is local and git-ignored. A second run resumes incomplete work;
existing content-addressed files are verified and never overwritten.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin_images(snapshot: Path, archive: Path, allowed_media_root: Path) -> dict[str, object]:
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    archive.mkdir(parents=True, exist_ok=True)
    allowed_root = allowed_media_root.resolve()
    counts: Counter[str] = Counter()
    errors: list[dict[str, str]] = []

    with closing(sqlite3.connect(f"{snapshot.resolve().as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT image_ref, sha256, locator FROM media_images ORDER BY image_ref"
        )
        for image_ref, raw_sha, locator in rows:
            counts["registered"] += 1
            expected = str(raw_sha).lower()
            error = ""
            if not SHA256_RE.fullmatch(expected):
                error = "invalid_registered_hash"
            else:
                target = archive / expected[:2] / expected
                if target.exists():
                    if target.is_file() and _sha256(target) == expected:
                        counts["already_pinned"] += 1
                        counts["pinned_bytes"] += target.stat().st_size
                        continue
                    error = "corrupt_archived_file"
                else:
                    source = Path(str(locator))
                    try:
                        resolved = source.resolve(strict=True)
                    except OSError:
                        error = "missing_original"
                    else:
                        if not resolved.is_relative_to(allowed_root) or not resolved.is_file():
                            error = "outside_media_root"
                        elif _sha256(resolved) != expected:
                            error = "original_hash_mismatch"
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                os.link(resolved, target)
                            except OSError:
                                error = "hardlink_failed"
                            else:
                                counts["newly_pinned"] += 1
                                counts["pinned_bytes"] += resolved.stat().st_size
                                continue
            counts[error] += 1
            errors.append({"image_ref": str(image_ref), "reason": error})

    result: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot": str(snapshot.resolve()),
        "snapshot_sha256": _sha256(snapshot),
        "archive": str(archive.resolve()),
        "counts": dict(counts),
        "errors": errors,
    }
    temporary = archive / "manifest.json.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(archive / "manifest.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path,
        default=ROOT / "data" / "research_v2" / "stopped_bot_snapshot" / "source.sqlite3",
    )
    parser.add_argument(
        "--archive", type=Path,
        default=ROOT / "data" / "research_v2" / "stopped_bot_media",
    )
    parser.add_argument("--media-root", type=Path, default=ROOT / "data" / "media")
    args = parser.parse_args()
    print(json.dumps(pin_images(args.snapshot, args.archive, args.media_root)["counts"]))


if __name__ == "__main__":
    main()
