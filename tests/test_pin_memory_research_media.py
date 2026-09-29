"""Media evidence is pinned only when original bytes match the registry."""

import hashlib
import sqlite3

from scripts.pin_memory_research_media import pin_images


def test_pin_images_verifies_bytes_and_resumes(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    good = media / "good.png"
    good.write_bytes(b"known original bytes")
    bad = media / "bad.png"
    bad.write_bytes(b"different bytes")
    digest = hashlib.sha256(good.read_bytes()).hexdigest()
    bad_expected = hashlib.sha256(b"registered but unavailable bytes").hexdigest()
    missing_expected = hashlib.sha256(b"missing original bytes").hexdigest()
    snapshot = tmp_path / "source.sqlite3"
    with sqlite3.connect(snapshot) as db:
        db.execute("CREATE TABLE media_images (image_ref TEXT, sha256 TEXT, locator TEXT)")
        db.executemany(
            "INSERT INTO media_images VALUES (?,?,?)",
            [
                ("good", digest, str(good)),
                ("bad", bad_expected, str(bad)),
                ("missing", missing_expected, str(media / "missing.png")),
            ],
        )

    archive = tmp_path / "archive"
    result = pin_images(snapshot, archive, media)
    target = archive / digest[:2] / digest
    assert target.samefile(good)
    assert result["counts"]["newly_pinned"] == 1
    assert result["counts"]["original_hash_mismatch"] == 1
    assert result["counts"]["missing_original"] == 1
    assert {error["reason"] for error in result["errors"]} == {
        "original_hash_mismatch", "missing_original"
    }

    good.unlink()
    second = pin_images(snapshot, archive, media)
    assert second["counts"]["already_pinned"] == 1
    assert target.read_bytes() == b"known original bytes"

    target.write_bytes(b"altered after pinning")
    third = pin_images(snapshot, archive, media)
    assert third["counts"]["corrupt_archived_file"] == 1
    assert {error["image_ref"] for error in third["errors"]} == {"good", "bad", "missing"}
