"""Offline downloader tests. No real video or checkpoint is needed."""
import hashlib
from unittest.mock import MagicMock

import pytest

from scripts import isl_archive as archive


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    monkeypatch.setattr(archive, "DATA", tmp_path)
    monkeypatch.setattr(archive.requests, "get", lambda *a, **kw: pytest.fail("network request"))
    name = "user004/Clips_User004_R2_Black__session3.mp4"
    rows = [(name, 6, hashlib.sha256(b"abcdef").hexdigest())]
    raw = archive._canonical(rows)
    monkeypatch.setattr(archive, "INDEX_SHA", hashlib.sha256(raw).hexdigest())
    (tmp_path / "inventory.json").write_bytes(raw)
    weights, video = archive._assets()
    video.path.parent.mkdir(parents=True)
    return weights, video


def test_offline_validation_and_review(monkeypatch, tiny):
    weights, video = tiny
    with pytest.raises(ValueError, match="2 missing or corrupt"):
        archive.verify_local()
    weights.path.write_bytes(b"model")
    model = archive.Asset(weights.path, 5, hashlib.sha256(b"model").hexdigest(), weights.url)
    monkeypatch.setattr(archive, "_assets", lambda **kw: [model, video])
    video.path.write_bytes(b"abcdef")
    archive.download()
    assert archive.verify_local() == [dict(path=video.path, user="user004", label="Black",
                                           sha256=video.sha256)]
    sheet = archive.DATA / "review.csv"
    assert "user004,Black,pending" in sheet.read_text()
    sheet.write_text("reviewed")
    archive.download()
    assert sheet.read_text() == "reviewed"
    video.path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="1 missing or corrupt"):
        archive.verify_local()


def test_inventory_must_be_pinned(tiny):
    index = archive.DATA / "inventory.json"
    index.write_text("[]")
    with pytest.raises(ValueError, match="download_all"):
        archive.verify_local()
    index.unlink()
    with pytest.raises(ValueError, match="download_all"):
        archive.verify_local()


@pytest.mark.parametrize("status,body", [(206, b"def"), (200, b"abcdef")])
def test_byte_resume_and_server_fallback(monkeypatch, tiny, status, body):
    _, item = tiny
    item.partial.write_bytes(b"abc")
    item.path.write_bytes(b"earlier file")
    response = MagicMock()
    response.status_code = status
    response.headers = {"Content-Range": "bytes 3-5/6"}
    response.iter_content.return_value = [body]
    request = MagicMock()
    request.return_value.__enter__.return_value = response
    monkeypatch.setattr(archive.requests, "get", request)
    archive._transfer(item)
    assert request.call_args.kwargs["headers"]["Range"] == "bytes=3-"
    assert item.path.read_bytes() == b"abcdef"
    assert next(item.path.parent.glob("*.unverified-*")).read_bytes() == b"earlier file"
    assert not item.partial.exists()


def test_invalid_partial_does_not_replace_original(tiny):
    _, item = tiny
    item.partial.write_bytes(b"broken")
    item.path.write_bytes(b"original")
    with pytest.raises(ValueError, match="SHA-256"):
        archive._transfer(item)
    assert not item.partial.exists()
    assert item.path.read_bytes() == b"original"


def test_space_check_precedes_transfer(monkeypatch, tiny):
    monkeypatch.setattr(archive.shutil, "disk_usage", lambda path: MagicMock(free=1))
    with pytest.raises(ValueError, match="Free space"):
        archive.download()
