"""Dataset downloads survive dropped connections."""

from __future__ import annotations

import io
import urllib.error

import pytest

from unnamed.data import download
from unnamed.data.download import download_files, local_path

CONTENT = b"0123456789"
FILES = [("org/Name", "dir/file.gz")]


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int, length: int | None = None) -> None:
        super().__init__(body)
        self.status = status
        self.headers = {} if length is None else {"Content-Length": str(length)}


def _server(monkeypatch, behaviours):
    """Each request takes the next behaviour; records the Range header it sent."""
    ranges = []

    def urlopen(request, timeout):
        ranges.append(request.get_header("Range"))
        behaviour = behaviours.pop(0)
        if isinstance(behaviour, Exception):
            raise behaviour
        return behaviour

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    return ranges


def test_file_lands_at_its_final_name(tmp_path, monkeypatch):
    _server(monkeypatch, [FakeResponse(CONTENT, 200, len(CONTENT))])
    download_files(FILES, tmp_path)
    assert local_path(tmp_path, *FILES[0]).read_bytes() == CONTENT


def test_finished_file_is_not_fetched_again(tmp_path, monkeypatch):
    target = local_path(tmp_path, *FILES[0])
    target.parent.mkdir(parents=True)
    target.write_bytes(CONTENT)
    assert _server(monkeypatch, []) == []
    download_files(FILES, tmp_path)


def test_early_disconnect_continues_from_where_it_stopped(tmp_path, monkeypatch):
    ranges = _server(
        monkeypatch, [FakeResponse(CONTENT[:4], 200, 10), FakeResponse(CONTENT[4:], 206, 6)]
    )
    download_files(FILES, tmp_path)
    assert ranges == [None, "bytes=4-"]
    assert local_path(tmp_path, *FILES[0]).read_bytes() == CONTENT


def test_network_error_is_retried(tmp_path, monkeypatch):
    _server(monkeypatch, [urllib.error.URLError("down"), FakeResponse(CONTENT, 200, 10)])
    download_files(FILES, tmp_path)
    assert local_path(tmp_path, *FILES[0]).read_bytes() == CONTENT


def test_server_ignoring_the_range_restarts_cleanly(tmp_path, monkeypatch):
    target = local_path(tmp_path, *FILES[0])
    target.parent.mkdir(parents=True)
    target.with_name(target.name + ".part").write_bytes(b"old")
    _server(monkeypatch, [FakeResponse(CONTENT, 200, 10)])
    download_files(FILES, tmp_path)
    assert target.read_bytes() == CONTENT


def test_giving_up_leaves_no_final_file(tmp_path, monkeypatch):
    _server(monkeypatch, [urllib.error.URLError("down") for _ in range(download._MAX_ATTEMPTS)])
    with pytest.raises(RuntimeError, match="Run the command again"):
        download_files(FILES, tmp_path)
    assert not local_path(tmp_path, *FILES[0]).exists()
