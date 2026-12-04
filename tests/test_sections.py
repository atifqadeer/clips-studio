"""Light copies and full-quality pieces (sources/sections.py)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from sources import sections

URL = "https://www.youtube.com/watch?v=abcdefghijk"


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "downloads" / "abcdefghijk.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"light copy")
    return source


def _piece(source: Path, start: float, end: float) -> Path:
    where = sections.folder(source)
    where.mkdir(parents=True, exist_ok=True)
    path = where / f"{round(start * 1000)}-{round(end * 1000)}{sections.SUFFIX}"
    path.write_bytes(b"piece")
    return path


def _config(**clips) -> dict:
    return {"clips": clips, "video": {}, "paths": {"data_dir": "unused"}}


def test_threshold_default_and_off():
    assert sections.after_seconds(_config()) == sections.DEFAULT_AFTER_MINUTES * 60
    assert sections.after_seconds({**_config(), "video": {"section_downloads_after_minutes": 0}}) is None
    assert sections.after_seconds({**_config(), "video": {"section_downloads_after_minutes": 45}}) == 2700


@pytest.mark.parametrize("flag", [{"whole": True}, {"vertical_live": True}, {"sport": "basketball"}])
def test_off_where_a_light_copy_would_cost_quality(flag):
    assert sections.after_seconds(_config(**flag)) is None


def test_full_copy_is_its_own_piece(tmp_path):
    source = _source(tmp_path)
    assert sections.resolve(source, 100, 130) == (source, 0.0)


def test_marker_round_trip(tmp_path):
    source = _source(tmp_path)
    sections.mark_light(source, URL)
    assert sections.light_url(source) == URL and sections.is_light(source)
    sections.clear_light(source)
    assert not sections.is_light(source)


def test_covering_piece_is_reused(tmp_path, monkeypatch):
    source = _source(tmp_path)
    sections.mark_light(source, URL)
    piece = _piece(source, 90, 160)
    monkeypatch.setattr(sections, "_download", lambda *a: pytest.fail("downloaded again"))
    monkeypatch.setattr(sections, "start_time", lambda p: 88.5)
    assert sections.resolve(source, 100, 130) == (piece, 88.5)


def test_uncovered_stretch_fetches_a_padded_piece(tmp_path, monkeypatch):
    source = _source(tmp_path)
    sections.mark_light(source, URL)
    _piece(source, 90, 120)                     # ends too early for 100-130
    asked = []

    def fake(src, url, start, end):
        asked.append((start, end))
        return _piece(src, start, end)

    monkeypatch.setattr(sections, "_download", fake)
    monkeypatch.setattr(sections, "start_time", lambda p: 0.5)
    path, offset = sections.resolve(source, 100, 130)
    assert asked == [(100 - sections.PAD_BEFORE, 130 + sections.PAD_AFTER)]
    assert path.exists() and offset == 0.5


def test_failed_fetch_falls_back_to_the_light_copy(tmp_path, monkeypatch, capsys):
    source = _source(tmp_path)
    sections.mark_light(source, URL)

    def boom(*a):
        raise RuntimeError("HTTP error 403 Forbidden")

    monkeypatch.setattr(sections, "_download", boom)
    assert sections.resolve(source, 100, 130) == (source, 0.0)
    assert "light copy" in capsys.readouterr().out


def test_unreadable_piece_start_falls_back(tmp_path, monkeypatch):
    source = _source(tmp_path)
    sections.mark_light(source, URL)
    _piece(source, 90, 160)

    def unreadable(path):
        raise RuntimeError("could not read")

    monkeypatch.setattr(sections, "start_time", unreadable)
    assert sections.resolve(source, 100, 130) == (source, 0.0)


def test_same_stretch_from_two_threads_downloads_once(tmp_path, monkeypatch):
    source = _source(tmp_path)
    sections.mark_light(source, URL)
    started, release, calls = threading.Event(), threading.Event(), []

    def slow(src, url, start, end):
        calls.append((start, end))
        started.set()
        release.wait(5)
        return _piece(src, start, end)

    monkeypatch.setattr(sections, "_download", slow)
    results = []
    first = threading.Thread(target=lambda: results.append(sections.ensure(source, URL, 100, 130)))
    first.start()
    started.wait(5)
    second = threading.Thread(target=lambda: results.append(sections.ensure(source, URL, 105, 125)))
    second.start()
    release.set()
    first.join(5), second.join(5)
    assert len(calls) == 1 and len(results) == 2 and results[0] == results[1]


def test_prefetch_does_nothing_for_a_full_copy(tmp_path, monkeypatch):
    source = _source(tmp_path)
    monkeypatch.setattr(sections, "_download", lambda *a: pytest.fail("fetched for a full copy"))
    assert sections.prefetch(source, [(1, 2)]) == 0


def test_youtube_long_video_comes_down_light(tmp_path, monkeypatch):
    from sources import youtube

    seen = {}

    def fake_extract(url, opts, download=False, process=True):
        if not download:
            return {"duration": 7200, "is_live": False}
        seen["format"] = opts["format"]
        (tmp_path / "abcdefghijk.mp4").write_bytes(b"x")
        return {"id": "abcdefghijk", "title": "t", "duration": 7200}

    monkeypatch.setattr(youtube, "extract_info", fake_extract)
    video = youtube.download(URL, tmp_path, light_after=1200)
    assert seen["format"] == sections.LIGHT_FORMAT
    assert sections.light_url(video.path) == URL


def test_youtube_short_video_comes_down_whole(tmp_path, monkeypatch):
    from sources import youtube

    seen = {}

    def fake_extract(url, opts, download=False, process=True):
        if not download:
            return {"duration": 600, "is_live": False}
        seen["format"] = opts["format"]
        (tmp_path / "abcdefghijk.mp4").write_bytes(b"x")
        return {"id": "abcdefghijk", "title": "t", "duration": 600}

    monkeypatch.setattr(youtube, "extract_info", fake_extract)
    video = youtube.download(URL, tmp_path, light_after=1200)
    assert seen["format"] != sections.LIGHT_FORMAT
    assert not sections.is_light(video.path)
