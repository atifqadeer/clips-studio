"""Long YouTube videos: find the clips on a light copy, render them from
full-quality pieces.

A 24-hour stream is 43 GB at 1080p, which on an ordinary connection is well
over an hour of downloading before anything else can start, and almost all of
it is footage no clip will use. Finding the moments needs the audio (for the
transcript) and a picture good enough to measure motion, scene cuts and faces:
360p does that, and the whole stream at 360p is a few GB. So a long YouTube
video is downloaded that way, and each clip's own stretch is fetched at full
quality only when it is rendered.

The light copy stays where every other source lives (downloads/<id>.mp4), so
everything that reads the whole video works on it unchanged. A marker file in
downloads/sections/<id>/ says it is light; `resolve` is what the renderer asks
for the file a clip should be cut from, and on a light copy it downloads (or
reuses) a full-quality piece covering the clip, a little wider on each side so
an edit that moves the clip's ends slightly needs nothing new.

The pieces are Matroska with the stream's own timestamps (-copyts): a piece
taken from 3600 s starts at the keyframe before it, say 3594.03 s, and says so.
`resolve` returns that start, which the cut subtracts, so a clip cut from a
piece is frame-for-frame the clip cut from the whole video.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The analysis copy: H.264 so it decodes fast, the best audio, because the
# transcript is made from it. 480p only where a video has no 360p H.264.
LIGHT_FORMAT = (
    "bv*[height<=360][vcodec^=avc1]+ba[ext=m4a]"
    "/bv*[height<=480][ext=mp4][vcodec!^=av01]+ba[ext=m4a]"
    "/b[height<=480]"
)
# The pieces: what sources/youtube.py downloads a whole video as.
FULL_FORMAT = (
    "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]"
    "/bv*[height<=1080][ext=mp4][vcodec!^=av01]+ba[ext=m4a]"
    "/b[ext=mp4]/b"
)
# How much wider than the clip a piece is fetched: room for the editor's
# small trims and the renderer's end padding without a second download.
PAD_BEFORE = 10.0
PAD_AFTER = 20.0
# Default for config video.section_downloads_after_minutes.
DEFAULT_AFTER_MINUTES = 20
# Pieces fetched at once before rendering. YouTube serves one connection at a
# few Mbit/s for a seek-and-copy, so several together fill the line.
PREFETCH_WORKERS = 4
# YouTube's media links last about six hours; asked again well inside that.
URL_LIFETIME = 3600
MARKER = "source.json"
SUFFIX = ".mkv"


def after_seconds(config: dict) -> float | None:
    """How long a YouTube video must be (seconds) to be downloaded light, or
    None when this is off for the job.

    Off where a light copy would cost quality or not help: a whole-video
    render (every frame is in the clip), a Vertical Live (its own download),
    a sport (the ball is found on the analysis picture) and remote rendering
    (the render PC gets the source file, not these pieces)."""
    clips = config.get("clips") or {}
    if clips.get("whole") or clips.get("vertical_live") or clips.get("sport"):
        return None
    try:
        from core.paths import resolve_data_dir
        from remote_render import settings as remote_settings

        remote = remote_settings.load(resolve_data_dir(config))
        if remote.get("enabled") and remote.get("mode", "local") != "local":
            return None
    except Exception:
        pass    # no remote-render settings: rendering is here
    minutes = (config.get("video") or {}).get("section_downloads_after_minutes", DEFAULT_AFTER_MINUTES)
    try:
        minutes = float(minutes)
    except (TypeError, ValueError):
        minutes = DEFAULT_AFTER_MINUTES
    return minutes * 60 if minutes > 0 else None


def folder(source: Path) -> Path:
    return source.parent / "sections" / source.stem


def mark_light(source: Path, url: str) -> None:
    """Record that `source` is a light copy of `url`."""
    where = folder(source)
    where.mkdir(parents=True, exist_ok=True)
    (where / MARKER).write_text(json.dumps({"url": url, "format": FULL_FORMAT}), encoding="utf-8")


def clear_light(source: Path) -> None:
    """`source` is a full copy: its pieces, if any, are no longer needed to
    render from, though they are left for the cleanup to count."""
    (folder(Path(source)) / MARKER).unlink(missing_ok=True)


def light_url(source: Path) -> str | None:
    """The link `source` is a light copy of, or None for a full copy."""
    try:
        data = json.loads((folder(Path(source)) / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    url = data.get("url") if isinstance(data, dict) else None
    return url if isinstance(url, str) and url else None


def is_light(source: Path) -> bool:
    return light_url(source) is not None


def resolve(source: Path, start: float, end: float) -> tuple[Path, float]:
    """The file to cut [start, end] from, and the time to subtract from a
    position in the video to find it in that file.

    `source` itself and 0 for a full copy. For a light copy, a full-quality
    piece covering the stretch, downloaded now if there is none yet. If that
    download fails (offline, YouTube refusing), the light copy itself, so the
    clip still comes out, at its quality, and says so."""
    source = Path(source)
    url = light_url(source)
    if url is None:
        return source, 0.0
    try:
        piece = ensure(source, url, start, end)
        return piece, start_time(piece)
    except Exception as e:
        print(f"      Could not fetch {start:.0f}s-{end:.0f}s at full quality ({_short(e)}); "
              "this clip is made from the light copy instead")
        return source, 0.0


def prefetch(source: Path, windows: list[tuple[float, float]]) -> int:
    """Fetch the pieces for these clip windows before rendering, several at a
    time. Returns how many are now on disk. Failures are left for `resolve`
    to report, clip by clip."""
    source = Path(source)
    url = light_url(source)
    if url is None or not windows:
        return 0

    def one(window):
        try:
            ensure(source, url, *window)
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=PREFETCH_WORKERS) as pool:
        return sum(pool.map(one, windows))


# ---------------------------------------------------------------- the pieces

_lock = threading.Lock()
_inflight: dict[tuple[str, int, int], threading.Event] = {}
_info_lock = threading.Lock()
_info: dict[str, tuple[float, list[dict]]] = {}


def _name(start: float, end: float) -> str:
    return f"{round(start * 1000)}-{round(end * 1000)}"


def _span(path: Path) -> tuple[int, int] | None:
    try:
        a, b = path.stem.split("-")
        return int(a), int(b)
    except ValueError:
        return None


def covering(source: Path, start: float, end: float) -> Path | None:
    """A piece already on disk that covers [start, end]."""
    where = folder(Path(source))
    if not where.is_dir():
        return None
    lo, hi = round(start * 1000), round(end * 1000)
    for path in sorted(where.glob(f"*{SUFFIX}")):
        span = _span(path)
        if span and span[0] <= lo and span[1] >= hi:
            return path
    return None


def ensure(source: Path, url: str, start: float, end: float) -> Path:
    """A piece covering [start, end]: one on disk, one another thread is
    already fetching, or a new one."""
    want_start, want_end = max(0.0, start - PAD_BEFORE), end + PAD_AFTER
    lo, hi = round(start * 1000), round(end * 1000)
    while True:
        with _lock:
            found = covering(source, start, end)
            if found is not None:
                return found
            waiting = next(
                (event for (vid, a, b), event in _inflight.items()
                 if vid == source.stem and a <= lo and b >= hi),
                None,
            )
            if waiting is None:
                key = (source.stem, round(want_start * 1000), round(want_end * 1000))
                _inflight[key] = threading.Event()
                break
        waiting.wait()      # then look again: it may have failed
    try:
        return _download(source, url, want_start, want_end)
    finally:
        with _lock:
            _inflight.pop(key).set()


def _formats(url: str) -> list[dict]:
    """The full-quality video and audio formats' links, asked again once the
    last answer is older than URL_LIFETIME."""
    from sources.ytdlp_common import extract_info

    with _info_lock:
        cached = _info.get(url)
        if cached and time.monotonic() - cached[0] < URL_LIFETIME:
            return cached[1]
        info = extract_info(url, {"quiet": True, "no_warnings": True, "format": FULL_FORMAT})
        formats = list(info.get("requested_formats") or [info])
        if not all(f.get("url") for f in formats):
            raise RuntimeError("YouTube gave no link for the full-quality video")
        _info[url] = (time.monotonic(), formats)
        return formats


def _download(source: Path, url: str, start: float, end: float) -> Path:
    from core.binaries import ffmpeg

    where = folder(source)
    where.mkdir(parents=True, exist_ok=True)
    final = where / f"{_name(start, end)}{SUFFIX}"
    part = where / f"{_name(start, end)}.part{SUFFIX}"
    formats = _formats(url)
    length = end - start

    cmd = [ffmpeg(), "-y", "-v", "error", "-copyts"]
    for f in formats:
        headers = "".join(f"{k}: {v}\r\n" for k, v in (f.get("http_headers") or {}).items())
        cmd += [
            "-reconnect", "1", "-reconnect_on_network_error", "1", "-reconnect_delay_max", "5",
            "-rw_timeout", "30000000",
            *(["-headers", headers] if headers else []),
            # -t on each input, not the output: with -copyts an output -t is
            # measured from 0 and would end the piece before it began.
            "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", f["url"],
        ]
    if len(formats) == 1:
        cmd += ["-map", "0"]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-c", "copy", str(part)]

    begun = time.monotonic()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0 or not part.is_file() or part.stat().st_size < 64 * 1024:
        part.unlink(missing_ok=True)
        # A link that stopped working is asked for again next time.
        with _info_lock:
            _info.pop(url, None)
        raise RuntimeError((result.stderr or "ffmpeg wrote nothing").strip().splitlines()[-1][:200])
    part.replace(final)
    size = final.stat().st_size / 1e6
    print(f"      Fetched {start:.0f}s-{end:.0f}s at full quality "
          f"({size:.0f} MB in {time.monotonic() - begun:.0f}s)")
    return final


def start_time(path: Path) -> float:
    """Where a piece begins in the video (its first timestamp)."""
    from core.binaries import ffprobe

    out = subprocess.run(
        [ffprobe(), "-v", "error", "-show_entries", "format=start_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        # Guessing 0 would cut the wrong stretch; the caller falls back to
        # the light copy instead.
        raise RuntimeError(f"could not read where {path.name} begins") from None


def _short(error: Exception) -> str:
    text = str(error).strip().splitlines()
    return (text[-1] if text else type(error).__name__)[:160]
