"""Obtain or verify the exact final media; no model service or account required."""

from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, target):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.username or parts.password:
        raise ValueError("Only public HTTPS source URLs are accepted")
    url = urlunsplit(
        (parts.scheme, parts.netloc, quote(parts.path, safe="/%:@"), parts.query, "")
    )
    with urlopen(
        Request(url, headers={"User-Agent": "video-rule-transfer/1.0"}), timeout=120
    ) as response:
        with target.open("wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)


def prepare(row, target, copy_from=None):
    expected = row["video_sha256"]
    if target.exists():
        if sha(target) != expected:
            raise ValueError("Existing media differs; move it aside before retrying")
        return "verified"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="media-", dir=target.parent) as tmp:
        tmp = Path(tmp)
        staged = tmp / "video.mp4"
        if copy_from:
            copy_from = copy_from.resolve()
            source = (copy_from / row["video_path"]).resolve()
            if not source.is_relative_to(copy_from):
                raise ValueError("Source media resolves outside copy-from directory")
            if sha(source) != expected:
                raise ValueError("Supplied media differs from the released identity")
            shutil.copyfile(source, staged)
        elif "derivation" not in row:
            download(row["source_url"], staged)
        else:
            suffix = Path(urlsplit(row["source_url"]).path).suffix
            original = tmp / ("original" + suffix)
            download(row["source_url"], original)
            if sha(original) != row["original_video_sha256"]:
                raise ValueError("Public source bytes changed")
            start, end = (
                row["source_window_start_seconds"],
                row["source_window_end_seconds"],
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(original),
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"trim=start={start}:end={end},setpts=PTS-STARTPTS",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-fps_mode",
                    "passthrough",
                    "-enc_time_base",
                    "1:1000",
                    "-an",
                    "-movflags",
                    "+faststart",
                    str(staged),
                ],
                check=True,
            )
        if sha(staged) != expected:
            raise ValueError(
                "Media hash mismatch. For derived clips use the recorded encoder build or an exact archived clip; re-encoding is not byte invariant."
            )
        staged.replace(target)
    return "prepared"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/final")
    p.add_argument("--media-root", type=Path, default=ROOT / "data/media")
    p.add_argument(
        "--split", choices=["train", "validation", "test", "all"], default="train"
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Explicitly fetch missing public source media",
    )
    p.add_argument(
        "--copy-from",
        type=Path,
        help="Directory containing exact files named by video_path",
    )
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.download and args.copy_from:
        p.error("Choose download or copy-from")
    manifest = json.loads((args.data / "manifest.json").read_text())
    if sha(args.data / "videos.jsonl") != manifest["files"]["videos.jsonl"]:
        raise ValueError("Video manifest integrity check failed")
    rows = [
        json.loads(l) for l in (args.data / "videos.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if args.split == "all" or r["partition"] == args.split]
    if args.limit is not None:
        if args.limit < 1:
            p.error("limit must be positive")
        rows = rows[: args.limit]
    counts = {"verified": 0, "prepared": 0, "missing": 0, "failed": 0}
    for row in rows:
        relative = Path(row["video_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Media path must remain within media-root")
        media_root = args.media_root.resolve()
        target = (media_root / relative).resolve()
        if not target.is_relative_to(media_root):
            raise ValueError("Media resolves outside media-root directory")
        if not target.exists() and not (args.download or args.copy_from):
            counts["missing"] += 1
            continue
        try:
            counts[prepare(row, target, args.copy_from)] += 1
        except Exception as error:
            counts["failed"] += 1
            print(
                json.dumps(
                    {
                        "video_id": row["video_id"],
                        "error": type(error).__name__,
                        "detail": str(error),
                    }
                )
            )
    print(json.dumps({"split": args.split, "selected": len(rows), **counts}, indent=2))
    raise SystemExit(1 if counts["failed"] or counts["missing"] else 0)


if __name__ == "__main__":
    main()
