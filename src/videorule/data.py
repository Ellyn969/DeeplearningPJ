"""Standalone final snapshot; no historical annotation workspace is required."""

from pathlib import Path
from .common import ROOT, file_hash, read_json, read_jsonl

DEFAULT_DATA = ROOT / "data/final"


def load_dataset(directory=DEFAULT_DATA):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    for name, expected in manifest["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_hash(path) != expected:
            raise ValueError("Final snapshot hash mismatch: " + name)
    splits = {
        s: read_jsonl(directory / (s + ".jsonl"))
        for s in ("train", "validation", "test")
    }
    seen = set()
    videos = {r["video_id"]: r for r in read_jsonl(directory / "videos.jsonl")}
    for split, rows in splits.items():
        if not rows:
            raise ValueError("Empty split: " + split)
        for r in rows:
            if r["sample_id"] in seen or r["partition"] != split:
                raise ValueError("Duplicate sample or inconsistent partition")
            seen.add(r["sample_id"])
            if type(r["label"]) is not int or r["label"] not in (0, 1, 2):
                raise ValueError("Invalid label; missing labels cannot become CBD")
            v = videos[r["video_id"]]
            if any(r[k] != v[k] for k in ("video_path", "video_sha256")):
                raise ValueError("Rule/media identity mismatch")
            if (
                Path(r["video_path"]).is_absolute()
                or ".." in Path(r["video_path"]).parts
            ):
                raise ValueError("Media paths must remain relative to media root")
    for key in ("video_id", "scene_component_id", "action_block_id"):
        groups = {s: {r[key] for r in rows} for s, rows in splits.items()}
        for a, b in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ):
            if groups[a] & groups[b]:
                raise ValueError("Cross-split overlap: " + key)
    return splits, manifest


def media_path(row, root):
    root = Path(root).resolve()
    path = (root / row["video_path"]).resolve()
    if not path.is_relative_to(root) or file_hash(path) != row["video_sha256"]:
        raise ValueError("Missing or changed media: " + row["video_id"])
    return path
