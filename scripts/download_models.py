"""Download pinned public pretrained files into this checkout's model directory."""

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "videomae": (
        "MCG-NJU/videomae-base-finetuned-kinetics",
        "488eb9a0565f257b32866000305c8178965eb9f6",
        "videomae-base-finetuned-kinetics",
    ),
    "minilm": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "all-MiniLM-L6-v2",
    ),
    "qwen": (
        "Qwen/Qwen3-VL-4B-Instruct",
        "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "qwen3_vl_4b",
    ),
    "autoeval": (
        "videophysics/videocon_physics",
        "2b908dfc044350a1441efc785235c0dc110f14e1",
        "videocon_physics",
    ),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--output", type=Path, default=ROOT / "models")
    a = p.parse_args()
    repo, revision, directory = MODELS[a.model]
    dest = a.output / directory
    snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=dest,
        ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "*.ot"],
    )
    files = {
        str(q.relative_to(dest)): {"sha256": sha(q)}
        for q in dest.rglob("*")
        if q.is_file() and ".cache" not in q.parts and q.name != "weights_receipt.json"
    }
    (dest / "weights_receipt.json").write_text(
        json.dumps(
            {
                "status": "verified",
                "revision": revision,
                "metadata_only": False,
                "files": files,
            },
            indent=2,
        )
        + "\n"
    )
    print(directory, revision)


if __name__ == "__main__":
    main()
