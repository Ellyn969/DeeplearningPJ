#!/usr/bin/env python3
"""Audit a release snapshot without printing matched private information.

Run from any directory: python tools/audit_release.py [release-directory].
This scans files, not remote branches, Git history, or release attachments.
Exit status is 0 for a clean scan, 1 for findings, and 2 for an invalid root.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
from pathlib import Path


PATTERNS = {
    "private_key": re.compile(
        r"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----"
    ),
    "service_token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,}|"
        r"hf_[A-Za-z0-9]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{32,}|"
        r"AKIA[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{20,})\b"
    ),
    "credential_assignment": re.compile(
        r"(?i)(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|"
        r"client[_-]?secret)[\"']?\s*[=:]\s*[\"'][^\"'\s]{8,}[\"']"
    ),
    "authenticated_url": re.compile(r"(?i)https?://[^\s/:]+:[^\s/@]+@"),
    "signed_or_secret_url": re.compile(
        r"(?i)[?&](?:access_token|api_key|token|X-Amz-Signature|X-Goog-Signature)=[^&\s\"']{8,}"
    ),
    "user_filesystem_path": re.compile(
        r"(?<![A-Za-z])/(?:home|Users)/[^/\s\"']+/|/roo" r"t/|[A-Za-z]:\\Users\\"
    ),
    "cluster_filesystem_path": re.compile(r"/(?:hpc2hdd|gpfs|scratch)/[A-Za-z0-9_/-]+"),
    "remote_connection": re.compile(
        r"(?i)\b(?:ssh|scp|sftp)://|\b(?:root|ubuntu|ec2-user)@[\w.-]+|"
        r"(?:^|[\s\"'])ssh\s+(?:-[\w=./~ -]+\s+)?[\w.-]+@?[\w.-]*|"
        r"\b(?:IdentityFile|ControlPath|ProxyJump)\s+\S+"
    ),
    "cluster_account": re.compile(r"\baiaa\d{4}_[A-Za-z0-9_]+\b"),
}
IPV4 = re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w.])")
SAFE_IPS = {"0.0.0.0", "127.0.0.1", "255.255.255.255"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
PRIVATE_DIRS = {
    ".ssh",
    ".aws",
    ".azure",
    ".gcloud",
    ".agents",
    ".codex",
    ".venv",
    "venv",
    "node_modules",
}
PRIVATE_NAMES = {
    "id_rsa",
    "id_ed25519",
    "id_dsa",
    "known_hosts",
    "authorized_keys",
    "credentials",
    ".netrc",
}
MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".pkl", ".pickle"}
MEDIA_SUFFIXES = {".mp4", ".webm", ".ogv", ".avi", ".mov", ".mkv", ".wav", ".mp3"}


def audit(root: Path, max_bytes: int) -> dict:
    findings: list[dict] = []
    scanned = 0
    skipped = 0

    def add(path: Path, category: str, line: int | None = None) -> None:
        item = {"path": path.relative_to(root).as_posix(), "category": category}
        if line is not None:
            item["line"] = line
        findings.append(item)

    for base, dirs, names in os.walk(root, followlinks=False):
        base_path = Path(base)
        for name in list(dirs):
            path = base_path / name
            if path.is_symlink():
                add(path, "symlink")
                dirs.remove(name)
            elif name in SKIP_DIRS:
                dirs.remove(name)
            elif name in PRIVATE_DIRS:
                add(path, "private_or_environment_directory")
                dirs.remove(name)
        for name in sorted(names):
            path = base_path / name
            if path.is_symlink():
                add(path, "symlink")
                continue
            if not path.is_file():
                add(path, "non_regular_file")
                continue
            scanned += 1
            if name in PRIVATE_NAMES or path.suffix.lower() in {
                ".pem",
                ".key",
                ".p12",
                ".pfx",
            }:
                add(path, "credential_file")
            if (
                name == ".env"
                or (name.startswith(".env.") and name != ".env.example")
                or (name.endswith(".env") and not name.endswith(".example.env"))
            ):
                add(path, "environment_file")
            if path.suffix.lower() in MODEL_SUFFIXES:
                add(path, "model_or_pickle_payload")
            if path.suffix.lower() in MEDIA_SUFFIXES:
                add(path, "media_payload_requires_separate_release_review")
            if path.stat().st_size > max_bytes:
                add(path, "oversized_file")
                skipped += 1
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                # Binary assets are counted; no claim is made to inspect metadata
                # or hidden content inside arbitrary binary formats.
                skipped += 1
                continue
            for lineno, line in enumerate(content.splitlines(), 1):
                for category, pattern in PATTERNS.items():
                    if pattern.search(line):
                        add(path, category, lineno)
                for match in IPV4.finditer(line):
                    value = match.group(0)
                    try:
                        ipaddress.ip_address(value)
                    except ValueError:
                        continue
                    if value not in SAFE_IPS:
                        add(path, "network_address", lineno)
                        break
    return {
        "status": "passed" if not findings else "failed",
        "files_scanned": scanned,
        "binary_or_oversized_files_not_content_scanned": skipped,
        "scope": "release filesystem; excludes Git metadata and generated Python caches",
        "findings": sorted(
            findings, key=lambda x: (x["path"], x.get("line", 0), x["category"])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--max-bytes", type=int, default=10 * 1024 * 1024)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or args.max_bytes <= 0:
        parser.error("root must be a directory and --max-bytes must be positive")
    result = audit(root, args.max_bytes)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
