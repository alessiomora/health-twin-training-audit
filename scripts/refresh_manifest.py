# SPDX-License-Identifier: MIT
"""Regenerate the input/source integrity manifest after an intentional edit."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDED = ("README.md", ".gitignore", "LICENSE-MIT", "LICENSE-CC-BY-4.0.txt", "requirements-gpu.lock", "health_twin_audit", "scripts", "data", "observations", "models", "evidence")
files = {}
for entry in INCLUDED:
    path = ROOT / entry
    paths = sorted(path.rglob("*")) if path.is_dir() else [path]
    for item in paths:
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc" and item.name != ".DS_Store":
            files[item.relative_to(ROOT).as_posix()] = hashlib.sha256(item.read_bytes()).hexdigest()
manifest = {"version": 1, "license": "CC-BY-4.0", "files": dict(sorted(files.items()))}
(ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(f"Wrote manifest for {len(files)} source, data, and observation files")
