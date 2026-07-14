import hashlib
import json
import os
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_file_manifest(root, files):
    root = Path(root).resolve()
    entries = []
    for file_path in sorted((Path(path).resolve() for path in files), key=str):
        relative = file_path.relative_to(root).as_posix()
        entries.append({
            "path": relative,
            "size": file_path.stat().st_size,
            "sha256": sha256_file(file_path),
        })
    return entries


def verify_file_manifest(root, manifest):
    root = Path(root)
    errors = []
    for entry in manifest:
        path = root / entry["path"]
        if not path.is_file():
            errors.append({"path": entry["path"], "reason": "missing"})
            continue
        if path.stat().st_size != entry["size"]:
            errors.append({"path": entry["path"], "reason": "size_mismatch"})
            continue
        if sha256_file(path) != entry["sha256"]:
            errors.append({"path": entry["path"], "reason": "sha256_mismatch"})
    return errors


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def verify_manifest(root, manifest):
    if isinstance(manifest, (str, os.PathLike)):
        with Path(manifest).open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    return verify_file_manifest(root, manifest["files"])

