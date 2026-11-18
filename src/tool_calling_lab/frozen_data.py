"""Write deterministic splits and verify existing datasets before reusing them."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .io import sha256

# Fingerprints of the pre-migration manifests at a0ae862. Only host-specific
# split paths are excluded. The split hashes and original generator provenance
# are included, so changing descriptive metadata cannot authorize a new freeze.
_ARCHIVED_MANIFESTS = {
    "274834a677b3fcbffda1c2ddfd9efd683ada6847b484c6cdb4cd4f4694656b8e",  # synthetic-v1
    "ae2122de015f8fb108eeb135b34da6dedadf254c9d45c25678dfa804556dbad6",  # fresh-holdout-v1
    "2b26bec7b7c5c4c0f74eeb41f57d233c42c0f42dcf8a8da417e708c02e8a77ae",  # research-suite-v1
    "e46eff5a06b6d0087901e311123ab38200c848a11767b87d1a20485e952deba6",  # R2 rebuilt with the later generator at a0ae862
    "11c77c97841cce9580e698394377d5c2f63a0791309efdd0e76209d6b457df7a",  # remediation-suite-v1
    "49a8a2e34c40df10eb3f3e54bd1e949f0d1d94a7cb6ce44e817f73b7c1fa045a",  # retry-suite-v1
    "7c3dd6be8ab46b201c89e80c7ad7159930214b422932981f3a2bbc13cc30b5cf",  # prompt-suite-v1
}
_ARCHIVED_STATUS = "automatic_only_pending_human_review"


def _archived_task(task):
    # Keep JSON key order: split digests cover the original serialized bytes.
    archived = {}
    for key, value in task.items():
        if key == "validation_method":
            archived["review_status"] = _ARCHIVED_STATUS
        else:
            archived[key] = value
    return archived


def encode_split(rows, manifest):
    if manifest.get("review_status") == _ARCHIVED_STATUS:
        rows = map(_archived_task, rows)
    return "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in rows).encode()


def _publish(path, content):
    """Publish complete bytes once, allowing a concurrent identical build."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(content)
        temp.flush()
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Conflicting concurrent dataset build: {path}")


def freeze_dataset(root, manifest_path, splits, report):
    root, manifest_path = Path(root).expanduser(), Path(manifest_path)
    original = manifest_path.read_bytes() if manifest_path.exists() else None
    existing = json.loads(original) if original is not None else {}
    version = report["version"]
    if existing.get("review_status") == _ARCHIVED_STATUS:
        metadata = dict(existing, files={split: {"sha256": item["sha256"]}
                                         for split, item in existing["files"].items()})
        encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if existing["version"] != version or hashlib.sha256(encoded).hexdigest() not in _ARCHIVED_MANIFESTS:
            raise ValueError(f"Unrecognized frozen manifest: {manifest_path}")
        report = existing.copy()

    files, pending = {}, {}
    for split, rows in splits.items():
        path = root / "data" / version / (split + ".jsonl")
        content = encode_split(rows, report)
        digest = hashlib.sha256(content).hexdigest()
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f"Refusing to replace frozen dataset: {path}")
        else:
            pending[path] = content
        files[split] = {"path": str(path), "sha256": digest}
    report["files"] = files
    expected = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
    if original is not None and original != expected:
        raise ValueError(f"Refusing to replace frozen manifest: {manifest_path}")

    for path, content in pending.items():
        _publish(path, content)
    if original is None:
        _publish(manifest_path, expected)
    return report
