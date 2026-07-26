"""Small local/GCS I/O helpers used by every pipeline stage."""

from __future__ import annotations

import io
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def is_gcs(uri: str) -> bool:
    return uri.startswith("gs://")


def _gcs_parts(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "gs" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"Expected gs://bucket/object URI, got {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def read_bytes(uri: str) -> bytes:
    if is_gcs(uri):
        from google.cloud import storage

        bucket, blob = _gcs_parts(uri)
        return storage.Client().bucket(bucket).blob(blob).download_as_bytes()
    return Path(uri).read_bytes()


def write_bytes(uri: str, payload: bytes, content_type: str | None = None) -> None:
    if is_gcs(uri):
        from google.cloud import storage

        bucket, blob = _gcs_parts(uri)
        storage.Client().bucket(bucket).blob(blob).upload_from_string(
            payload, content_type=content_type
        )
        return
    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement prevents half-written activation shards after preemption.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(payload)
        tmp_name = handle.name
    os.replace(tmp_name, path)


def read_json(uri: str) -> Any:
    return json.loads(read_bytes(uri))


def write_json(uri: str, value: Any) -> None:
    write_bytes(
        uri,
        (json.dumps(value, indent=2, sort_keys=True) + "\n").encode(),
        "application/json",
    )


def read_jsonl(uri: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(read_bytes(uri).decode().splitlines(), start=1):
        if not raw.strip():
            continue
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise TypeError(f"{uri}:{line_number}: each JSONL row must be an object")
        rows.append(value)
    return rows


def write_jsonl(uri: str, rows: Iterable[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    write_bytes(uri, payload, "application/x-ndjson")


def join_uri(base: str, *parts: str) -> str:
    clean = [part.strip("/") for part in parts if part]
    if is_gcs(base):
        return base.rstrip("/") + "/" + "/".join(clean)
    return str(Path(base, *clean))


def exists(uri: str) -> bool:
    if is_gcs(uri):
        from google.cloud import storage

        bucket, blob = _gcs_parts(uri)
        return storage.Client().bucket(bucket).blob(blob).exists()
    return Path(uri).exists()


def upload_directory(local_directory: str, destination_uri: str) -> list[str]:
    """Recursively upload a directory, returning the written object URIs."""
    root = Path(local_directory)
    if not root.is_dir():
        raise ValueError(f"Expected a directory, got {local_directory!r}")
    written: list[str] = []
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        uri = join_uri(destination_uri, path.relative_to(root).as_posix())
        write_bytes(uri, path.read_bytes())
        written.append(uri)
    return written


def download_directory(source_uri: str, local_directory: str) -> list[str]:
    """Recursively download a local or GCS directory."""
    destination = Path(local_directory)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if is_gcs(source_uri):
        from google.cloud import storage

        bucket_name, prefix = _gcs_parts(source_uri)
        prefix = prefix.rstrip("/") + "/"
        client = storage.Client()
        for blob in client.list_blobs(bucket_name, prefix=prefix):
            if blob.name.endswith("/"):
                continue
            relative = blob.name[len(prefix) :]
            local_path = destination / relative
            local_path.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(local_path)
            written.append(str(local_path))
        if not written:
            raise FileNotFoundError(f"No objects found below {source_uri}")
        return written
    source = Path(source_uri)
    if not source.is_dir():
        raise FileNotFoundError(source_uri)
    for path in sorted(value for value in source.rglob("*") if value.is_file()):
        local_path = destination / path.relative_to(source)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(path.read_bytes())
        written.append(str(local_path))
    return written


def npz_bytes(**arrays: Any) -> bytes:
    import numpy as np

    handle = io.BytesIO()
    np.savez_compressed(handle, **arrays)
    return handle.getvalue()


def read_npz(uri: str) -> dict[str, Any]:
    import numpy as np

    with np.load(io.BytesIO(read_bytes(uri)), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
