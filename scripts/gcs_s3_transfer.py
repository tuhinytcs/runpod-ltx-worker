#!/usr/bin/env python3
"""Upload, download, or round-trip files through the worker's GCS/S3 settings."""

from __future__ import annotations

import argparse
import hashlib
import mimetypes
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

DEFAULT_ENDPOINT_URL = "https://storage.googleapis.com"
DEFAULT_REGION = "auto"
MAX_SINGLE_PUT_BYTES = 5_000_000_000


def _required_environment() -> tuple[str, str, str, str, str]:
    values = {
        "S3_BUCKET": os.environ.get("S3_BUCKET", "").strip(),
        "S3_ACCESS_KEY_ID": os.environ.get("S3_ACCESS_KEY_ID", "").strip(),
        "S3_SECRET_ACCESS_KEY": os.environ.get("S3_SECRET_ACCESS_KEY", "").strip(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}.")

    endpoint_url = os.environ.get("S3_ENDPOINT_URL", DEFAULT_ENDPOINT_URL).strip()
    region = os.environ.get("S3_REGION", DEFAULT_REGION).strip()
    if not endpoint_url.startswith("https://"):
        raise ValueError("S3_ENDPOINT_URL must use HTTPS.")
    if not region:
        raise ValueError("S3_REGION must not be empty.")

    return (
        values["S3_BUCKET"],
        values["S3_ACCESS_KEY_ID"],
        values["S3_SECRET_ACCESS_KEY"],
        endpoint_url,
        region,
    )


def _create_client():
    bucket, access_key, secret_key, endpoint_url, region = _required_environment()
    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise RuntimeError("Install the worker dependencies first (python -m pip install -e .).") from error

    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        config=Config(
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    return bucket, client


def _validate_key(key: str) -> str:
    normalized = key.strip()
    if not normalized or normalized.startswith("/"):
        raise ValueError("Object key must be non-empty and must not start with '/'.")
    return normalized


def _default_key(source: Path, *, smoke_test: bool = False) -> str:
    prefix = os.environ.get("S3_KEY_PREFIX", "videos").strip("/")
    parts = [prefix] if prefix else []
    if smoke_test:
        parts.extend(("smoke-tests", uuid4().hex))
    parts.append(source.name)
    return "/".join(parts)


def _download(client: Any, bucket: str, key: str, destination: Path) -> None:
    destination = destination.expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f"{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        client.download_file(bucket, key, str(temporary))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _upload(client: Any, bucket: str, source: Path, key: str) -> None:
    size = source.stat().st_size
    if size > MAX_SINGLE_PUT_BYTES:
        raise ValueError(
        f"File is {size} bytes; the S3 single-request upload limit is {MAX_SINGLE_PUT_BYTES} bytes."
        )
    content_type, _ = mimetypes.guess_type(source.name)
    extra_args = {"ContentType": content_type} if content_type else {}
    with source.open("rb") as file_handle:
        client.put_object(
        Bucket=bucket,
        Key=key,
        Body=file_handle,
        ContentLength=size,
        **extra_args,
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    upload = commands.add_parser("upload", help="Upload a local file.")
    upload.add_argument("source", type=Path)
    upload.add_argument("--key", help="Exact object key (default: S3_KEY_PREFIX/source filename).")

    download = commands.add_parser("download", help="Download an object to a local file.")
    download.add_argument("key")
    download.add_argument("destination", type=Path)

    roundtrip = commands.add_parser("roundtrip", help="Upload, download, and compare SHA-256 hashes.")
    roundtrip.add_argument("source", type=Path)
    roundtrip.add_argument("--download-to", required=True, type=Path)
    roundtrip.add_argument("--key", help="Exact object key (default: a unique S3_KEY_PREFIX/smoke-tests key).")
    return parser


def _run(args: argparse.Namespace) -> None:
    bucket, client = _create_client()

    if args.command == "upload":
        source = args.source.expanduser()
        if not source.is_file():
            raise ValueError(f"Source file does not exist: {source}")
        key = _validate_key(args.key) if args.key else _default_key(source)
        _upload(client, bucket, source, key)
        print(f"Uploaded gs://{bucket}/{key}")
        return

    if args.command == "download":
        key = _validate_key(args.key)
        destination = args.destination.expanduser()
        _download(client, bucket, key, destination)
        print(f"Downloaded gs://{bucket}/{key} to {destination}")
        return

    source = args.source.expanduser()
    if not source.is_file():
        raise ValueError(f"Source file does not exist: {source}")
    key = _validate_key(args.key) if args.key else _default_key(source, smoke_test=True)
    destination = args.download_to.expanduser()
    _upload(client, bucket, source, key)
    _download(client, bucket, key, destination)
    if _sha256(source) != _sha256(destination):
        raise RuntimeError(f"Round-trip SHA-256 mismatch for gs://{bucket}/{key}.")
    print(f"Round-trip verified: gs://{bucket}/{key} -> {destination}")


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        _run(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
