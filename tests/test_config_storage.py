from pathlib import Path

import pytest

from worker.config import WorkerConfig
from worker.storage import S3VideoStorage


def config(**overrides):
    values = {
        "model_dir": Path("/models/ltx-2.5"),
        "detailing_lora_path": Path("/models/detailing.safetensors"),
        "offload_mode": "none",
        "s3_bucket": "bucket",
        "s3_access_key_id": "access",
        "s3_secret_access_key": "secret",
        "s3_endpoint_url": "https://s3.internal",
        "s3_presign_endpoint_url": "https://storage.example",
        "s3_region": "us-east-1",
        "s3_key_prefix": "videos",
        "s3_url_expiry_seconds": 60,
    }
    values.update(overrides)
    return WorkerConfig(**values)


class FakeS3:
    def __init__(self):
        self.uploads = []
        self.presigns = []

    def put_object(self, **kwargs):
        self.uploads.append(kwargs)

    def generate_presigned_url(self, operation, *, Params, ExpiresIn):
        self.presigns.append((operation, Params, ExpiresIn))
        return "https://storage.example/video.mp4?signature=token"


def test_storage_uploads_mp4_and_returns_signed_https_url(tmp_path):
    s3 = FakeS3()
    video = tmp_path / "output.mp4"
    video.write_bytes(b"mp4")
    storage = S3VideoStorage(config(), s3_client=s3, presign_client=s3)

    url = storage.upload(video)

    assert url.startswith("https://")
    assert s3.uploads[0]["Bucket"] == "bucket"
    assert s3.uploads[0]["ContentLength"] == 3
    assert s3.uploads[0]["ContentType"] == "video/mp4"
    assert s3.uploads[0]["Body"].closed
    assert s3.presigns[0][0] == "get_object"
    assert s3.presigns[0][1]["Bucket"] == "bucket"
    assert s3.presigns[0][2] == 60


def test_gcs_clients_use_required_only_checksum_calculation():
    storage = S3VideoStorage(
        config(
            s3_endpoint_url="https://storage.googleapis.com",
            s3_presign_endpoint_url="https://storage.googleapis.com",
            s3_region="auto",
        ),
    )

    assert storage.s3_client.meta.config.request_checksum_calculation == "when_required"
    assert storage.s3_client.meta.config.response_checksum_validation == "when_required"
    assert storage.presign_client.meta.config.request_checksum_calculation == "when_required"
    assert storage.presign_client.meta.config.response_checksum_validation == "when_required"


@pytest.mark.parametrize("offload", ["none", "cpu", "disk"])
def test_worker_configuration_accepts_supported_offload_modes(monkeypatch, offload):
    monkeypatch.setenv("LTX_OFFLOAD_MODE", offload)
    monkeypatch.setenv("S3_BUCKET", "bucket")
    monkeypatch.setenv("S3_ACCESS_KEY_ID", "access")
    monkeypatch.setenv("S3_SECRET_ACCESS_KEY", "secret")

    assert WorkerConfig.from_env().offload_mode == offload


def test_invalid_worker_environment_is_reported(monkeypatch):
    monkeypatch.setenv("LTX_OFFLOAD_MODE", "invalid")
    with pytest.raises(ValueError, match="LTX_OFFLOAD_MODE"):
        WorkerConfig.from_env()

    monkeypatch.setenv("LTX_OFFLOAD_MODE", "none")
    monkeypatch.setenv("S3_URL_EXPIRY_SECONDS", "604801")
    with pytest.raises(ValueError, match="between 1 and 604800"):
        WorkerConfig.from_env()
