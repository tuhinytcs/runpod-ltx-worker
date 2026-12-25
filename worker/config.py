import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkerConfig:
    model_dir: Path
    detailing_lora_path: Path
    offload_mode: str
    s3_bucket: str
    s3_access_key_id: str
    s3_secret_access_key: str
    s3_endpoint_url: str | None
    s3_presign_endpoint_url: str | None
    s3_region: str
    s3_key_prefix: str
    s3_url_expiry_seconds: int

    @classmethod
    def from_env(cls) -> "WorkerConfig":
        model_dir = Path(os.environ.get("LTX_MODEL_DIR", "/runpod-volume/models/ltx-2.5"))
        detailing_lora = Path(os.environ.get(
            "LTX_DETAILING_LORA_PATH",
            str(model_dir / "loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"),
        ))
        offload_mode = os.environ.get("LTX_OFFLOAD_MODE", "none").lower()
        if offload_mode not in {"none", "cpu", "disk"}:
            raise ValueError("LTX_OFFLOAD_MODE must be one of: none, cpu, disk.")

        expiry_value = os.environ.get("S3_URL_EXPIRY_SECONDS", "86400")
        try:
            expiry = int(expiry_value)
        except ValueError as error:
            raise ValueError("S3_URL_EXPIRY_SECONDS must be an integer.") from error
        if not 1 <= expiry <= 604800:
            raise ValueError("S3_URL_EXPIRY_SECONDS must be between 1 and 604800.")

        return cls(
            model_dir=model_dir,
            detailing_lora_path=detailing_lora,
            offload_mode=offload_mode,
            s3_bucket=os.environ.get("S3_BUCKET", ""),
            s3_access_key_id=os.environ.get("S3_ACCESS_KEY_ID", ""),
            s3_secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY", ""),
            s3_endpoint_url=os.environ.get("S3_ENDPOINT_URL") or None,
            s3_presign_endpoint_url=os.environ.get("S3_PRESIGN_ENDPOINT_URL") or None,
            s3_region=os.environ.get("S3_REGION", "us-east-1"),
            s3_key_prefix=os.environ.get("S3_KEY_PREFIX", "videos").strip("/"),
            s3_url_expiry_seconds=expiry,
        )

    def validate_storage(self) -> None:
        missing = [
            name for name, value in (
                ("S3_BUCKET", self.s3_bucket),
                ("S3_ACCESS_KEY_ID", self.s3_access_key_id),
                ("S3_SECRET_ACCESS_KEY", self.s3_secret_access_key),
            ) if not value
        ]
        if missing:
            raise ValueError(f"Missing required object-storage configuration: {', '.join(missing)}.")
