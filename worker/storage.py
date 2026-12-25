from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from worker.config import WorkerConfig


class S3VideoStorage:
    def __init__(
        self, config: WorkerConfig, *, s3_client: Any | None = None, presign_client: Any | None = None,
    ) -> None:
        config.validate_storage()
        if s3_client is None or presign_client is None:
            import boto3

            def create_client(endpoint_url: str | None):
                return boto3.client(
                    "s3",
                    endpoint_url=endpoint_url,
                    aws_access_key_id=config.s3_access_key_id,
                    aws_secret_access_key=config.s3_secret_access_key,
                    region_name=config.s3_region,
                )

            s3_client = s3_client or create_client(config.s3_endpoint_url)
            presign_client = presign_client or create_client(
                config.s3_presign_endpoint_url or config.s3_endpoint_url,
            )
        self.config = config
        self.s3_client = s3_client
        self.presign_client = presign_client

    def upload(self, video_path: Path) -> str:
        object_key = f"{self.config.s3_key_prefix}/{uuid4().hex}.mp4"
        if not self.config.s3_key_prefix:
            object_key = f"{uuid4().hex}.mp4"
        self.s3_client.upload_file(
            str(video_path),
            self.config.s3_bucket,
            object_key,
            ExtraArgs={"ContentType": "video/mp4"},
        )
        url = self.presign_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.config.s3_bucket, "Key": object_key},
            ExpiresIn=self.config.s3_url_expiry_seconds,
        )
        parsed_url = urlsplit(url) if isinstance(url, str) else None
        if (
            parsed_url is None or parsed_url.scheme != "https" or not parsed_url.hostname
            or parsed_url.username or parsed_url.password
        ):
            raise RuntimeError("Object storage must generate an HTTPS download URL.")
        return url
