import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import gcs_s3_transfer


class FakeS3Client:
    def __init__(self):
        self.objects = {}
        self.upload_lengths = []

    def put_object(self, *, Bucket, Key, Body, ContentLength, **kwargs):
        self.objects[(Bucket, Key)] = Body.read()
        self.upload_lengths.append(ContentLength)

    def download_file(self, bucket, key, filename):
        Path(filename).write_bytes(self.objects[(bucket, key)])


class GcsS3TransferTests(unittest.TestCase):
    def test_gcs_configuration_defaults_and_required_hmac_credentials(self):
        environment = {
            "S3_BUCKET": "test-bucket",
            "S3_ACCESS_KEY_ID": "test-access",
            "S3_SECRET_ACCESS_KEY": "test-secret",
        }
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(
                gcs_s3_transfer._required_environment(),
                (
                    "test-bucket",
                    "test-access",
                    "test-secret",
                    "https://storage.googleapis.com",
                    "auto",
                ),
            )

    def test_roundtrip_uploads_downloads_and_verifies_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            destination = root / "downloaded.bin"
            source.write_bytes(b"local GCS transfer smoke test")
            client = FakeS3Client()
            args = argparse.Namespace(
                command="roundtrip",
                source=source,
                download_to=destination,
                key=None,
            )
            with (
                patch.object(gcs_s3_transfer, "_create_client", return_value=("test-bucket", client)),
                patch.dict(os.environ, {"S3_KEY_PREFIX": "videos"}, clear=True),
            ):
                gcs_s3_transfer._run(args)

            self.assertEqual(destination.read_bytes(), source.read_bytes())
            self.assertEqual(len(client.objects), 1)
            self.assertEqual(client.upload_lengths, [len(source.read_bytes())])
            bucket, key = next(iter(client.objects))
            self.assertEqual(bucket, "test-bucket")
            self.assertTrue(key.startswith("videos/smoke-tests/"))
