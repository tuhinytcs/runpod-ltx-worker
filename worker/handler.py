import logging
import tempfile
from pathlib import Path
from typing import Any

from worker.config import WorkerConfig
from worker.engine import LTXVideoEngine, VideoEngine
from worker.request import GenerationRequest
from worker.storage import S3VideoStorage

logger = logging.getLogger(__name__)


class LTXWorker:
    def __init__(
        self,
        config: WorkerConfig,
        *,
        engine: VideoEngine | None = None,
        storage: S3VideoStorage | None = None,
        temporary_directory: Path | None = None,
    ) -> None:
        config.validate_storage()
        self.engine = engine or LTXVideoEngine(config)
        self.storage = storage or S3VideoStorage(config)
        self.temporary_directory = temporary_directory

    def handle(self, job: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(job, dict):
            raise ValueError("Runpod job must be a JSON object.")
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("Runpod job must contain a non-empty id.")
        request = GenerationRequest.from_payload(job.get("input"))
        logger.info("Starting LTX request job=%s model=%s task=%s", job_id, request.model, request.task)

        with tempfile.TemporaryDirectory(
            prefix="runpod-ltx-",
            dir=str(self.temporary_directory) if self.temporary_directory is not None else None,
        ) as temporary_directory:
            output_path = Path(temporary_directory) / "generated.mp4"
            self.engine.generate(request, output_path)
            video_url = self.storage.upload(output_path)

        logger.info("Finished LTX request job=%s model=%s", job_id, request.model)
        return {
            "video_url": video_url,
            "model": request.model,
            "duration": request.duration,
            "fps": request.fps,
            "resolution": request.resolution,
            "aspect_ratio": request.aspect_ratio,
        }
