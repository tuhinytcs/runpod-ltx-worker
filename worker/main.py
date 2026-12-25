import logging

import runpod

from worker.config import WorkerConfig
from worker.handler import LTXWorker

logging.basicConfig(level=logging.INFO)
config = WorkerConfig.from_env()
logging.getLogger(__name__).info(
    "Using LTX model directory %s (present=%s)",
    config.model_dir,
    config.model_dir.is_dir(),
)
worker = LTXWorker(config)

runpod.serverless.start({"handler": worker.handle})
