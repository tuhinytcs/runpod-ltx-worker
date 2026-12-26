import gc
import logging
import secrets
import subprocess
from pathlib import Path
from threading import Lock
from typing import Protocol

from worker.config import WorkerConfig
from worker.request import GenerationRequest

logger = logging.getLogger(__name__)


class VideoEngine(Protocol):
    def generate(self, request: GenerationRequest, output_path: Path) -> None:
        """Generate a video MP4 at the requested path."""


class LTXVideoEngine:
    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._active_model: str | None = None
        self._pipeline = None
        self._lock = Lock()

    def generate(self, request: GenerationRequest, output_path: Path) -> None:
        with self._lock:
            pipeline = self._get_pipeline(request.model)
            image_path = self._write_reference_image(request, output_path.parent)
            try:
                result = self._run_pipeline(pipeline, request, image_path)
                self._encode_video(result, request, output_path)
            finally:
                if image_path is not None:
                    image_path.unlink(missing_ok=True)
            if not request.generate_audio:
                self._strip_audio(output_path)
            self._validate_mp4(output_path)

    def _get_pipeline(self, model: str):
        if self._active_model == model and self._pipeline is not None:
            return self._pipeline
        if self._pipeline is not None:
            self._pipeline = None
            self._active_model = None
            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._validate_model_files(model)
        self._pipeline = self._create_pipeline(model)
        logger.info("Loaded LTX pipeline model=%s from %s", model, self.config.model_dir)
        self._active_model = model
        return self._pipeline

    def _validate_model_files(self, model: str) -> None:
        required_files = (
            self.config.model_dir / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
            self.config.model_dir / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
            self.config.model_dir / "vae/ltx-2.5-video-vae-bf16.safetensors",
            self.config.model_dir / "vae/ltx-2.5-audio-vae-bf16.safetensors",
            self.config.model_dir / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        )
        if model == "ltx-2-5-pro":
            required_files += (self.config.detailing_lora_path,)
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing LTX model files: " + ", ".join(missing)
                + ". Mount the model volume and follow the repository README.",
            )
        logger.info(
            "Validated %d required LTX model files for model=%s under %s",
            len(required_files),
            model,
            self.config.model_dir,
        )

    def _create_pipeline(self, model: str):
        from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy
        from ltx_pipelines.dfr_pipeline import DFRPipeline
        from ltx_pipelines.distilled import DistilledPipeline
        from ltx_pipelines.utils.model_paths import ModelPaths
        from ltx_pipelines.utils.types import OffloadMode

        transformer_path = str(
            self.config.model_dir / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        )
        model_paths = ModelPaths.from_split(
            transformer_path=transformer_path,
            text_encoder_path=str(
                self.config.model_dir / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
            ),
            video_vae_path=str(self.config.model_dir / "vae/ltx-2.5-video-vae-bf16.safetensors"),
            audio_vae_path=str(self.config.model_dir / "vae/ltx-2.5-audio-vae-bf16.safetensors"),
        )
        offload_mode = OffloadMode(self.config.offload_mode)
        spatial_upsampler_path = str(
            self.config.model_dir
            / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        )
        quantization = build_fp8_cast_policy(transformer_path)
        if model == "ltx-2-5-fast":
            return DistilledPipeline(
                model_paths=model_paths,
                spatial_upsampler_path=spatial_upsampler_path,
                loras=[],
                quantization=quantization,
                offload_mode=offload_mode,
            )

        detailing_lora = LoraPathStrengthAndSDOps(
            str(self.config.detailing_lora_path),
            0.5,
            LTXV_LORA_COMFY_RENAMING_MAP,
        )
        return DFRPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=spatial_upsampler_path,
            loras=[],
            detailing_lora=[detailing_lora],
            quantization=quantization,
            offload_mode=offload_mode,
        )

    @staticmethod
    def _write_reference_image(request: GenerationRequest, directory: Path) -> Path | None:
        if request.image is None:
            return None
        path = directory / f"reference{request.image.suffix}"
        path.write_bytes(request.image.data)
        return path

    @staticmethod
    def _run_pipeline(pipeline, request: GenerationRequest, image_path: Path | None):
        import torch
        from ltx_pipelines.utils.types import ImageConditioningInput

        images = (
            [ImageConditioningInput.replace(str(image_path), frame_idx=0, strength=1.0)]
            if image_path is not None else []
        )
        width, height = request.width_height
        with torch.inference_mode():
            return pipeline(
                prompt=request.prompt,
                seed=secrets.randbelow(2**31 - 1),
                height=height,
                width=width,
                frame_rate=float(request.fps),
                images=images,
                num_frames=request.num_frames,
            )

    @staticmethod
    def _encode_video(result, request: GenerationRequest, output_path: Path) -> None:
        from ltx_core.model.video_vae import get_video_chunks_number
        from ltx_pipelines.utils.media_io import encode_video

        encode_video(
            video=result.video,
            fps=request.fps,
            audio=result.audio if request.generate_audio else None,
            output_path=str(output_path),
            video_chunks_number=get_video_chunks_number(result.num_frames, result.tiling_config),
        )

    @staticmethod
    def _strip_audio(video_path: Path) -> None:
        silent_path = video_path.with_name(f"{video_path.stem}.silent.mp4")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(video_path), "-map", "0:v:0", "-c:v", "copy",
                    "-an", "-movflags", "+faststart", str(silent_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            silent_path.replace(video_path)
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() if error.stderr else "no ffmpeg error output"
            raise RuntimeError(f"Unable to remove audio from generated MP4: {detail}") from error
        finally:
            silent_path.unlink(missing_ok=True)

    @staticmethod
    def _validate_mp4(video_path: Path) -> None:
        if not video_path.is_file():
            raise RuntimeError("LTX pipeline did not create an MP4 output.")
        with video_path.open("rb") as video_file:
            header = video_file.read(12)
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise RuntimeError("LTX pipeline output is not a valid MP4 file.")
