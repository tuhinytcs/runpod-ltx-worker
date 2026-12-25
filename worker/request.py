import base64
import binascii
from dataclasses import dataclass
from typing import Any


MAX_REFERENCE_IMAGE_BYTES = 7_000_000
MODELS = {"ltx-2-5-fast", "ltx-2-5-pro"}
RESOLUTIONS = {"720p", "1080p", "1440p", "4k"}
FRAME_RATES = {24, 25, 48, 50}
DIMENSIONS = {
    "720p": (1280, 704),
    "1080p": (1920, 1088),
    "1440p": (2560, 1408),
    "4k": (3840, 2176),
}
IMAGE_SIGNATURES = {
    "image/png": b"\x89PNG\r\n\x1a\n",
    "image/jpeg": b"\xff\xd8\xff",
}


@dataclass(frozen=True)
class ReferenceImage:
    mime_type: str
    data: bytes

    @property
    def suffix(self) -> str:
        return ".png" if self.mime_type == "image/png" else ".jpg"


@dataclass(frozen=True)
class GenerationRequest:
    task: str
    model: str
    prompt: str
    duration: int
    resolution: str
    aspect_ratio: str
    fps: int
    generate_audio: bool
    image: ReferenceImage | None

    @classmethod
    def from_payload(cls, payload: Any) -> "GenerationRequest":
        if not isinstance(payload, dict):
            raise ValueError("Runpod input must be a JSON object.")
        task = payload.get("task")
        model = payload.get("model")
        prompt = payload.get("prompt")
        duration = payload.get("duration")
        resolution = payload.get("resolution")
        aspect_ratio = payload.get("aspect_ratio")
        fps = payload.get("fps")
        generate_audio = payload.get("generate_audio")

        if not isinstance(task, str) or task not in {"text_to_video", "image_to_video"}:
            raise ValueError("task must be text_to_video or image_to_video.")
        if not isinstance(model, str) or model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(sorted(MODELS))}.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        if len(prompt) > 20_000:
            raise ValueError("prompt must not exceed 20000 characters.")
        if isinstance(duration, bool) or not isinstance(duration, int):
            raise ValueError("duration must be an integer number of seconds.")
        if not isinstance(resolution, str) or resolution not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {', '.join(sorted(RESOLUTIONS))}.")
        if not isinstance(aspect_ratio, str) or aspect_ratio not in {"9:16", "16:9"}:
            raise ValueError("aspect_ratio must be 9:16 or 16:9.")
        if isinstance(fps, bool) or not isinstance(fps, int) or fps not in FRAME_RATES:
            raise ValueError(f"fps must be one of {', '.join(str(rate) for rate in sorted(FRAME_RATES))}.")
        if not isinstance(generate_audio, bool):
            raise ValueError("generate_audio must be a boolean.")

        image_value = payload.get("image")
        image = cls._parse_image(image_value) if image_value is not None else None
        if task == "image_to_video" and image is None:
            raise ValueError("image_to_video requires an image object.")
        if task == "text_to_video" and image is not None:
            raise ValueError("text_to_video must not include an image object.")

        request = cls(
            task=task,
            model=model,
            prompt=prompt.strip(),
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            fps=fps,
            generate_audio=generate_audio,
            image=image,
        )
        request.validate_duration()
        return request

    @staticmethod
    def _parse_image(value: Any) -> ReferenceImage:
        if not isinstance(value, dict):
            raise ValueError("image must be an object containing mime_type and data.")
        mime_type = value.get("mime_type")
        if not isinstance(mime_type, str) or mime_type not in IMAGE_SIGNATURES:
            raise ValueError("image mime_type must be image/png or image/jpeg.")
        encoded = value.get("data")
        if not isinstance(encoded, str):
            raise ValueError("image data must be a base64-encoded string.")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("image data is not valid base64.") from error
        if not image_bytes or len(image_bytes) > MAX_REFERENCE_IMAGE_BYTES:
            raise ValueError("reference image must be between 1 byte and 7 MB.")
        if not image_bytes.startswith(IMAGE_SIGNATURES[mime_type]):
            raise ValueError("image bytes do not match the declared mime_type.")
        return ReferenceImage(mime_type=mime_type, data=image_bytes)

    def validate_duration(self) -> None:
        if self.model == "ltx-2-5-fast":
            supports_long_duration = (
                self.resolution in {"720p", "1080p"} and self.fps in {24, 25}
            )
        else:
            supports_long_duration = False
        allowed = set(range(6, 21, 2)) if supports_long_duration else {6, 8, 10}
        if self.duration not in allowed:
            raise ValueError(
                f"duration must be one of {', '.join(str(value) for value in sorted(allowed))} "
                f"for {self.model} at {self.resolution}/{self.fps}fps."
            )

    @property
    def width_height(self) -> tuple[int, int]:
        width, height = DIMENSIONS[self.resolution]
        if self.aspect_ratio == "9:16":
            return height, width
        return width, height

    @property
    def num_frames(self) -> int:
        temporal_steps = round(self.duration * self.fps / 8)
        return temporal_steps * 8 + 1
