import base64

import pytest

from worker.request import GenerationRequest


def payload(**overrides):
    value = {
        "task": "text_to_video",
        "model": "ltx-2-5-fast",
        "prompt": "A moving landscape",
        "duration": 10,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "fps": 24,
        "generate_audio": True,
    }
    value.update(overrides)
    return value


def test_request_dimensions_and_causal_frame_count():
    landscape = GenerationRequest.from_payload(payload())
    portrait = GenerationRequest.from_payload(payload(aspect_ratio="9:16"))

    assert landscape.width_height == (1280, 704)
    assert portrait.width_height == (704, 1280)
    assert landscape.num_frames == 241
    assert (landscape.num_frames - 1) % 8 == 0


def test_duration_matrix_matches_application_settings():
    assert GenerationRequest.from_payload(payload(duration=20)).duration == 20
    for options in (
        {"resolution": "1440p", "duration": 12},
        {"fps": 48, "duration": 12},
        {"model": "ltx-2-5-pro", "duration": 12},
    ):
        with pytest.raises(ValueError, match="duration must be one of"):
            GenerationRequest.from_payload(payload(**options))


@pytest.mark.parametrize(
    "overrides",
    [
        {"task": "image_to_video"},
        {"model": "unsupported"},
        {"task": []},
        {"model": []},
        {"duration": True},
        {"fps": 30},
        {"resolution": []},
        {"aspect_ratio": []},
        {"aspect_ratio": "1:1"},
        {"generate_audio": "false"},
    ],
)
def test_invalid_request_values_are_rejected(overrides):
    with pytest.raises(ValueError):
        GenerationRequest.from_payload(payload(**overrides))


def test_image_conditioning_validates_mime_bytes_and_task():
    image_data = b"\x89PNG\r\n\x1a\n" + b"png bytes"
    request = GenerationRequest.from_payload(payload(
        task="image_to_video",
        image={"mime_type": "image/png", "data": base64.b64encode(image_data).decode("ascii")},
    ))

    assert request.image is not None
    assert request.image.data == image_data
    assert request.image.suffix == ".png"

    with pytest.raises(ValueError, match="do not match"):
        GenerationRequest.from_payload(payload(
            task="image_to_video",
            image={"mime_type": "image/jpeg", "data": base64.b64encode(image_data).decode("ascii")},
        ))
