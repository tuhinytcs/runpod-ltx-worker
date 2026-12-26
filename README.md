# runpod-ltx-worker

Custom Runpod Serverless worker for the Lightricks LTX-2.5 Python pipelines.
This project does not use ComfyUI or workflow JSON files.

The handler accepts the payload produced by `yt-studio`'s Runpod LTX adapter:

```json
{
  "task": "text_to_video",
  "model": "ltx-2-5-fast",
  "prompt": "A slow tracking shot through a sunlit forest.",
  "duration": 10,
  "resolution": "720p",
  "aspect_ratio": "16:9",
  "fps": 24,
  "generate_audio": true
}
```

Image-to-video requests add an `image` object with `mime_type` and base64-encoded
`data`. Successful jobs return `output.video_url`, an HTTPS presigned URL to an
MP4 in configured S3-compatible storage.

## Model behavior

* `ltx-2-5-fast` uses Lightricks' `DistilledPipeline`.
* `ltx-2-5-pro` uses Lightricks' `DFRPipeline` and requires its detailing IC-LoRA
  checkpoint.
* Both pipeline modes run the model's audio path. When `generate_audio` is
  false, the handler omits the generated audio from the MP4. The current
  upstream pipelines do not expose a video-only inference switch.
* LTX requires frame counts on an `8k + 1` temporal grid. The worker selects the
  nearest valid count for the requested duration and FPS.
* Requested resolution labels map to model-compatible dimensions divisible by
  64: 720p=`1280x704`, 1080p=`1920x1088`, 1440p=`2560x1408`, and
  4k=`3840x2176`. Portrait requests swap width and height.

The model files are not baked into the image. Mount a Runpod Network Volume at
`/runpod-volume` (or configure `LTX_MODEL_DIR`) and populate this layout:

```text
models/ltx-2.5/
├── diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors
├── text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
├── vae/ltx-2.5-video-vae-bf16.safetensors
├── vae/ltx-2.5-audio-vae-bf16.safetensors
├── latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
└── loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors
```

The first five files are required for fast mode; the detailing LoRA is required
for pro mode. The weights total roughly 66 GiB before adding the detailing LoRA.
Accept the LTX-2.5 model and LoRA license terms before downloading their weights.
Check that the mounted volume has at least 70 GiB free for the fast-model files,
plus extra room for the Hugging Face cache, the optional pro LoRA, and outputs.
The main transformer checkpoint alone is about 42 GB. If a download reports
`Disk quota exceeded`, expand the volume or free space before retrying.
For a loader Pod with the network volume mounted at `/workspace`, install the
Hugging Face CLI if `hf` is not already available, then download the files to
the mounted volume (not into the image). Adjust `VOLUME_ROOT` if the Pod uses a
different mount path. Mount the same volume at `/runpod-volume` in the worker.
Set a Hugging Face read token as the loader Pod's `HF_TOKEN` secret/environment
variable before running the downloads. The `hf` CLI reads `HF_TOKEN`
automatically ([Hugging Face docs](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)),
so interactive `hf auth login` is not needed. The commands below check that the
token is set and export it for `hf`. This also avoids saving the token under
`HF_HOME` on the persistent network volume.

```bash
df -h /workspace
python3 -m venv /tmp/hf-cli
/tmp/hf-cli/bin/python -m pip install --upgrade huggingface_hub
export PATH="/tmp/hf-cli/bin:$PATH"
: "${HF_TOKEN:?Set HF_TOKEN as a secret/environment variable on the loader Pod}"
export HF_TOKEN
export VOLUME_ROOT=/workspace
export HF_HOME="$VOLUME_ROOT/hf"
export MODEL_DIR="$VOLUME_ROOT/models/ltx-2.5"
mkdir -p "$MODEL_DIR/loras"

hf download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  --local-dir "$MODEL_DIR"
hf download Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler \
  ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors \
  --local-dir "$MODEL_DIR/loras"
```

## Configuration

Configure these environment variables on the Runpod worker template:

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `LTX_MODEL_DIR` | No | `/runpod-volume/models/ltx-2.5` | Root directory for model files |
| `HF_HOME` | No | `/runpod-volume/hf` | Hugging Face cache directory on the mounted volume |
| `LTX_DETAILING_LORA_PATH` | Pro only | `<model-dir>/loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors` | DFR detailing LoRA |
| `LTX_OFFLOAD_MODE` | No | `none` | `none`, `cpu`, or `disk` weight offload |
| `S3_BUCKET` | Yes | — | Bucket to store generated MP4s |
| `S3_ACCESS_KEY_ID` | Yes | — | S3 access key |
| `S3_SECRET_ACCESS_KEY` | Yes | — | S3 secret key |
| `S3_ENDPOINT_URL` | No | AWS default | S3-compatible endpoint used for uploads |
| `S3_PRESIGN_ENDPOINT_URL` | No | `S3_ENDPOINT_URL` | Public endpoint used to create downloadable URLs |
| `S3_REGION` | No | `us-east-1` | S3 region |
| `S3_KEY_PREFIX` | No | `videos` | Object key prefix |
| `S3_URL_EXPIRY_SECONDS` | No | `86400` | Presigned URL lifetime (maximum 7 days) |

Keep storage credentials in Runpod secrets, not in the Docker image. The
presigning endpoint must be reachable by the application that downloads the
video. Configure bucket CORS only if a browser downloads the URL directly.

Runpod's S3-compatible API accesses network volumes; its bucket name is the
network volume ID, not the S3 API key. However, Runpod currently does not support
presigned URLs, which this worker needs to return downloadable `video_url`
values. Use an object-storage provider that supports presigned GET URLs (such as
AWS S3 or Cloudflare R2) for generated videos. See
[Runpod's S3 API compatibility notes](https://docs.runpod.io/storage/s3-api#s3-api-compatibility-reference).

`ltx-2-5-fast` accepts 6–20 second durations only at 720p/1080p and 24/25 FPS;
all other fast configurations, and all pro configurations, accept 6, 8, or 10
seconds. The worker rejects requests outside the application contract.

## Build and local tests

The image pins the LTX-2 repository revision and installs its official Python
pipeline package. Build on a machine with Docker BuildKit:

```bash
docker build -t runpod-ltx-worker:local .
```

The build downloads Python dependencies but not the large model weights.
Mount the weights and configure S3 credentials before running a real inference.

Run unit tests without downloading model weights:

```bash
python -m pip install -e '.[test]'
pytest
```

Test the Google Cloud Storage S3-compatible connection locally using the
`S3_*` variables above. For GCS, the transfer script defaults to
`https://storage.googleapis.com` and signing region `auto`:

```bash
python scripts/gcs_s3_transfer.py roundtrip /path/to/small-test-file \
  --download-to /tmp/gcs-roundtrip-copy
```

The round-trip uploads to a unique key below `S3_KEY_PREFIX/smoke-tests/`,
downloads it, and compares SHA-256 hashes. It leaves the uploaded test object
in the bucket; remove it manually if no longer needed. Both the script and
worker use a single `PutObject` request for files up to 5 GB instead of boto3's
multipart `UploadPart` path. For Google Cloud Storage, the worker also disables
optional botocore checksums (`request_checksum_calculation=when_required`,
`response_checksum_validation=when_required`).
The script uses HMAC credentials and does not use `S3_PRESIGN_ENDPOINT_URL`.

For an end-to-end local handler test, use Runpod's local API mode with a GPU,
mounted model files, and S3 configuration:

```bash
docker run --rm --gpus all --env-file worker.env \
  -v /path/to/models:/runpod-volume/models \
  -v /path/to/hf-cache:/runpod-volume/hf \
  -p 8000:8000 runpod-ltx-worker:local \
  --rp_serve_api --rp_api_host 0.0.0.0
```

Then POST a test input to `http://localhost:8000/runsync`. Do not put
`worker.env` or model weights in this repository.

## Runpod deployment notes

Deploy the built Linux/AMD64 image as a custom queue-based Serverless worker.
Start with one concurrent job per worker; these pipelines are GPU- and
memory-intensive. Set execution timeout based on GPU benchmarks, especially
for cold starts. Ensure the worker's GPU has enough VRAM for the selected
pipeline and resolution; no live GPU benchmark has been performed by this
repository's tests.

The base worker contract is compatible with `yt-studio`'s `/run` + `/status`
client and needs no client-side changes. Configure `VIDEO_PROVIDER=runpod_ltx`,
the endpoint ID, and API key in the application, and keep its LTX model options
within the worker's supported matrix.

## Upstream references

* [Lightricks LTX-2 repository](https://github.com/Lightricks/LTX-2)
* [LTX-2.5 model files](https://huggingface.co/Lightricks/LTX-2.5)
* [Runpod custom Serverless handlers](https://docs.runpod.io/serverless/workers/handler-functions)
