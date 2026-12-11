# ComfyUI TriTagger

TriTagger runs up to three FP32 image taggers and returns one comma-separated `STRING` of unique, lowercase appearance tags. Connect `Load Image → TriTagger → Preview as Text` to see the result. For an image batch, TriTagger processes the first image.

## Install

From the ComfyUI root, using the same Python interpreter as ComfyUI:

```sh
git clone https://github.com/gazai-io/ComfyUI-TriTagger.git custom_nodes/ComfyUI-TriTagger
python -m pip install -r custom_nodes/ComfyUI-TriTagger/requirements.txt
python -m pip install "onnxruntime-gpu>=1.21"
```

The GPU wheel also supports CPU mode. For a CPU-only installation, install `onnxruntime` in place of `onnxruntime-gpu`. Use one ONNX Runtime wheel in the environment. GPU mode requires the [CUDA and cuDNN versions for your wheel](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements). Restart ComfyUI after installation.

## Models

| Model and default threshold | Directory under `ComfyUI/models/taggers/` | Files |
| --- | --- | --- |
| [PixAI v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) · 0.17 | `pixai-tagger-v1.0/` | `official-fp32-1008.onnx`, `config.json` |
| [EVA02 2026 Canary](https://huggingface.co/Misaka41Z/wd-eva02-tagger-2026-canary-onnx-v2) · 0.6094 | `wd-eva02-tagger-2026-canary-onnx-v2/` | `model.onnx`, `selected_tags.csv` |
| [WD EVA02-L v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) · 0.35 | `wd-eva02-large-tagger-v3/` | `model.onnx`, `selected_tags.csv` |

TriTagger checks the configured `taggers` folders, with mounted Hugging Face snapshots after local folders and volumes. Missing files are fetched from the [Gazai model collection](https://huggingface.co/Gazai-ai/Gen-Image-Model-Collection) into the Hugging Face cache. Public downloads work without authentication. Set `HF_TOKEN` if authentication is needed. Files absent from the collection use the pinned upstream repositories when available. Only the enabled models are opened or downloaded. Sessions stay available for subsequent executions on the same device and GPU index until ComfyUI exits.

### Export PixAI once

Place the Round 7 PixAI ONNX and its matching official `config.json` in the directory above, or export it from the official safetensors checkpoint. Run the exporter in a Python environment with PyTorch and torchvision, from the ComfyUI root:

```sh
python -m pip install "transformers>=4.57.6" accelerate timm onnx huggingface_hub
python custom_nodes/ComfyUI-TriTagger/export_pixai.py models/taggers
```

The script writes a static 1×3×1008×1008 FP32 ONNX. Use `--checkpoint-dir /path/to/official/checkpoint` to reuse a local checkpoint and `--device cpu` to export on the CPU. The pinned upstream model implementation runs only during export.

## Inputs

| Input | Behavior |
| --- | --- |
| `image` | A ComfyUI `IMAGE`. |
| `device`, `gpu_index` | GPU (CUDA) by default, or CPU. The optional index defaults to 0 and applies to CUDA. |
| `merge_mode` | `intersection` (default) requires agreement from all enabled models. `union` requires one model. `vote` requires at least `min_votes` enabled models. |
| `min_votes` | Defaults to 2. Applies to `vote`. |
| `enable_pixai`, `enable_canary`, `enable_wd` | All enabled by default. Disabling all models returns an empty string. |
| `pixai_threshold`, `canary_threshold`, `wd_threshold` | Minimum general tag confidence per model. Defaults are listed above. |
| `exclude_tags` | Optional comma-separated tags to remove. The same alias and spelling rules apply to exclusions. |

The TAGS reference rules select the highest-scoring supported person/count tag from each model and apply the thresholds to the other seven appearance fields. A tag can receive one vote per model after normalization. The image framing follows the reference by cropping 64 pixels from each edge when both dimensions exceed 128 pixels and resizing to about 2 megapixels with Lanczos. The resized longest edge is capped at 4096 pixels.
