from collections import Counter
from math import sqrt
from os import getenv
from pathlib import Path
from threading import Lock

MODEL_COLLECTION = "Gazai-ai/Gen-Image-Model-Collection"
MODELS = {
    "pixai": ("pixai-labs/pixai-tagger-v1.0", "9fe10addf9326e292da8a85a98ea74cd91b41771", 0.17),
    "canary": ("Misaka41Z/wd-eva02-tagger-2026-canary-onnx-v2", "0a86acfa093b33b8818667820e52fc5eccf27ff8", 0.6094),
    "wd": ("SmilingWolf/wd-eva02-large-tagger-v3", "b25b82a03f7282e41aa2f257a52c7583b710bd1c", 0.35),
}
SESSIONS = {}
SESSION_LOCK = Lock()


def _download_model_file(repo, filename, revision):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        return Path(hf_hub_download(
            repo, filename, revision=revision, endpoint="https://huggingface.co",
            token=getenv("HF_TOKEN") or False,
        ))
    except EntryNotFoundError:
        return None
    except Exception as error:
        raise RuntimeError(f"TriTagger could not download {filename} from {repo} ({type(error).__name__}).") from None


def _model_file(name, filename):
    import folder_paths

    folder_paths.add_model_folder_path("taggers", str(Path(folder_paths.models_dir) / "taggers"))
    repo, revision, _ = MODELS[name]
    relative = Path(repo.rsplit("/", 1)[1]) / filename
    roots = map(Path, folder_paths.get_folder_paths("taggers"))
    # The RunPod worker registers its HF snapshots before the volume.
    for root in sorted(roots, key=lambda path: path.parent.name == "snapshots"):
        candidate = root / relative
        if candidate.is_file():
            return candidate

    downloaded = _download_model_file(MODEL_COLLECTION, relative.as_posix(), "main")
    if downloaded is not None:
        return downloaded
    if filename == "official-fp32-1008.onnx":
        raise FileNotFoundError(f"TriTagger needs {relative}. See the PixAI export step in the README.")
    downloaded = _download_model_file(repo, filename, revision)
    if downloaded is None:
        raise FileNotFoundError(f"TriTagger needs {relative}.")
    return downloaded


def _load_session(name, device, gpu_index):
    import csv
    import json

    import onnxruntime as ort

    from .tags import classify

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if device == "GPU":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("TriTagger GPU requires onnxruntime-gpu with a compatible CUDA and cuDNN runtime.")
        ort.preload_dlls()
        providers.insert(0, ("CUDAExecutionProvider", {
            "device_id": gpu_index,
            "cudnn_conv_algo_search": "HEURISTIC",
            "use_tf32": 0,
        }))

    if name == "pixai":
        model = _model_file(name, "official-fp32-1008.onnx")
        config = json.loads(_model_file(name, "config.json").read_text(encoding="utf-8"))
        labels = config["tags"]
        general = set(range(dict(config["tags_split"])["general"]))
    else:
        model = _model_file(name, "model.onnx")
        with _model_file(name, "selected_tags.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = [row["name"] for row in rows]
        general = {index for index, row in enumerate(rows) if row["category"] == "0"}

    entries = []
    for index in sorted(general):
        field, tag = classify(labels[index])
        if field:
            entries.append((index, field, tag))

    session = ort.InferenceSession(str(model), options, providers=providers)
    session.disable_fallback()
    if device == "GPU" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"TriTagger could not start CUDAExecutionProvider for {name} on GPU {gpu_index}.")
    return session, len(labels), entries


def _session(name, device, gpu_index):
    key = (name, device, gpu_index if device == "GPU" else 0)
    with SESSION_LOCK:
        if key not in SESSIONS:
            SESSIONS[key] = _load_session(*key)
        return SESSIONS[key]


def _frame(image):
    import numpy as np
    from PIL import Image

    pixels = image[0].detach().cpu().numpy()
    rgb = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    if min(rgb.size) > 128:
        rgb = rgb.crop((64, 64, rgb.width - 64, rgb.height - 64))
    scale = min(sqrt(2_000_000 / (rgb.width * rgb.height)), 4096 / max(rgb.size))
    size = tuple(max(1, round(length * scale)) for length in rgb.size)
    return rgb.resize(size, Image.Resampling.LANCZOS)


def _pixels(image, name):
    import numpy as np
    from PIL import Image

    if name == "pixai":
        from torchvision.transforms import functional as vision

        pixels = vision.to_tensor(image)
        height, width = pixels.shape[-2:]
        scale = min(1008 / height, 1008 / width)
        new_height, new_width = max(1, int(height * scale)), max(1, int(width * scale))
        if (height, width) != (1008, 1008):
            pixels = vision.resize(pixels, [new_height, new_width], antialias=True)
            left, top = (1008 - new_width) // 2, (1008 - new_height) // 2
            pixels = vision.pad(pixels, [left, top, 1008 - new_width - left, 1008 - new_height - top])
        return vision.normalize(pixels, [0.5] * 3, [0.5] * 3).unsqueeze(0).numpy()

    side = max(image.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    bgr = np.asarray(square.resize((448, 448), Image.Resampling.BICUBIC), dtype=np.float32)[:, :, ::-1]
    if name == "canary":
        normalized = bgr / 127.5 - 1
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
    return np.ascontiguousarray(bgr[None])


def _predict(image, name, device, gpu_index, threshold):
    import numpy as np

    session, size, entries = _session(name, device, gpu_index)
    probabilities = session.run(None, {session.get_inputs()[0].name: _pixels(image, name)})[0].reshape(-1)
    if probabilities.size != size:
        raise ValueError(f"{name} returned {probabilities.size} scores for {size} tags.")
    if name == "pixai":
        probabilities = 1 / (1 + np.exp(-np.clip(probabilities, -80, 80)))

    selected = set()
    best_count = None
    best_score = -1
    for index, field, tag in entries:
        score = float(probabilities[index])
        if field == "gender":
            if score > best_score:
                best_count, best_score = tag, score
        elif score >= threshold:
            selected.add((field, tag))
    if best_count is not None:
        selected.add(("gender", best_count))
    return selected


class TriTagger:
    CATEGORY = "image"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("tags",)

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "image": ("IMAGE",),
            "device": (["GPU", "CPU"],),
            "merge_mode": (["intersection", "union", "vote"],),
            "min_votes": ("INT", {"default": 2, "min": 1, "max": len(MODELS)}),
        }
        for name, (_, _, threshold) in MODELS.items():
            required[f"enable_{name}"] = ("BOOLEAN", {"default": True})
            required[f"{name}_threshold"] = ("FLOAT", {
                "default": threshold, "min": 0.0, "max": 1.0, "step": 0.0001, "round": 0.0001,
            })
        return {"required": required, "optional": {
            "gpu_index": ("INT", {"default": 0, "min": 0}),
            "exclude_tags": ("STRING", {"default": ""}),
        }}

    def execute(self, image, device, merge_mode, min_votes, gpu_index=0, exclude_tags="", **settings):
        from .tags import FIELDS, canonical

        enabled = [name for name in MODELS if settings[f"enable_{name}"]]
        if not enabled:
            return ("",)

        frame = _frame(image)
        votes = Counter()
        for name in enabled:
            votes.update(_predict(frame, name, device, gpu_index, settings[f"{name}_threshold"]))

        required = {"intersection": len(enabled), "union": 1, "vote": min_votes}[merge_mode]
        excluded = {canonical(tag) for tag in exclude_tags.split(",")}
        ordered = sorted(votes, key=lambda item: (FIELDS.index(item[0]), item[1]))
        tags = (tag for field, tag in ordered if votes[field, tag] >= required and tag not in excluded)
        return (", ".join(tags),)


NODE_CLASS_MAPPINGS = {"TriTagger": TriTagger}
