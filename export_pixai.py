"""Export the official PixAI v1.0 checkpoint as static FP32 ONNX."""
import argparse
from pathlib import Path
from shutil import copyfile

REPO = "pixai-labs/pixai-tagger-v1.0"
REVISION = "9fe10addf9326e292da8a85a98ea74cd91b41771"


def real_rotate(self, q, k):
    import torch

    if not self.use_rope:
        return q, k

    def rotate(x):
        values = x.float().reshape(*x.shape[:-1], -1, 2)
        a, b = values[..., 0], values[..., 1]
        cos, sin = self.export_cos, self.export_sin
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(3).type_as(x)

    return rotate(q), rotate(k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("taggers_dir", type=Path, help="ComfyUI models/taggers directory")
    parser.add_argument("--checkpoint-dir", type=Path, help="Existing official PixAI Hugging Face checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CUDA when available")
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    target = args.taggers_dir / REPO.rsplit("/", 1)[1]
    output = target / "official-fp32-1008.onnx"
    if output.exists():
        parser.error(f"{output} already exists")
    checkpoint = args.checkpoint_dir or Path(snapshot_download(
        REPO, revision=REVISION, allow_patterns=["config.json", "model.safetensors", "tagger_pipeline.py"],
    ))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    model = AutoModel.from_pretrained(
        checkpoint, trust_remote_code=True, dtype=torch.float32, local_files_only=True,
    ).eval().to(device)

    # The Round 7 export expressed complex RoPE as equivalent real arithmetic.
    for layer in model.modules():
        if type(layer).__name__ == "Attention" and layer.use_rope:
            layer.register_buffer("export_cos", layer.freqs_cis.real.contiguous(), persistent=False)
            layer.register_buffer("export_sin", layer.freqs_cis.imag.contiguous(), persistent=False)
            layer._apply_rope = real_rotate.__get__(layer)

    target.mkdir(parents=True, exist_ok=True)
    config = checkpoint / "config.json"
    if config.resolve() != (target / config.name).resolve():
        copyfile(config, target / config.name)
    inputs = torch.zeros(1, 3, 1008, 1008, dtype=torch.float32, device=device)
    with torch.inference_mode():
        torch.onnx.export(
            model, inputs, output, dynamo=False, opset_version=18,
            input_names=["pixel_values"], output_names=["logits"], do_constant_folding=True,
        )
    print(output)


if __name__ == "__main__":
    main()
