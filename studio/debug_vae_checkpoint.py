from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path


TEST_ID = "LTX2-VAE-CHECKPOINT-INSPECT-006"


def inspect_video_vae_checkpoint(checkpoint_path: str) -> dict:
    """Inspect safetensors headers and tensor metadata without loading model weights.

    This is an independent Studio diagnostic: it imports no ComfyUI modules and
    never materializes checkpoint tensors in host RAM or VRAM.
    """
    import torch
    from safetensors import safe_open

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video VAE checkpoint not found: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Expected a .safetensors checkpoint.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is disabled.")

    started = time.perf_counter()
    dtype_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()
    examples: list[dict] = []
    total_parameters = 0
    total_tensors = 0

    # safe_open reads the safetensors header. get_slice().get_shape() and
    # get_dtype() inspect metadata only; get_tensor() is deliberately unused.
    with safe_open(str(path), framework="pt", device="cuda:0") as checkpoint:
        metadata = checkpoint.metadata() or {}
        keys = sorted(checkpoint.keys())
        total_tensors = len(keys)
        for key in keys:
            tensor_slice = checkpoint.get_slice(key)
            shape = tuple(int(value) for value in tensor_slice.get_shape())
            dtype = str(tensor_slice.get_dtype())
            dtype_counts[dtype] += 1
            total_parameters += math.prod(shape)
            prefix = key.split(".", 1)[0]
            prefix_counts[prefix] += 1
            if len(examples) < 24:
                examples.append({
                    "key": key,
                    "shape": list(shape),
                    "dtype": dtype,
                })

    properties = torch.cuda.get_device_properties(0)
    elapsed = time.perf_counter() - started
    return {
        "test_id": TEST_ID,
        "result": "CHECKPOINT_HEADER_INSPECTION_PASS",
        "backend": "Studio safetensors metadata inspector (no ComfyUI imports)",
        "checkpoint": str(path),
        "file_size_bytes": path.stat().st_size,
        "tensor_count": total_tensors,
        "parameter_count": total_parameters,
        "dtype_counts": dict(dtype_counts),
        "top_level_key_groups": dict(prefix_counts.most_common(32)),
        "metadata": metadata,
        "example_tensors": examples,
        "cuda_device": properties.name,
        "cuda_total_vram_mb": round(properties.total_memory / 1048576, 1),
        "weights_loaded": False,
        "host_tensor_copies": 0,
        "checkpoint_weight_tensor_reads": 0,
        "elapsed_seconds": round(elapsed, 3),
    }
