from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path


TEST_ID = "LTX2-VAE-TENSOR-MANIFEST-008"


def inspect_video_vae_manifest(checkpoint_path: str) -> dict:
    """Inventory every VAE tensor by name, shape and dtype without reading weights."""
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
    tensors: list[dict] = []
    dtypes: Counter[str] = Counter()
    module_types: Counter[str] = Counter()
    module_groups: Counter[str] = Counter()
    parameter_count = 0

    with safe_open(str(path), framework="pt", device="cuda:0") as checkpoint:
        keys = sorted(checkpoint.keys())
        for key in keys:
            item = checkpoint.get_slice(key)
            shape = [int(value) for value in item.get_shape()]
            dtype = str(item.get_dtype())
            lower_key = key.lower()
            leaf = key.rsplit(".", 1)[-1]
            rank = len(shape)

            if leaf in {"bias", "beta"}:
                kind = "bias"
            elif leaf in {"weight", "gamma"} and rank == 5:
                kind = "conv3d_weight"
            elif leaf in {"weight", "gamma"} and rank == 4:
                kind = "conv2d_weight"
            elif leaf in {"weight", "gamma"} and rank == 2:
                kind = "linear_weight"
            elif leaf in {"weight", "gamma"} and rank == 1:
                kind = "norm_or_vector_weight"
            elif "norm" in lower_key:
                kind = "normalization"
            else:
                kind = f"other_rank_{rank}"

            parent = key.rsplit(".", 1)[0] if "." in key else key
            group = ".".join(key.split(".")[:3])
            tensors.append({
                "key": key,
                "shape": shape,
                "dtype": dtype,
                "kind": kind,
            })
            dtypes[dtype] += 1
            module_types[kind] += 1
            module_groups[group] += 1
            parameter_count += math.prod(shape)

    properties = torch.cuda.get_device_properties(0)
    elapsed = time.perf_counter() - started
    return {
        "test_id": TEST_ID,
        "result": "VAE_TENSOR_MANIFEST_PASS",
        "checkpoint": path.name,
        "tensor_count": len(tensors),
        "parameter_count": parameter_count,
        "dtype_counts": dict(dtypes),
        "module_type_counts": dict(module_types),
        "module_group_count": len(module_groups),
        "top_module_groups": dict(module_groups.most_common(16)),
        "cuda_device": properties.name,
        "weights_loaded": False,
        "checkpoint_weight_tensor_reads": 0,
        "elapsed_seconds": round(elapsed, 3),
        "tensors": tensors,
    }
