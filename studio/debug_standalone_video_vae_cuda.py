from __future__ import annotations

import json
import time
from pathlib import Path

from safetensors import safe_open

TEST_ID = "LTX2-STANDALONE-VIDEO-VAE-CUDA-DECODE-011"
LEGACY_KEYS = {
    "per_channel_statistics.channel",
    "per_channel_statistics.mean-of-stds",
    "per_channel_statistics.mean-of-stds_over_std-of-means",
}


def run_standalone_video_vae_cuda_decode(checkpoint_path: str) -> dict:
    """Load real checkpoint tensors onto CUDA and execute a minimal VAE decode."""
    import torch
    from standalone_video_vae import VideoVAE

    started = time.perf_counter()
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video VAE checkpoint not found: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Expected a .safetensors checkpoint.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is disabled.")

    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    device_name = torch.cuda.get_device_name(device)

    with safe_open(str(path), framework="pt", device="cuda:0") as checkpoint:
        metadata = checkpoint.metadata() or {}
        raw_config = metadata.get("config")
        if not raw_config:
            raise ValueError("Checkpoint metadata does not contain a VAE config.")
        root = json.loads(raw_config)
        config = root.get("vae", root)
        checkpoint_keys = set(checkpoint.keys())
        checkpoint_shapes = {
            key: tuple(checkpoint.get_slice(key).get_shape())
            for key in checkpoint_keys
        }

        with torch.device("meta"):
            model = VideoVAE(version=2, config=config)

        model_keys = set(model.state_dict().keys())
        active_checkpoint_keys = checkpoint_keys - LEGACY_KEYS
        missing = sorted(model_keys - active_checkpoint_keys)
        unexpected = sorted(active_checkpoint_keys - model_keys)
        mismatched = [
            key for key in sorted(model_keys & active_checkpoint_keys)
            if tuple(model.state_dict()[key].shape) != checkpoint_shapes[key]
        ]
        if missing or unexpected or mismatched:
            raise RuntimeError(
                f"Checkpoint/model mismatch before loading: missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}, shape_mismatches={mismatched[:5]}"
            )

        # GTX 1650 (Turing) does not provide native BF16 arithmetic. Convert
        # checkpoint BF16 weights to CUDA FP16 for supported local inference.
        parameter_count = sum(value.numel() for value in model.state_dict().values())
        estimated_weight_bytes = parameter_count * 2
        reserve_bytes = 512 * 1024**2
        if free_bytes < estimated_weight_bytes + reserve_bytes:
            return {
                "test_id": TEST_ID,
                "result": "INSUFFICIENT_CUDA_VRAM",
                "checkpoint": path.name,
                "cuda_device": device_name,
                "cuda_free_mb": round(free_bytes / 1024**2, 1),
                "cuda_total_mb": round(total_bytes / 1024**2, 1),
                "estimated_fp16_weight_mb": round(estimated_weight_bytes / 1024**2, 1),
                "required_reserve_mb": 512,
                "weights_loaded": False,
                "checkpoint_weight_tensor_reads": 0,
                "cpu_fallback": False,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }

        model = model.to_empty(device=device)
        model = model.to(dtype=torch.float16)
        model.eval()
        loaded = 0
        state = model.state_dict()
        with torch.no_grad():
            for key, target in state.items():
                if key in LEGACY_KEYS:
                    continue
                source = checkpoint.get_tensor(key)
                target.copy_(source.to(device=device, dtype=torch.float16))
                loaded += 1
                del source

        del state
        torch.cuda.synchronize(device)
        allocated_after_load = torch.cuda.memory_allocated(device)

        # 2x2 latent spatial input produces a small 64x64-class decode.
        latent = torch.zeros((1, 128, 1, 2, 2), device=device, dtype=torch.float16)
        with torch.inference_mode():
            decoded = model.decode(latent)
        torch.cuda.synchronize(device)

        finite = bool(torch.isfinite(decoded).all().item())
        output_shape = list(decoded.shape)
        output_min = float(decoded.min().item())
        output_max = float(decoded.max().item())
        peak_allocated = torch.cuda.max_memory_allocated(device)
        output = {
            "test_id": TEST_ID,
            "result": "STANDALONE_VIDEO_VAE_CUDA_DECODE_PASS" if finite else "DECODE_OUTPUT_NONFINITE",
            "checkpoint": path.name,
            "checkpoint_tensor_count": len(checkpoint_keys),
            "checkpoint_weight_tensor_reads": loaded,
            "model_parameter_tensors_loaded": loaded,
            "compute_device": str(device),
            "cuda_device": device_name,
            "compute_dtype": "float16",
            "source_checkpoint_dtype": "bfloat16",
            "cpu_fallback": False,
            "weights_loaded": True,
            "input_latent_shape": [1, 128, 1, 2, 2],
            "output_video_shape": output_shape,
            "output_finite": finite,
            "output_min": output_min,
            "output_max": output_max,
            "cuda_allocated_after_load_mb": round(allocated_after_load / 1024**2, 1),
            "cuda_peak_allocated_mb": round(peak_allocated / 1024**2, 1),
            "cuda_total_mb": round(total_bytes / 1024**2, 1),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        del decoded, latent, model
        torch.cuda.empty_cache()
        return output
