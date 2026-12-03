from __future__ import annotations

import json
import time
from pathlib import Path

from safetensors import safe_open

TEST_ID = "LTX2-STANDALONE-VIDEO-VAE-PARITY-010"

# Legacy checkpoint-only statistics. ComfyUI's current processor uses only
# std-of-means and mean-of-means; these three 128-element buffers are unused.
IGNORED_LEGACY_STATISTICS = {
    "per_channel_statistics.channel",
    "per_channel_statistics.mean-of-stds",
    "per_channel_statistics.mean-of-stds_over_std-of-means",
}


def inspect_standalone_video_vae(checkpoint_path: str) -> dict:
    """Build the standalone PyTorch VAE on meta and compare every state-dict shape."""
    import torch
    from standalone_video_vae import VideoVAE

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video VAE checkpoint not found: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Expected a .safetensors checkpoint.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is disabled.")

    started = time.perf_counter()
    with safe_open(str(path), framework="np") as checkpoint:
        metadata = checkpoint.metadata() or {}
        raw_config = metadata.get("config")
        if not raw_config:
            raise ValueError("Checkpoint metadata does not contain a VAE config.")
        root = json.loads(raw_config)
        config = root.get("vae", root)
        checkpoint_shapes = {
            key: tuple(int(v) for v in checkpoint.get_slice(key).get_shape())
            for key in checkpoint.keys()
        }

    # Build the real module graph without allocating checkpoint parameters.
    with torch.device("meta"):
        model = VideoVAE(version=2, config=config)
    model_shapes = {
        key: tuple(int(v) for v in value.shape)
        for key, value in model.state_dict().items()
    }

    present_legacy = sorted(IGNORED_LEGACY_STATISTICS & set(checkpoint_shapes))
    ignored_legacy_shape_mismatches = [
        {"key": key, "checkpoint": list(checkpoint_shapes[key]), "expected": [128]}
        for key in present_legacy
        if checkpoint_shapes[key] != (128,)
    ]
    active_checkpoint_keys = set(checkpoint_shapes) - IGNORED_LEGACY_STATISTICS
    missing = sorted(active_checkpoint_keys - set(model_shapes))
    unexpected = sorted(set(model_shapes) - active_checkpoint_keys)
    shape_mismatches = [
        {"key": key, "checkpoint": list(checkpoint_shapes[key]), "model": list(model_shapes[key])}
        for key in sorted(active_checkpoint_keys & set(model_shapes))
        if checkpoint_shapes[key] != model_shapes[key]
    ]
    matched = len(active_checkpoint_keys & set(model_shapes)) - len(shape_mismatches)
    passed = not missing and not unexpected and not shape_mismatches and not ignored_legacy_shape_mismatches

    return {
        "test_id": TEST_ID,
        "result": "STANDALONE_VIDEO_VAE_MODEL_PARITY_PASS" if passed else "STANDALONE_VIDEO_VAE_MODEL_PARITY_MISMATCH",
        "checkpoint": path.name,
        "checkpoint_tensor_count": len(checkpoint_shapes),
        "standalone_state_dict_tensor_count": len(model_shapes),
        "matched_tensor_count": matched,
        "ignored_legacy_statistics": present_legacy,
        "ignored_legacy_statistics_count": len(present_legacy),
        "ignored_legacy_shape_mismatches": ignored_legacy_shape_mismatches,
        "missing_model_keys": missing[:20],
        "unexpected_model_keys": unexpected[:20],
        "shape_mismatches": shape_mismatches[:20],
        "total_mismatch_count": len(missing) + len(unexpected) + len(shape_mismatches) + len(ignored_legacy_shape_mismatches),
        "config_timestep_conditioning": bool(config.get("timestep_conditioning", False)),
        "cuda_device": torch.cuda.get_device_name(0),
        "model_device": "meta",
        "weights_loaded": False,
        "checkpoint_weight_tensor_reads": 0,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
