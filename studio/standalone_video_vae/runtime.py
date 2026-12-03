# SPDX-License-Identifier: GPL-3.0-or-later
"""CUDA-only runtime adapter for the standalone LTX-2 video VAE.

The spatial/temporal overlap tiler is adapted from ComfyUI's
comfy.utils.tiled_scale_multidim (GPL-3.0); see NOTICE.md.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from .causal_video_autoencoder import VideoVAE

LEGACY_KEYS = {
    "per_channel_statistics.channel",
    "per_channel_statistics.mean-of-stds",
    "per_channel_statistics.mean-of-stds_over_std-of-means",
}


def _scaled_length(dim, value, scale, downscale):
    factor = scale[dim]
    if callable(factor):
        return int(round(factor(value)))
    return int(round(value / factor if downscale else value * factor))


def tiled_scale_multidim(
    samples,
    function,
    tile,
    overlap,
    scale,
    index_scale,
    out_channels,
    *,
    downscale=False,
    output_device="cpu",
):
    """Weighted overlap tiling for 3D video tensors in B,C,T,H,W layout."""
    dims = len(tile)
    out_shape = [
        _scaled_length(i, samples.shape[i + 2], scale, downscale)
        for i in range(dims)
    ]
    output = torch.empty(
        [samples.shape[0], out_channels, *out_shape],
        device=output_device,
        dtype=torch.float32,
    )

    def output_pos(dim, value):
        factor = index_scale[dim]
        if callable(factor):
            return int(round(factor(value)))
        return int(round(value / factor if downscale else value * factor))

    for batch_index in range(samples.shape[0]):
        source = samples[batch_index:batch_index + 1]
        if all(source.shape[d + 2] <= tile[d] for d in range(dims)):
            output[batch_index:batch_index + 1].copy_(
                function(source).to(device=output_device, dtype=torch.float32)
            )
            continue

        accumulated = output[batch_index:batch_index + 1].zero_()
        divisor = torch.zeros(
            [1, 1, *out_shape], device=output_device, dtype=torch.float32
        )
        positions = [
            range(0, source.shape[d + 2] - overlap[d], tile[d] - overlap[d])
            if source.shape[d + 2] > tile[d] else [0]
            for d in range(dims)
        ]
        for tile_origin in itertools.product(*positions):
            tile_input = source
            destination = []
            for dim in range(dims):
                pos = max(0, min(source.shape[dim + 2] - overlap[dim], tile_origin[dim]))
                length = min(tile[dim], source.shape[dim + 2] - pos)
                tile_input = tile_input.narrow(dim + 2, pos, length)
                destination.append(output_pos(dim, pos))

            tile_output = function(tile_input).to(
                device=output_device, dtype=torch.float32
            )
            mask = torch.ones(
                [1, 1, *tile_output.shape[2:]],
                device=output_device,
                dtype=torch.float32,
            )
            for dim in range(dims):
                feather = _scaled_length(dim, overlap[dim], scale, downscale)
                axis = dim + 2
                if feather <= 0 or feather >= mask.shape[axis]:
                    continue
                for offset in range(feather):
                    weight = (offset + 1) / feather
                    mask.narrow(axis, offset, 1).mul_(weight)
                    mask.narrow(axis, mask.shape[axis] - 1 - offset, 1).mul_(weight)

            dst = accumulated
            dst_div = divisor
            src = tile_output
            src_mask = mask
            for dim in range(dims):
                axis = dim + 2
                start = destination[dim]
                length = min(src.shape[axis], dst.shape[axis] - start)
                dst = dst.narrow(axis, start, length)
                dst_div = dst_div.narrow(axis, start, length)
                if length < src.shape[axis]:
                    src = src.narrow(axis, 0, length)
                    src_mask = src_mask.narrow(axis, 0, length)
            dst.add_(src * src_mask)
            dst_div.add_(src_mask)
            del tile_output, mask

        accumulated.div_(divisor)
    return output


class StandaloneVideoVAE:
    """Loads active checkpoint weights onto CUDA and exposes Comfy-compatible I/O."""

    def __init__(self, checkpoint_path: str, *, decode_tile: int = 8, encode_tile: int = 512):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU inference fallback is disabled.")
        self.path = Path(checkpoint_path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {self.path}")
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        self.decode_tile = int(decode_tile)
        self.encode_tile = int(encode_tile)
        if self.decode_tile < 2 or self.encode_tile < 64:
            raise ValueError("Invalid standalone VAE tile size.")

        torch.cuda.synchronize(self.device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        with safe_open(str(self.path), framework="pt", device="cuda:0") as checkpoint:
            metadata = checkpoint.metadata() or {}
            raw_config = metadata.get("config")
            if not raw_config:
                raise ValueError("Checkpoint metadata does not contain a VAE config.")
            root = json.loads(raw_config)
            self.config = root.get("vae", root)
            with torch.device("meta"):
                model = VideoVAE(version=2, config=self.config)
            model_keys = set(model.state_dict())
            all_checkpoint_keys = set(checkpoint.keys())
            checkpoint_tensor_count = len(all_checkpoint_keys)
            checkpoint_keys = all_checkpoint_keys - LEGACY_KEYS
            missing = sorted(model_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - model_keys)
            if missing or unexpected:
                raise RuntimeError(
                    f"VAE checkpoint key mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}"
                )
            state_shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
            mismatches = [
                key for key in model_keys
                if state_shapes[key] != tuple(checkpoint.get_slice(key).get_shape())
            ]
            if mismatches:
                raise RuntimeError(f"VAE checkpoint shape mismatch: {mismatches[:8]}")

            parameter_count = sum(value.numel() for value in model.state_dict().values())
            required = parameter_count * 2 + 512 * 1024**2
            if free_bytes < required:
                raise RuntimeError(
                    "Insufficient CUDA VRAM for standalone video VAE: "
                    f"free={free_bytes / 1024**2:.0f} MiB, "
                    f"estimated_weights={parameter_count * 2 / 1024**2:.0f} MiB, "
                    "reserve=512 MiB. Close other GPU workloads and retry."
                )

            model = model.to_empty(device=self.device).to(dtype=self.dtype).eval()
            state = model.state_dict()
            with torch.no_grad():
                for key, target in state.items():
                    source = checkpoint.get_tensor(key)
                    target.copy_(source.to(device=self.device, dtype=self.dtype))
                    del source
            del state

        torch.cuda.synchronize(self.device)
        self.model = model
        self.loaded_tensor_count = len(model_keys)
        self.checkpoint_tensor_count = checkpoint_tensor_count
        self.total_vram_mb = round(total_bytes / 1024**2, 1)

    @torch.inference_mode()
    def decode(self, latent):
        latent = latent.to(device=self.device, dtype=self.dtype)
        temporal_scale = lambda n: max(0, n * 8 - 7)
        result = tiled_scale_multidim(
            latent,
            lambda tile: self.model.decode(tile),
            tile=(9999, self.decode_tile, self.decode_tile),
            overlap=(1, max(1, self.decode_tile // 4), max(1, self.decode_tile // 4)),
            scale=(temporal_scale, 32, 32),
            index_scale=(8, 32, 32),
            out_channels=3,
            output_device="cpu",
        )
        result.add_(1.0).div_(2.0).clamp_(0.0, 1.0)
        return result.movedim(1, -1).contiguous()

    @torch.inference_mode()
    def encode(self, pixels):
        # Match ComfyUI VAE.encode(): input is B,H,W,C in [0,1].
        # The wrapper adds the temporal axis for a single image before calling
        # the underlying 3D video VAE.
        if pixels.ndim != 4:
            raise ValueError(
                f"Video VAE encode expects B,H,W,C pixels, got {tuple(pixels.shape)}"
            )
        video = pixels[..., :3].movedim(-1, 1).unsqueeze(2)
        video = video.to(device=self.device, dtype=self.dtype)
        video = video.mul(2.0).sub_(1.0)

        try:
            # ComfyUI first attempts the normal, untiled encode.
            return self.model.encode(video).to(device="cpu", dtype=torch.float32)
        except torch.cuda.OutOfMemoryError:
            # Match ComfyUI's OOM fallback: retry with 512px tiles / 64px overlap.
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        temporal_down = lambda n: max(0, math.floor((n + 7) / 8))
        return tiled_scale_multidim(
            video,
            lambda tile: self.model.encode(tile),
            tile=(9999, self.encode_tile, self.encode_tile),
            overlap=(1, 64, 64),
            scale=(temporal_down, 32, 32),
            index_scale=(8, 32, 32),
            out_channels=128,
            downscale=True,
            output_device="cpu",
        )

    def close(self):
        model = getattr(self, "model", None)
        if model is not None:
            del self.model
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
