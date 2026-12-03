from __future__ import annotations

import gc
import json
import sys
import time
import uuid
from pathlib import Path


TEST_ID = "VIDEO-VAE-REF-001"


def encode_reference_image(
    image_path: Path,
    width: int,
    height: int,
    settings: dict,
    output_dir: Path,
) -> dict:
    """Capture a measured ComfyUI reference encode before replacing its VAE path.

    This is a temporary reference adapter, not the independent Studio encoder.
    """
    import numpy as np
    import torch
    from PIL import Image

    comfy_root = Path(settings["comfyui_root"]).expanduser().resolve()
    if not comfy_root.is_dir():
        raise FileNotFoundError(f"ComfyUI source folder not found: {comfy_root}")
    root_text = str(comfy_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    # Imported only in the isolated debug process, never by the production app.
    import comfy.model_management
    import comfy.sd
    import comfy.utils

    vae = None
    state_dict = None
    try:
        vae_path = Path(settings["video_vae_path"]).expanduser()
        if not vae_path.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {vae_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")

        with Image.open(image_path) as source:
            source_size = list(source.size)
            rgb = np.asarray(source.convert("RGB")).copy()

        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        cuda_before = torch.cuda.memory_allocated(0)
        started = time.perf_counter()

        state_dict, metadata = comfy.utils.load_torch_file(
            str(vae_path),
            return_metadata=True,
        )
        vae = comfy.sd.VAE(sd=state_dict, metadata=metadata)
        vae.throw_exception_if_invalid()
        del state_dict
        state_dict = None

        if vae.latent_channels != 128 or vae.latent_dim != 3:
            raise RuntimeError(
                "Unexpected LTX-2 video VAE signature: "
                f"channels={vae.latent_channels}, latent_dim={vae.latent_dim}"
            )

        downscale = tuple(int(value) for value in vae.downscale_index_formula)
        if len(downscale) != 3:
            raise RuntimeError(f"Unexpected downscale_index_formula: {downscale}")

        _, height_scale, width_scale = downscale
        target_width = (width // width_scale) * width_scale
        target_height = (height // height_scale) * height_scale
        image_tensor = torch.from_numpy(rgb).to(dtype=torch.float32).div_(255.0).unsqueeze(0)
        image_tensor = image_tensor.to(device=comfy.model_management.intermediate_device())
        pixels = comfy.utils.common_upscale(
            image_tensor.movedim(-1, 1),
            target_width,
            target_height,
            "bilinear",
            "center",
        ).movedim(1, -1)

        with torch.inference_mode():
            encoded = vae.encode(pixels[:, :, :, :3])

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if encoded.ndim != 5 or encoded.shape[1] != 128:
            raise RuntimeError(f"Unexpected encoded latent shape: {tuple(encoded.shape)}")

        latent_cpu = encoded.detach().to(device="cpu").contiguous()
        latent_name = f"video_vae_reference_{uuid.uuid4().hex[:10]}.pt"
        latent_path = output_dir / latent_name
        torch.save(latent_cpu, latent_path)

        latent_float = latent_cpu.float()
        cuda_after = torch.cuda.memory_allocated(0)
        report = {
            "test_id": TEST_ID,
            "result": "REFERENCE_ENCODE_PASS",
            "backend": "ComfyUI VAE reference (temporary baseline only)",
            "source_image_size": source_size,
            "requested_output_size": [width, height],
            "encoded_pixel_size": [target_width, target_height],
            "latent_shape": list(latent_cpu.shape),
            "latent_dtype": str(latent_cpu.dtype),
            "latent_device_saved": "cpu",
            "latent_min": round(float(latent_float.min()), 7),
            "latent_max": round(float(latent_float.max()), 7),
            "latent_mean": round(float(latent_float.mean()), 7),
            "latent_std": round(float(latent_float.std(unbiased=False)), 7),
            "vae_class": f"{type(vae.first_stage_model).__module__}.{type(vae.first_stage_model).__name__}",
            "vae_dtype": str(getattr(vae, "vae_dtype", "unknown")),
            "latent_channels": int(vae.latent_channels),
            "latent_dim": int(vae.latent_dim),
            "downscale_index_formula": list(downscale),
            "scale_factor": float(getattr(vae, "scale_factor", 1.0)),
            "shift_factor": float(getattr(vae, "shift_factor", 0.0)),
            "encode_elapsed_seconds": round(elapsed, 3),
            "cuda_allocated_before_mb": round(cuda_before / 1048576, 1),
            "cuda_allocated_after_mb": round(cuda_after / 1048576, 1),
            "checkpoint": str(vae_path),
            "latent_filename": latent_name,
        }
        (output_dir / f"{latent_path.stem}.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        return report
    finally:
        for name in ("encoded", "latent_cpu", "latent_float", "pixels", "image_tensor", "rgb"):
            if name in locals():
                del locals()[name]
        del vae, state_dict
        gc.collect()
        try:
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        finally:
            torch.cuda.empty_cache()
