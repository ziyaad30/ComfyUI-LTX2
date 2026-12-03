from __future__ import annotations

import gc
import hashlib
import io
import sys
import time
from pathlib import Path


TEST_ID = "VIDEO-WRITER-003"


def encode_reference_image(
    image_bytes: bytes,
    width: int,
    height: int,
    settings: dict,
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

    vae = state_dict = encoded = latent_float = decoded = decoded_float = mp4_bytes = None
    pixels = image_tensor = rgb = None
    try:
        vae_path = Path(settings["video_vae_path"]).expanduser()
        if not vae_path.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {vae_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")

        with Image.open(io.BytesIO(image_bytes)) as source:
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
        encode_elapsed = time.perf_counter() - started
        if encoded.ndim != 5 or encoded.shape[1] != 128:
            raise RuntimeError(f"Unexpected encoded latent shape: {tuple(encoded.shape)}")

        decode_started = time.perf_counter()
        with torch.inference_mode():
            decoded = vae.decode(encoded)
        torch.cuda.synchronize()
        decode_elapsed = time.perf_counter() - decode_started
        if decoded.ndim != 5 or decoded.shape[-1] not in (3, 4):
            raise RuntimeError(f"Unexpected decoded video shape: {tuple(decoded.shape)}")

        import av
        decoded_float = decoded.detach().float()
        video_frames = decoded_float[0, ..., :3]
        frame_count, frame_height, frame_width, _ = video_frames.shape
        rgb_frames = video_frames.clamp(0.0, 1.0).mul(255.0).round().to(device="cpu", dtype=torch.uint8).numpy()
        mp4_buffer = io.BytesIO()
        mux_started = time.perf_counter()
        container = av.open(mp4_buffer, mode="w", format="mp4")
        try:
            stream = container.add_stream("libx264", rate=24)
            stream.width = int(frame_width)
            stream.height = int(frame_height)
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "ultrafast"}
            for rgb_frame in rgb_frames:
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb_frame), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
        mp4_bytes = mp4_buffer.getvalue()
        mux_elapsed = time.perf_counter() - mux_started
        if len(mp4_bytes) < 128 or mp4_bytes[4:8] != b"ftyp":
            raise RuntimeError("In-memory MP4 writer produced an invalid MP4 container.")
        latent_float = encoded.detach().float()
        cuda_after = torch.cuda.memory_allocated(0)
        report = {
            "test_id": TEST_ID,
            "result": "VIDEO_WRITER_IN_MEMORY_PASS",
            "writer": "PyAV/libx264",
            "container": "MP4",
            "video_codec": "h264",
            "frame_rate": 24,
            "frame_count": int(frame_count),
            "video_size": [int(frame_width), int(frame_height)],
            "mp4_bytes": len(mp4_bytes),
            "mp4_sha256": hashlib.sha256(mp4_bytes).hexdigest(),
            "mux_elapsed_seconds": round(mux_elapsed, 3),
            "backend": "ComfyUI VAE reference (temporary baseline only)",
            "source_image_size": source_size,
            "requested_output_size": [width, height],
            "encoded_pixel_size": [target_width, target_height],
            "latent_shape": list(encoded.shape),
            "latent_dtype": str(encoded.dtype),
            "latent_device": str(encoded.device),
            "latent_min": round(float(latent_float.min()), 7),
            "latent_max": round(float(latent_float.max()), 7),
            "latent_mean": round(float(latent_float.mean()), 7),
            "latent_std": round(float(latent_float.std(unbiased=False)), 7),
            "decoded_video_shape": list(decoded.shape),
            "decoded_video_dtype": str(decoded.dtype),
            "decoded_video_device": str(decoded.device),
            "decoded_video_min": round(float(decoded_float.min()), 7),
            "decoded_video_max": round(float(decoded_float.max()), 7),
            "decoded_video_mean": round(float(decoded_float.mean()), 7),
            "decoded_video_std": round(float(decoded_float.std(unbiased=False)), 7),
            "vae_class": f"{type(vae.first_stage_model).__module__}.{type(vae.first_stage_model).__name__}",
            "vae_dtype": str(getattr(vae, "vae_dtype", "unknown")),
            "latent_channels": int(vae.latent_channels),
            "latent_dim": int(vae.latent_dim),
            "downscale_index_formula": list(downscale),
            "scale_factor": float(getattr(vae, "scale_factor", 1.0)),
            "shift_factor": float(getattr(vae, "shift_factor", 0.0)),
            "encode_elapsed_seconds": round(encode_elapsed, 3),
            "decode_elapsed_seconds": round(decode_elapsed, 3),
            "cuda_allocated_before_mb": round(cuda_before / 1048576, 1),
            "cuda_allocated_after_mb": round(cuda_after / 1048576, 1),
            "checkpoint": str(vae_path),
            "_preview_mp4_bytes": mp4_bytes,
        }
        return report
    finally:
        vae = state_dict = encoded = latent_float = decoded = decoded_float = None
        pixels = image_tensor = rgb = None
        gc.collect()
        try:
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        finally:
            torch.cuda.empty_cache()
