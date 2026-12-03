from __future__ import annotations

import gc
import hashlib
import io
import sys
import time
from fractions import Fraction
from pathlib import Path


TEST_ID = "VIDEO-MP4-ROUNDTRIP-005"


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

        # The uploaded still image decodes to one frame. Repeat it to create a
        # one-second 24 fps video stream while independently validating audio mux.
        output_frame_count = 24
        sample_rate = 48000
        audio_channels = 2
        audio_chunk_samples = 1024
        audio_chunk_count = 48
        audio_frequency_hz = 440
        mp4_buffer = io.BytesIO()
        mux_started = time.perf_counter()
        container = av.open(mp4_buffer, mode="w", format="mp4")
        packets = []
        try:
            video_stream = container.add_stream("libx264", rate=24)
            video_stream.width = int(frame_width)
            video_stream.height = int(frame_height)
            video_stream.pix_fmt = "yuv420p"
            video_stream.options = {"crf": "18", "preset": "ultrafast"}

            audio_stream = container.add_stream("aac", rate=sample_rate)
            audio_stream.layout = "stereo"

            for frame_index in range(output_frame_count):
                rgb_frame = rgb_frames[frame_index % frame_count]
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb_frame), format="rgb24")
                frame.pts = frame_index
                frame.time_base = Fraction(1, 24)
                for packet in video_stream.encode(frame):
                    packets.append((packet.pts * packet.time_base, packet))
            for packet in video_stream.encode():
                packets.append((packet.pts * packet.time_base, packet))

            for chunk_index in range(audio_chunk_count):
                sample_start = chunk_index * audio_chunk_samples
                sample_positions = np.arange(
                    sample_start,
                    sample_start + audio_chunk_samples,
                    dtype=np.float32,
                )
                tone = np.sin(2.0 * np.pi * audio_frequency_hz * sample_positions / sample_rate) * 0.15
                mono = tone.astype(np.float32)
                stereo = np.stack((mono, mono), axis=0)
                audio_frame = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
                audio_frame.sample_rate = sample_rate
                audio_frame.pts = sample_start
                audio_frame.time_base = Fraction(1, sample_rate)
                for packet in audio_stream.encode(audio_frame):
                    packets.append((packet.pts * packet.time_base, packet))
            for packet in audio_stream.encode():
                packets.append((packet.pts * packet.time_base, packet))

            packets.sort(key=lambda item: item[0] if item[0] is not None else 0)
            for _, packet in packets:
                container.mux(packet)
        finally:
            container.close()
        mp4_bytes = mp4_buffer.getvalue()
        mux_elapsed = time.perf_counter() - mux_started
        if len(mp4_bytes) < 128 or mp4_bytes[4:8] != b"ftyp":
            raise RuntimeError("In-memory MP4 writer produced an invalid MP4 container.")

        # Re-open the finished MP4 from memory and decode both streams.
        probe_started = time.perf_counter()
        probe = av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4")
        try:
            video_streams = [stream for stream in probe.streams if stream.type == "video"]
            audio_streams = [stream for stream in probe.streams if stream.type == "audio"]
            if len(video_streams) != 1 or len(audio_streams) != 1:
                raise RuntimeError(
                    f"Expected exactly one video and one audio stream; "
                    f"found video={len(video_streams)}, audio={len(audio_streams)}"
                )
            probed_video_codec = video_streams[0].codec_context.name
            probed_audio_codec = audio_streams[0].codec_context.name
            video_stream_index = video_streams[0].index
        finally:
            probe.close()

        decoded_video_frames = 0
        video_probe = av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4")
        try:
            for decoded_frame in video_probe.decode(video=video_stream_index):
                decoded_video_frames += 1
        finally:
            video_probe.close()

        decoded_audio_samples = 0
        audio_probe = av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4")
        try:
            # PyAV's audio= selector is the ordinal among audio streams, not
            # the container-wide stream.index (which is commonly 1 after video).
            for decoded_frame in audio_probe.decode(audio=0):
                decoded_audio_samples += int(decoded_frame.samples)
        finally:
            audio_probe.close()
        probe_elapsed = time.perf_counter() - probe_started
        if probed_video_codec != "h264" or probed_audio_codec != "aac":
            raise RuntimeError(
                f"Unexpected MP4 codecs: video={probed_video_codec}, audio={probed_audio_codec}"
            )
        if decoded_video_frames != output_frame_count or decoded_audio_samples <= 0:
            raise RuntimeError(
                f"MP4 round-trip decode failed: video_frames={decoded_video_frames}, "
                f"audio_samples={decoded_audio_samples}"
            )
        latent_float = encoded.detach().float()
        cuda_after = torch.cuda.memory_allocated(0)
        report = {
            "test_id": TEST_ID,
            "result": "VIDEO_MP4_ROUNDTRIP_PASS",
            "writer": "PyAV/libx264 + AAC",
            "container": "MP4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "frame_rate": 24,
            "decoded_frame_count": int(frame_count),
            "output_video_frame_count": output_frame_count,
            "audio_sample_rate": sample_rate,
            "audio_channels": audio_channels,
            "audio_samples": audio_chunk_count * audio_chunk_samples,
            "audio_duration_seconds": round((audio_chunk_count * audio_chunk_samples) / sample_rate, 3),
            "audio_test_tone_hz": audio_frequency_hz,
            "roundtrip_video_codec": probed_video_codec,
            "roundtrip_audio_codec": probed_audio_codec,
            "roundtrip_decoded_video_frames": decoded_video_frames,
            "roundtrip_decoded_audio_samples": decoded_audio_samples,
            "roundtrip_probe_elapsed_seconds": round(probe_elapsed, 3),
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
