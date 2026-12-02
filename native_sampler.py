"""Native LTX-2 sampling loop with block-level CPU working-set trimming."""
from __future__ import annotations

import logging


def _prepare_distilled_noise(video_template, audio_template, seed):
    """Match BETA B8: separate LATENT dictionaries and one CUDA RNG."""
    import torch

    templates = (
        ("video_latent", video_template, 5, 128),
        ("audio_latent", audio_template, 4, 8),
    )
    for label, template, rank, channels in templates:
        if not isinstance(template, dict) or "samples" not in template:
            raise TypeError(f"{label} must be a ComfyUI LATENT dictionary")
        source = template["samples"]
        if not isinstance(source, torch.Tensor) or source.ndim != rank:
            raise ValueError(f"{label}.samples must be rank {rank}")
        if source.shape[1] != channels:
            raise ValueError(f"{label}.samples must have {channels} channels")
        if not torch.isfinite(source).all():
            raise ValueError(f"{label}.samples contains NaN or Inf")
    video_source = video_template["samples"]
    audio_source = audio_template["samples"]
    if video_source.shape[0] != audio_source.shape[0]:
        raise ValueError("Video and audio latent batch sizes must match")
    if video_template.get("batch_index") is not None or audio_template.get("batch_index") is not None:
        raise ValueError("BETA-compatible distilled sampling does not support batch_index")

    generator = torch.Generator(device="cuda")
    generator.manual_seed(int(seed))
    video_noise = torch.randn(
        tuple(video_source.shape), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype=video_source.dtype)
    audio_noise = torch.randn(
        tuple(audio_source.shape), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype=audio_source.dtype)
    return (
        {**video_template, "samples": video_noise},
        {**audio_template, "samples": audio_noise},
    )

DISTILLED_SIGMAS = (
    1.0, 0.99375, 0.9875, 0.98125, 0.975,
    0.909375, 0.725, 0.421875, 0.0,
)


def _distilled_sigma_schedule(steps):
    """Match BETA B8: preserve official 8-step sigmas, resample for other counts."""
    steps = int(steps)
    if not 1 <= steps <= 50:
        raise ValueError("Distilled steps must be between 1 and 50")
    if steps == 8:
        return DISTILLED_SIGMAS

    segments = len(DISTILLED_SIGMAS) - 1
    values = []
    for i in range(steps + 1):
        position = (i / steps) * segments
        left = min(int(position), segments)
        right = min(left + 1, segments)
        fraction = position - left
        value = (
            DISTILLED_SIGMAS[left] * (1.0 - fraction)
            + DISTILLED_SIGMAS[right] * fraction
        )
        values.append(float(value))
    values[0] = DISTILLED_SIGMAS[0]
    values[-1] = DISTILLED_SIGMAS[-1]
    return tuple(values)


class LTX2BlockProgress:
    """Report cumulative transformer-block work across all denoising steps."""

    def __init__(self, model, total_steps, block_count=48):
        import comfy.utils

        self.total = int(total_steps) * int(block_count)
        self.completed = 0
        self.progress = comfy.utils.ProgressBar(self.total)
        self.handles = [
            block.register_forward_hook(self._after_block)
            for block in model.transformer_blocks
        ]

    def _after_block(self, module, inputs, output):
        self.completed += 1
        # Distilled LTX-2 runs one positive-conditioned evaluation per step.
        # Clamp defensively in case a non-distilled CFG configuration is used.
        self.progress.update_absolute(min(self.completed, self.total), self.total)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class LTX2NativeKSampler:
    """BETA-parity distilled sampler using raw native LTXAV velocity predictions."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "native_model": ("LTX2_NATIVE_MODEL",),
                "positive": ("CONDITIONING",),
                "video_latent": ("LATENT",),
                "audio_latent": ("LATENT",),
                "steps": ("INT", {"default": 8, "min": 1, "max": 50}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Native/Sampling"
    TITLE = "LTX-2 Native GGUF KSampler"
    DESCRIPTION = (
        "BETA-compatible distilled AV Euler sampler. Calls the native LTXAV model "
        "directly for raw velocity, then performs explicit velocity-to-X0 and Euler updates."
    )

    def sample(self, native_model, positive, video_latent, audio_latent, steps, frame_rate, seed):
        import logging
        import torch
        from .runtime_model import LTX2NativeRuntime, create_comfy_model_patcher

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("LTX-2 Native KSampler requires CUDA; CPU fallback is disabled")
        if not isinstance(video_latent, dict) or not isinstance(audio_latent, dict):
            raise TypeError("Video and audio inputs must be separate ComfyUI LATENT dictionaries")
        if not isinstance(positive, (list, tuple)) or len(positive) != 1:
            raise ValueError("BETA-compatible sampling requires one positive CONDITIONING entry")

        context = positive[0][0]
        metadata = positive[0][1] if len(positive[0]) > 1 else {}
        attention_mask = metadata.get("attention_mask")
        if not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[-1] != 7680:
            raise ValueError("Positive context must be the processed AV tensor [B,T,7680]")
        if not isinstance(attention_mask, torch.Tensor):
            raise ValueError("Positive CONDITIONING must include its boolean attention_mask")
        if attention_mask.dtype != torch.bool or tuple(attention_mask.shape) != tuple(context.shape[:2]):
            raise ValueError("Attention mask must be boolean and match the context batch/token dimensions")

        noise_video, noise_audio = _prepare_distilled_noise(video_latent, audio_latent, int(seed))
        samples = [noise_video["samples"], noise_audio["samples"]]

        # BETA B8 uses the latent inputs only as shape/dtype templates. It starts
        # from pure seeded noise: no Comfy noise_scaling and no latent addition.
        context = context.to(device="cuda", dtype=torch.float32)
        # ComfyUI LTXAV _prepare_attention_mask computes (mask - 1), so\n        # preserve the 0/1 mask values but pass it as a floating-point tensor.\n        attention_mask = attention_mask.to(device="cuda", dtype=torch.float32)
        patcher = create_comfy_model_patcher(native_model)
        patcher.model.manual_cast_dtype = torch.float32
        sigmas = _distilled_sigma_schedule(int(steps))
        total_steps = int(steps)
        logging.getLogger(__name__).info(
            "LTX-2 BETA-parity sampler: %d steps, CFG=1.0, positive-only, "
            "FP32, frame_rate=%.2f, pure CUDA noise, raw velocity -> X0 -> Euler",
            total_steps, float(frame_rate),
        )

        block_progress = LTX2BlockProgress(native_model.model, total_steps, 48)
        try:
            patcher.patch_model(device_to=patcher.load_device)
            diffusion_model = patcher.model.diffusion_model
            with torch.inference_mode():
                for index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:])):
                    timestep = torch.full(
                        (samples[0].shape[0],), float(sigma),
                        device="cuda", dtype=torch.float32,
                    )
                    # This is the raw LTXAVModel output, before BaseModel's
                    # model_sampling.calculate_denoised conversion.
                    # Call the implementation directly. The public forward() runs
                    # ComfyUI WrapperExecutor hooks, which can rewrite conditioning
                    # masks; the BETA path calls the native model without those wrappers.
                    # Reassert numeric dtype at the final call boundary.
                    numeric_attention_mask = attention_mask.to(device="cuda", dtype=torch.float32)
                    if not torch.is_floating_point(numeric_attention_mask):
                        raise TypeError(
                            "Native LTXAV attention mask must be floating point, got "
                            + str(numeric_attention_mask.dtype)
                        )
                    velocity = diffusion_model._forward(
                        samples,
                        timestep,
                        context=context,
                        attention_mask=numeric_attention_mask,
                        frame_rate=float(frame_rate),
                        transformer_options={},
                        a_timestep=timestep,
                    )
                    if not isinstance(velocity, (list, tuple)) or len(velocity) != 2:
                        raise RuntimeError("Native LTXAV forward did not return [video_velocity, audio_velocity]")

                    next_samples = []
                    for stream_index, (sample, stream_velocity) in enumerate(zip(samples, velocity)):
                        if tuple(stream_velocity.shape) != tuple(sample.shape):
                            raise RuntimeError(
                                f"AV stream {stream_index} velocity shape {tuple(stream_velocity.shape)} "
                                f"does not match sample {tuple(sample.shape)}"
                            )
                        # Exact BETA B8 conversion, including sample-dtype rounding.
                        x0 = (
                            sample.to(torch.float32)
                            - stream_velocity.to(torch.float32) * float(sigma)
                        ).to(sample.dtype)
                        euler_velocity = (
                            sample.to(torch.float32) - x0.to(torch.float32)
                        ) / float(sigma)
                        updated = (
                            sample.to(torch.float32)
                            + euler_velocity * (float(sigma_next) - float(sigma))
                        ).to(sample.dtype)
                        if not torch.isfinite(updated).all():
                            raise RuntimeError(f"AV stream {stream_index} produced NaN or Inf")
                        next_samples.append(updated)
                    samples = next_samples
                    del velocity, next_samples
                    torch.cuda.empty_cache()
        finally:
            block_progress.close()
            patcher.unpatch_model(device_to=patcher.offload_device)

        video_result = {**video_latent, "samples": samples[0]}
        audio_result = {**audio_latent, "samples": samples[1]}
        return (video_result, audio_result)
