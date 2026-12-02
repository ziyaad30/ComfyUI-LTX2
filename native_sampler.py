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
                "causal_temporal_positioning": ("BOOLEAN", {"default": False}),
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

    def sample(self, native_model, positive, video_latent, audio_latent, steps, frame_rate, seed, causal_temporal_positioning=False):
        from .beta_sampler import sample_beta
        return sample_beta(
            native_model=native_model,
            positive=positive,
            video_template=video_latent,
            audio_template=audio_latent,
            steps=steps,
            frame_rate=frame_rate,
            seed=seed,
            causal_temporal_positioning=causal_temporal_positioning,
        )
