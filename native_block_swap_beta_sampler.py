"""Beta-parity LTX-2 sampler with complete transformer-block CUDA staging."""
from __future__ import annotations


class LTX2NativeBlockSwapKSampler:
    """Same AV generation path as Native GGUF KSampler; swaps one full block at a time."""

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
                "working_set_trim_interval": ("INT", {"default": 15, "min": 0, "max": 48, "step": 1}),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Native/Sampling"
    TITLE = "LTX-2 Native GGUF Block-Swap KSampler"
    DESCRIPTION = (
        "Beta-parity AV sampler. Keeps the existing Native GGUF KSampler's "
        "patchification, conditioning, RoPE, modulation, AV attention and X0-to-Euler "
        "update. Stages one complete GGUF transformer block on CUDA at a time. "
        "Supports the same T2V and noise-mask I2V latent inputs."
    )

    def sample(self, native_model, positive, video_latent, audio_latent,
               steps, frame_rate, seed, causal_temporal_positioning=False,
               working_set_trim_interval=15, cancel_event=None, progress_callback=None):
        from .block_swap_beta_sampler import sample_block_swap
        return sample_block_swap(
            native_model=native_model,
            positive=positive,
            video_template=video_latent,
            audio_template=audio_latent,
            steps=steps,
            frame_rate=frame_rate,
            seed=seed,
            causal_temporal_positioning=causal_temporal_positioning,
            working_set_trim_interval=working_set_trim_interval,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
