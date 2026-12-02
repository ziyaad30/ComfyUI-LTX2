"""ComfyUI node for the BETA-style native LTX-2 distilled AV sampler."""
from __future__ import annotations


class LTX2NativeKSampler:
    """Explicit BETA-style AV sampler over mmap-backed native GGUF weights."""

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
    TITLE = "LTX-2 Native GGUF KSampler"
    DESCRIPTION = (
        "Distilled AV sampler with optional LTXVImgToVideoInplace image conditioning. "
        "Connect its LATENT output to video_latent; the sampler reads noise_mask metadata. "
        "Without a noise_mask, the original T2V video/audio path is unchanged."
    )

    def sample(self, native_model, positive, video_latent, audio_latent,
               steps, frame_rate, seed, causal_temporal_positioning=False, working_set_trim_interval=15):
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
            working_set_trim_interval=working_set_trim_interval,
        )
