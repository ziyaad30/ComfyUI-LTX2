"""Native LTX-2 sampling loop with block-level CPU working-set trimming."""
from __future__ import annotations

import logging


def _prepare_distilled_noise(latent_image, seed, batch_index=None):
    """Match the BETA sampler's CUDA RNG and video-then-audio draw order."""
    import torch
    import comfy.sample
    import comfy.nested_tensor

    if batch_index is not None or not getattr(latent_image, "is_nested", False):
        return comfy.sample.prepare_noise(latent_image, int(seed), batch_index)

    streams = latent_image.unbind()
    if len(streams) != 2:
        raise ValueError(
            f"Distilled LTX-2 expects nested [video, audio] latents; got {len(streams)} streams"
        )

    generator = torch.Generator(device="cuda")
    generator.manual_seed(int(seed))
    noises = []
    for source in streams:
        noise = torch.randn(
            tuple(source.shape),
            generator=generator,
            device="cuda",
            dtype=torch.float32,
        )
        noises.append(noise.to(dtype=source.dtype))
    return comfy.nested_tensor.NestedTensor(noises)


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


class LTX2EulerLoop:
    """Own Euler denoising loop; uses ComfyUI's native guider/conditioning APIs."""

    def __init__(self):
        self.name = "LTX-2 Native Euler"

    def max_denoise(self, model_wrap, sigmas):
        sigma_max = float(model_wrap.inner_model.model_sampling.sigma_max)
        sigma = float(sigmas[0])
        import math
        return math.isclose(sigma_max, sigma, rel_tol=1e-5) or sigma > sigma_max

    def sample(
        self, model_wrap, sigmas, extra_args, callback, noise,
        latent_image=None, denoise_mask=None, disable_pbar=False,
    ):
        import logging
        import torch
        import comfy.samplers
        import comfy.utils

        if not torch.cuda.is_available():
            raise RuntimeError("LTX-2 Native KSampler requires CUDA; CPU fallback is disabled")
        if sigmas.ndim != 1 or sigmas.numel() < 2:
            raise ValueError("LTX-2 Native KSampler requires at least one denoising interval")

        extra_args = dict(extra_args)
        extra_args["denoise_mask"] = denoise_mask
        model_k = comfy.samplers.KSamplerX0Inpaint(model_wrap, sigmas)
        model_k.latent_image = latent_image
        model_k.noise = noise

        sampling = model_wrap.inner_model.model_sampling
        samples = sampling.noise_scaling(
            sigmas[0], noise, latent_image, self.max_denoise(model_wrap, sigmas)
        )

        total_steps = int(sigmas.numel() - 1)
        with torch.inference_mode():
            for index in range(total_steps):
                sigma = sigmas[index]
                # calc_cond_batch concatenates per-sample timesteps, so the
                # custom Euler loop must expand the scalar schedule value.
                batch_size = int(noise.shape[0])
                timestep = sigma.reshape(1).expand(batch_size)
                denoised = model_k(samples, timestep, **extra_args)
                if callback is not None:
                    callback(index, denoised, samples, total_steps)
                delta = (samples - denoised) / sigma
                samples = samples + (sigmas[index + 1] - sigma) * delta
                del denoised, delta

        samples = sampling.inverse_noise_scaling(sigmas[-1], samples)
        return samples


class LTX2NativeKSampler:
    """Standalone ComfyUI node with its own denoising loop."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "native_model": ("LTX2_NATIVE_MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "steps": ("INT", {"default": 8, "min": 1, "max": 50}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "scheduler": (["distilled", "simple", "normal", "karras", "exponential"],),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Native/Sampling"
    TITLE = "LTX-2 Native GGUF KSampler"
    DESCRIPTION = (
        "Runs the repository's own Euler denoising loop around the native mmap-backed "
        "LTXAV model. Does not require ComfyUI's KSampler node."
    )

    def sample(self, native_model, positive, negative, latent, steps, cfg, scheduler, seed):
        import torch
        import comfy.sample
        import comfy.samplers
        import comfy.model_management
        from .runtime_model import LTX2NativeRuntime, create_comfy_model_patcher

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("LTX-2 Native KSampler requires CUDA; CPU fallback is disabled")
        if not isinstance(latent, dict) or "samples" not in latent:
            raise TypeError("LATENT input must contain a 'samples' tensor")

        latent_image = latent["samples"]
        # ComfyUI's prepare_noise already handles its NestedTensor AV latent
        # container and preserves the shared seeded generator across streams.
        if scheduler == "distilled":
            # Match BETA B8 exactly: CUDA generator, one shared seed, video
            # draw first and audio draw second.
            noise = _prepare_distilled_noise(
                latent_image, int(seed), latent.get("batch_index")
            )
        else:
            noise = comfy.sample.prepare_noise(
                latent_image, int(seed), latent.get("batch_index")
            )

        patcher = create_comfy_model_patcher(native_model)
        guider = comfy.samplers.CFGGuider(patcher)
        model_sampling = patcher.get_model_object("model_sampling")

        if scheduler == "distilled":
            # Match the previous BETA sampler: eight steps use the exact
            # official schedule; other counts resample that same curve.
            sigmas = torch.tensor(
                _distilled_sigma_schedule(int(steps)),
                dtype=torch.float32,
                device=patcher.load_device,
            )
            effective_steps = int(steps)
            effective_cfg = 1.0
            # BETA B8 executes the full AV path in FP32. The runtime binder
            # defaults to FP16 for memory, so use FP32 for distilled parity.
            patcher.model.manual_cast_dtype = torch.float32
            # Keep the negative socket for compatibility with existing graphs,
            # but distilled inference is positive-only (one model evaluation).
            guider.set_conds(positive, [])
            logger = logging.getLogger(__name__)
            logger.info(
                "LTX-2 distilled sampling: Euler, %d steps, CFG=1.0, "
                "positive-only, FP32 compute, BETA-compatible CUDA noise; "
                "BETA-resampled distilled sigma curve",
                effective_steps
            )
        else:
            sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, int(steps))
            sigmas = sigmas.to(device=patcher.load_device, dtype=torch.float32)
            effective_steps = int(sigmas.numel() - 1)
            effective_cfg = float(cfg)
            guider.set_conds(positive, negative)
            logger = logging.getLogger(__name__)
            logger.info(
                "LTX-2 native sampling: Euler, %d steps, CFG=%.3f, scheduler=%s",
                effective_steps, effective_cfg, scheduler
            )

        guider.set_cfg(effective_cfg)
        sampler = LTX2EulerLoop()
        # One progress bar: cumulative transformer-block executions across
        # the actual schedule, not a separate denoising-step bar.
        block_progress = LTX2BlockProgress(native_model.model, effective_steps, 48)
        try:
            output = guider.sample(
                noise,
                latent_image,
                sampler,
                sigmas,
                denoise_mask=latent.get("noise_mask"),
                callback=None,
                disable_pbar=False,
                seed=int(seed),
            )
        finally:
            block_progress.close()
        output = output.to(
            device=comfy.model_management.intermediate_device(),
            dtype=comfy.model_management.intermediate_dtype(),
        )
        result = dict(latent)
        result["samples"] = output
        return (result,)
