"""Native LTX-2 sampling loop with block-level CPU working-set trimming."""
from __future__ import annotations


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
        # Keep the display bounded if CFG/memory splitting causes more than
        # one full model evaluation per denoising step. The step bar remains
        # the authoritative sampling-step indicator.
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
        progress = comfy.utils.ProgressBar(total_steps)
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
                progress.update_absolute(index + 1, total_steps)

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
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "scheduler": (["simple", "normal", "karras", "exponential"],),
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
        noise = comfy.sample.prepare_noise(
            latent_image, int(seed), latent.get("batch_index")
        )

        patcher = create_comfy_model_patcher(native_model)
        guider = comfy.samplers.CFGGuider(patcher)
        guider.set_conds(positive, negative)
        guider.set_cfg(float(cfg))

        model_sampling = patcher.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, int(steps))
        sigmas = sigmas.to(device=patcher.load_device, dtype=torch.float32)

        sampler = LTX2EulerLoop()
        # Two simultaneous progress indicators: the familiar denoising-step
        # bar, plus cumulative transformer-block work (48 blocks per step).
        block_progress = LTX2BlockProgress(native_model.model, int(steps), 48)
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
