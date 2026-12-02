"""Native LTX-2 rectified-flow sampler using the real 48-block model and block swapping."""
from __future__ import annotations


def _distilled_sigma_schedule(steps):
    # Same published-in-repo distilled schedule used by the existing BETA sampler.
    base = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)
    steps = int(steps)
    if not 1 <= steps <= 50:
        raise ValueError("steps must be between 1 and 50")
    if steps == 8:
        return base
    values = []
    for index in range(steps + 1):
        position = (index / steps) * 8
        left = min(int(position), 8)
        right = min(left + 1, 8)
        fraction = position - left
        values.append(float(base[left] * (1.0 - fraction) + base[right] * fraction))
    values[0] = base[0]
    values[-1] = base[-1]
    return tuple(values)


class LTX2NativeBlockSwapSampler:
    """Full T2V sampler using native LTXAVModel.forward and one CUDA block at a time."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "native_model": ("LTX2_NATIVE_MODEL",),
            "positive": ("CONDITIONING",),
            "video_latent": ("LATENT",),
            "audio_latent": ("LATENT",),
            "steps": ("INT", {"default": 8, "min": 1, "max": 50, "step": 1}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "trim_interval_blocks": ("INT", {"default": 15, "min": 1, "max": 48, "step": 1}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "audio_latent", "report")
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Native/Sampling"
    TITLE = "LTX-2 Native Block-Swap Sampler"
    DESCRIPTION = (
        "Full distilled text-to-video/audio sampling through the real native LTXAVModel. "
        "Runs all 48 transformer blocks per step with one block staged on CUDA at a time. "
        "Uses seeded Gaussian latents and rectified-flow Euler updates. T2V only; no noise-mask I2V."
    )
    OUTPUT_NODE = True

    def sample(self, native_model, positive, video_latent, audio_latent,
               steps, frame_rate, seed, trim_interval_blocks):
        import time
        import torch
        from .runtime_model import LTX2NativeRuntime, LTX2NativeBlockSwapController

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("Native block-swap sampler requires CUDA; CPU fallback is disabled")
        model = native_model.model
        if len(model.transformer_blocks) != 48:
            raise RuntimeError("Expected exactly 48 native LTXAV transformer blocks")
        if not isinstance(positive, (list, tuple)) or len(positive) != 1:
            raise ValueError("Expected one processed positive CONDITIONING entry")
        if not isinstance(video_latent, dict) or "samples" not in video_latent:
            raise TypeError("video_latent must be a LATENT dictionary")
        if not isinstance(audio_latent, dict) or "samples" not in audio_latent:
            raise TypeError("audio_latent must be a LATENT dictionary")

        context = positive[0][0]
        metadata = positive[0][1] if len(positive[0]) > 1 else {}
        attention_mask = metadata.get("attention_mask")
        video_template = video_latent["samples"]
        audio_template = audio_latent["samples"]
        if not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[-1] != 7680:
            raise ValueError("Expected processed AV context [B,T,7680]")
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dtype != torch.bool:
            raise ValueError("Processed CONDITIONING must include a boolean attention_mask")
        if tuple(attention_mask.shape) != tuple(context.shape[:2]):
            raise ValueError("attention_mask shape must match processed AV context")
        if not isinstance(video_template, torch.Tensor) or video_template.ndim != 5 or video_template.shape[1] != 128:
            raise ValueError("Expected video latent template [B,128,T,H,W]")
        if not isinstance(audio_template, torch.Tensor) or audio_template.ndim != 4 or audio_template.shape[1] != 8 or audio_template.shape[-1] != 16:
            raise ValueError("Expected audio latent template [B,8,T,16]")
        if video_template.shape[0] != audio_template.shape[0] or video_template.shape[0] != context.shape[0]:
            raise ValueError("Video, audio and conditioning batch sizes must match")
        if video_latent.get("noise_mask") is not None:
            raise ValueError("This native block-swap sampler is T2V-only; noise_mask/I2V is not supported yet")
        if video_latent.get("batch_index") is not None or audio_latent.get("batch_index") is not None:
            raise ValueError("LATENT batch_index is not supported by this sampler")

        steps = int(steps)
        trim_interval_blocks = int(trim_interval_blocks)
        if not 1 <= trim_interval_blocks <= 48:
            raise ValueError("trim_interval_blocks must be between 1 and 48")
        sigmas = _distilled_sigma_schedule(steps)
        device = torch.device("cuda")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        if free_before < 384 * 1024 * 1024:
            raise RuntimeError("Insufficient CUDA headroom for native block-swap sampling")

        started = time.perf_counter()
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        video = torch.randn(
            tuple(video_template.shape), generator=generator, device=device, dtype=torch.float32
        )
        audio = torch.randn(
            tuple(audio_template.shape), generator=generator, device=device, dtype=torch.float32
        )
        context = context.to(device=device, dtype=torch.float32)
        # Keep the mask boolean: LTXAVModel._prepare_attention_mask converts it to the
        # correctly broadcast additive mask [B, 1, 1, T]. Casting to float here
        # bypasses that conversion and silently breaks text attention.\n        attention_mask = attention_mask.to(device=device)

        trimmer = getattr(model, "_ltx2_working_set_trimmer", None)
        temporary_trim_hooks = []
        if trimmer is None:
            from .runtime_model import LTX2WorkingSetTrimmer
            trimmer = LTX2WorkingSetTrimmer(interval=trim_interval_blocks)
            model._ltx2_working_set_trimmer = trimmer
            temporary_trim_hooks = [
                block.register_forward_hook(trimmer) for block in model.transformer_blocks
            ]
        trimmer.interval = trim_interval_blocks
        trimmer.completed = 0
        trimmer.trim_count = 0

        controller = LTX2NativeBlockSwapController(model, device).attach()
        progress_hooks = []
        step_times = []
        output = None
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            import comfy.utils
            progress = comfy.utils.ProgressBar(steps * 48)
            completed_this_step = [0]

            def block_progress(module, inputs, result):
                completed_this_step[0] += 1
                progress.update_absolute((len(step_times) * 48) + completed_this_step[0], steps * 48)

            for block in model.transformer_blocks:
                progress_hooks.append(block.register_forward_hook(block_progress))

            with torch.inference_mode():
                for step_index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:])):
                    completed_this_step[0] = 0
                    step_started = time.perf_counter()
                    video_timestep = torch.full(
                        (video.shape[0], 1), float(sigma), device=device, dtype=torch.float32
                    )
                    audio_timestep = torch.full(
                        (audio.shape[0], 1), float(sigma), device=device, dtype=torch.float32
                    )
                    output = model(
                        [video, audio],
                        (video_timestep, audio_timestep),
                        context,
                        attention_mask=attention_mask,
                        frame_rate=float(frame_rate),
                        transformer_options={},
                    )
                    torch.cuda.synchronize(device)
                    if not isinstance(output, (list, tuple)) or len(output) != 2:
                        raise RuntimeError("Native LTXAV forward did not return video/audio velocities")
                    video_velocity, audio_velocity = output
                    if tuple(video_velocity.shape) != tuple(video.shape):
                        raise RuntimeError("Video velocity shape does not match video latent")
                    if tuple(audio_velocity.shape) != tuple(audio.shape):
                        raise RuntimeError("Audio velocity shape does not match audio latent")
                    if not torch.isfinite(video_velocity).all().item() or not torch.isfinite(audio_velocity).all().item():
                        raise RuntimeError("Native LTXAV returned non-finite velocity values")

                    delta = float(sigma_next - sigma)
                    video = video + video_velocity.float() * delta
                    audio = audio + audio_velocity.float() * delta
                    if not torch.isfinite(video).all().item() or not torch.isfinite(audio).all().item():
                        raise RuntimeError("Euler update produced NaN/Inf latent values")
                    del output, video_velocity, audio_velocity, video_timestep, audio_timestep
                    output = None
                    torch.cuda.synchronize(device)
                    step_times.append(time.perf_counter() - step_started)
                    torch.cuda.empty_cache()

            peak = torch.cuda.max_memory_allocated(device)
            elapsed = time.perf_counter() - started
            report = "\n".join([
                "LTX-2 NATIVE | FULL BLOCK-SWAP SAMPLER",
                f"Video latent: {tuple(video.shape)}",
                f"Audio latent: {tuple(audio.shape)}",
                f"Processed AV context: {tuple(context.shape)}",
                f"Seed: {int(seed)}",
                f"Steps: {steps}",
                f"Sigma schedule: {', '.join(f'{value:.6f}' for value in sigmas)}",
                f"Transformer blocks executed: {controller.completed}/{steps * 48}",
                f"All outputs finite: {'YES' if torch.isfinite(video).all().item() and torch.isfinite(audio).all().item() else 'NO'}",
                f"Step times: {', '.join(f'{value:.2f}s' for value in step_times)}",
                f"Total sampling time: {elapsed:.2f}s",
                f"CUDA peak allocated: {peak / (1024 ** 2):.1f} MiB",
                f"CUDA free before: {free_before / (1024 ** 2):.1f} MiB",
                f"CUDA total: {total_vram / (1024 ** 2):.1f} MiB",
                "Sampler: distilled rectified-flow Euler",
                "Native path: LTXAVModel.forward with real RoPE and AdaLN",
                "Block swapping: one complete CUDA block at a time",
                f"Peak single-block staged weights: {controller.peak_staged_bytes / (1024 ** 2):.1f} MiB",
                f"Windows working-set trim interval: every {trim_interval_blocks} completed blocks",
                f"Windows working-set trims: {trimmer.trim_count}",
                "Pinned-memory staging: NO",
                "Whole-model CUDA copy: NO",
                "CPU inference fallback: NO",
                "Image/noise-mask conditioning: NOT SUPPORTED (T2V sampler)",
                "Attention mask: boolean -> native additive [B,1,1,T]",
                "Numerical execution: PASS (visual/audio quality is not inferred)",
                "Test: NATIVE-BLOCK-SWAP-SAMPLER-02",
            ])
        finally:
            for hook in progress_hooks:
                hook.remove()
            if output is not None:
                del output
            controller.detach()
            for hook in temporary_trim_hooks:
                hook.remove()
            del context, attention_mask
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        video_result = dict(video_latent)
        audio_result = dict(audio_latent)
        video_result["samples"] = video.to(device=video_template.device, dtype=video_template.dtype)
        audio_result["samples"] = audio.to(device=audio_template.device, dtype=audio_template.dtype)
        return {"ui": {"text": [report]}, "result": (video_result, audio_result, report)}
