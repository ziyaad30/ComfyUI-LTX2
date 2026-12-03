from __future__ import annotations

import gc
import math
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from engine import LTX2StudioEngine


class LTX2StudioI2VEngine(LTX2StudioEngine):
    """Isolated image-to-video path; T2V engine remains unchanged."""

    @staticmethod
    def _load_comfy_video_vae(path: str):
        """Use ComfyUI's proven VAE wrapper for I2V reference encoding."""
        import comfy.sd
        import comfy.utils

        state_dict, metadata = comfy.utils.load_torch_file(
            path,
            return_metadata=True,
        )
        vae = comfy.sd.VAE(sd=state_dict, metadata=metadata)
        vae.throw_exception_if_invalid()
        del state_dict
        if vae.latent_channels != 128 or vae.latent_dim != 3:
            raise RuntimeError(
                "I2V reference encoder must be an LTX-2 video VAE "
                f"(128 channels, 3D); got {vae.latent_channels} channels "
                f"and latent rank {vae.latent_dim}."
            )
        return vae

    def generate(
        self,
        payload: dict[str, Any],
        settings: dict[str, Any],
        progress: Callable[[dict[str, Any]], None],
        cancel_event,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self._validate_settings(settings)

        import numpy as np
        import torch
        import comfy.model_management
        import comfy.utils
        from standalone_video_vae.runtime import StandaloneVideoVAE
        from PIL import Image

        gguf_handle = None
        gemma_handle = None
        audio_vae = None
        video_vae = None
        video_latent = None
        audio_latent = None
        sampled_video = None
        sampled_audio = None
        video_path = None
        audio_path = None
        output_id = uuid.uuid4().hex

        package = self._core("gguf_mmap")
        runtime_module = self._core("runtime_model")
        gemma_module = self._core("gemma_encoder")
        connector_module = self._core("connectors")
        conditioning_module = self._core("conditioning")
        sampler_module = self._core("block_swap_beta_sampler")

        cancelled_error = sampler_module.LTX2GenerationCancelled

        try:
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("Enter a prompt first.")
            image_path = Path(str(payload.get("image_path", "")).strip()).expanduser()
            upload_root = (Path(__file__).resolve().parent / "uploads").resolve()
            if not image_path.is_file() or image_path.resolve().parent != upload_root:
                raise ValueError("Upload a reference image before generating.")
            with Image.open(image_path) as source_image:
                reference_image = np.asarray(source_image.convert("RGB")).copy()

            strength = float(payload.get("strength", 1.0))
            if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
                raise ValueError("Image strength must be between 0 and 1.")

            steps = int(payload.get("steps", 4))
            frame_rate = float(payload.get("frame_rate", 24.0))
            width = int(payload.get("width", 768))
            height = int(payload.get("height", 512))
            if "duration_seconds" in payload:
                duration_seconds = float(payload.get("duration_seconds", 2.0))
                if not math.isfinite(duration_seconds) or not 0.1 <= duration_seconds <= 120:
                    raise ValueError("Duration must be between 0.1 and 120 seconds.")
                frame_intervals = max(1, math.floor((duration_seconds * frame_rate / 8) + 0.5))
                frames = (frame_intervals * 8) + 1
            else:
                frames = int(payload.get("frames", 49))
                duration_seconds = (frames - 1) / frame_rate
            seed = int(payload.get("seed", 0))

            if not 1 <= steps <= 50:
                raise ValueError("Sampling steps must be between 1 and 50.")
            if not 1 <= frame_rate <= 120:
                raise ValueError("Frame rate must be between 1 and 120.")
            if width < 64 or height < 64 or width % 32 or height % 32:
                raise ValueError("Width and height must be at least 64 and divisible by 32.")
            if frames < 1 or (frames - 1) % 8:
                raise ValueError("Frame count must be 1, 9, 17, 25, 33, 41, 49, etc.")
            if seed < 0:
                raise ValueError("Seed cannot be negative.")

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 1, "Mapping LTX-2 GGUF checkpoint")
            gguf_handle = package.LTX2GGUFHandle(str(Path(settings["gguf_path"]).expanduser()))
            runtime_model = SimpleNamespace(
                _ltx2_working_set_trimmer=runtime_module.LTX2WorkingSetTrimmer(interval=15)
            )
            native_runtime = runtime_module.LTX2NativeRuntime(
                runtime_model,
                gguf_handle,
                "Studio runtime · mmap-backed GGUF · Beta AV block-swap sampler",
            )

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 2, "Loading Gemma text encoder")
            gemma_handle = gemma_module.load_gemma(
                str(Path(settings["gemma_model_path"]).expanduser()),
                str(Path(settings["connector_path"]).expanduser()),
                gpu_layers=15,
                context=max(512, min(8192, len(prompt) * 3)),
                batch=128,
            )

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 3, "Encoding prompt with Gemma")
            features, attention_mask = gemma_module.encode_features(gemma_handle, prompt)

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 4, "Running separate video and audio text connectors")
            video_context, audio_context, attention_mask = connector_module.encode_av_contexts(
                gemma_handle,
                features,
                attention_mask,
            )
            positive = conditioning_module.build_av_conditioning(
                video_context,
                audio_context,
                attention_mask,
            )
            del features, attention_mask, video_context, audio_context

            llm = getattr(gemma_handle, "llm", None)
            close_llm = getattr(llm, "close", None)
            if callable(close_llm):
                close_llm()
            gemma_handle = None
            del llm
            gc.collect()
            torch.cuda.empty_cache()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 5, "Loading audio VAE and preparing AV latents")
            audio_vae = self._load_vae(
                str(Path(settings["audio_vae_path"]).expanduser()),
                audio=True,
            )
            latent_device = comfy.model_management.intermediate_device()
            video_latent = {
                "samples": torch.zeros(
                    (
                        1,
                        128,
                        ((frames - 1) // 8) + 1,
                        height // 32,
                        width // 32,
                    ),
                    device=latent_device,
                ),
                "downscale_ratio_spacial": 32,
            }
            audio_length = audio_vae.first_stage_model.num_of_latents_from_frames(
                frames,
                frame_rate,
            )
            audio_latent = {
                "samples": torch.zeros(
                    (
                        1,
                        int(audio_vae.latent_channels),
                        int(audio_length),
                        int(audio_vae.first_stage_model.latent_frequency_bins),
                    ),
                    device=latent_device,
                ),
                "type": "audio",
            }
            del audio_vae
            audio_vae = None
            gc.collect()
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 5.5, "Encoding reference image with the LTX-2 video VAE")
            video_vae = StandaloneVideoVAE(
                str(Path(settings["video_vae_path"]).expanduser()),
                allow_tiled_fallback=False,
            )
            _, height_scale_factor, width_scale_factor = video_vae.downscale_index_formula
            latent_samples = video_latent["samples"].clone()
            target_width = latent_samples.shape[-1] * int(width_scale_factor)
            target_height = latent_samples.shape[-2] * int(height_scale_factor)
            image_tensor = torch.from_numpy(reference_image).to(dtype=torch.float32).div_(255.0).unsqueeze(0)
            image_tensor = image_tensor.to(device=comfy.model_management.intermediate_device())
            pixels = comfy.utils.common_upscale(
                image_tensor.movedim(-1, 1), target_width, target_height, "bilinear", "center"
            ).movedim(1, -1)
            # Add the single reference frame as the temporal axis expected by the 5D video VAE.
            encoded_image = video_vae.encode(pixels[:, :, :, :3])
            if encoded_image.ndim != 5 or encoded_image.shape[1] != 128:
                raise RuntimeError(f"Unexpected encoded reference latent shape: {tuple(encoded_image.shape)}")
            if encoded_image.shape[2] > latent_samples.shape[2]:
                raise RuntimeError("Reference image encoded to more temporal latent frames than the video template.")
            latent_samples[:, :, :encoded_image.shape[2]] = encoded_image.to(
                device=latent_samples.device, dtype=latent_samples.dtype
            )
            noise_mask = torch.ones(
                (latent_samples.shape[0], 1, latent_samples.shape[2], 1, 1),
                dtype=torch.float32,
                device=latent_samples.device,
            )
            noise_mask[:, :, :encoded_image.shape[2]] = 1.0 - strength
            video_latent = {
                **video_latent,
                "samples": latent_samples,
                "noise_mask": noise_mask,
            }
            del reference_image, image_tensor, pixels, encoded_image
            video_vae.close()
            del video_vae
            video_vae = None
            gc.collect()
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 6, "Starting Beta-parity AV block-swap sampler")
            def sampler_progress(event):
                progress({
                    **event,
                    "percent": 6.0 + (float(event.get("percent", 0.0)) * 0.76),
                    "elapsed": f"{time.perf_counter() - started:.1f}s",
                })

            sampled_video, sampled_audio = sampler_module.sample_block_swap(
                native_model=native_runtime,
                positive=positive,
                video_template=video_latent,
                audio_template=audio_latent,
                steps=steps,
                frame_rate=frame_rate,
                seed=seed,
                causal_temporal_positioning=False,
                working_set_trim_interval=15,
                cancel_event=cancel_event,
                progress_callback=sampler_progress,
            )

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 84, "Loading audio VAE for decode")
            audio_vae = self._load_vae(
                str(Path(settings["audio_vae_path"]).expanduser()),
                audio=True,
            )
            self._report(progress, started, 85, "Decoding audio with the separate audio VAE")
            with torch.inference_mode():
                audio_decoded = audio_vae.decode(sampled_audio["samples"])
            audio_waveform = audio_decoded.movedim(-1, 1).to(device="cpu")
            audio_sample_rate = int(audio_vae.first_stage_model.output_sample_rate)
            self._output_dir.mkdir(parents=True, exist_ok=True)
            del audio_decoded, audio_vae
            audio_vae = None
            gc.collect()
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 91, "Decoding video with ComfyUI's native VAE wrapper")
            # I2V keeps the proven ComfyUI VAE decode path. The standalone
            # runtime currently requires the complete 2.3 GiB weight set on
            # CUDA, while ComfyUI manages VAE placement and chunked I/O.
            # This is NOT tiled decoding; it is the same normal VAE.decode()
            # path used by the original working I2V implementation.
            video_vae = self._load_comfy_video_vae(
                str(Path(settings["video_vae_path"]).expanduser())
            )
            with torch.inference_mode():
                video_images = video_vae.decode(sampled_video["samples"])
            video_path = self._output_dir / f"{output_id}.mp4"
            self._save_video(
                video_images,
                audio_waveform,
                audio_sample_rate,
                frame_rate,
                video_path,
            )
            del video_images
            # ComfyUI's VAE wrapper has no close() method; release it by
            # dropping the reference.
            del video_vae
            video_vae = None
            gc.collect()
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()

            self._check_cancelled(cancel_event, cancelled_error)
            elapsed = time.perf_counter() - started
            self._report(progress, started, 100, f"Completed in {elapsed:.1f}s", step=f"{steps}/{steps}", block="48/48")
            return {
                "video_url": f"/outputs/{video_path.name}",
                "audio_url": None,
                "elapsed": elapsed,
                "width": width,
                "height": height,
                "frames": frames,
                "frame_rate": frame_rate,
                "duration_seconds": (frames - 1) / frame_rate,
                "seed": seed,
            }
        except Exception:
            for path in (video_path, audio_path):
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise
        finally:
            llm = getattr(gemma_handle, "llm", None) if gemma_handle is not None else None
            close_llm = getattr(llm, "close", None)
            if callable(close_llm):
                try:
                    close_llm()
                except Exception:
                    pass
            if video_vae is not None:
                close_video_vae = getattr(video_vae, "close", None)
                if callable(close_video_vae):
                    try:
                        close_video_vae()
                    except Exception:
                        pass
            del gemma_handle, audio_vae, video_vae
            del video_latent, audio_latent, sampled_video, sampled_audio, gguf_handle
            gc.collect()
            try:
                comfy.model_management.unload_all_models()
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
