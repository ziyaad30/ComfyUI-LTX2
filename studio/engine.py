from __future__ import annotations

import gc
import importlib
import logging
import math
import os
import sys
import time
import uuid
import wave
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable

log = logging.getLogger("LTX2Studio")


class LTX2StudioEngine:
    """Standalone Studio runner for the existing Beta-parity block-swap AV sampler."""

    def __init__(self) -> None:
        self._message = "Checking CUDA and configured model files."
        self._ready = False
        self._repo_root = Path(__file__).resolve().parents[1]
        self._output_dir = Path(__file__).resolve().parent / "outputs"

    def _configure_imports(self, settings: dict[str, Any]) -> None:
        comfy_root = Path(str(settings.get("comfyui_root", "")).strip()).expanduser()
        if not comfy_root.is_dir():
            raise FileNotFoundError(f"ComfyUI root does not exist: {comfy_root}")
        comfy_root_text = str(comfy_root.resolve())
        if comfy_root_text not in sys.path:
            sys.path.insert(0, comfy_root_text)

        # Load this repository's modules under a private package name. This keeps
        # their relative imports working without importing/registering ComfyUI nodes.
        package_name = "_ltx2_studio_core"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(self._repo_root)]
            package.__package__ = package_name
            sys.modules[package_name] = package

    def _core(self, name: str):
        return importlib.import_module(f"_ltx2_studio_core.{name}")

    def _validate_settings(self, settings: dict[str, Any]) -> None:
        required = (
            "gguf_path",
            "gemma_model_path",
            "connector_path",
            "video_vae_path",
            "audio_vae_path",
        )
        missing = [key for key in required if not str(settings.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Missing model paths: {', '.join(missing)}")

        for key in required:
            path = Path(str(settings[key])).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"{key} not found: {path}")

        self._configure_imports(settings)

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. CPU inference fallback is disabled.")

        from llama_cpp import llama_cpp as binding
        if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
            raise RuntimeError(
                "The installed llama-cpp-python build is missing "
                "llama_get_gemma3_layer_outputs."
            )

        import av
        import comfy.model_management
        import comfy.sd
        import comfy.utils
        import gguf
        import safetensors

        del av, comfy, gguf, safetensors

    def is_ready(self, settings: dict[str, Any] | None = None) -> bool:
        if settings is None:
            self._ready = False
            self._message = "Model paths have not been checked."
            return False
        try:
            self._validate_settings(settings)
            self._ready = True
            self._message = (
                "Ready · CUDA and all model files verified. Models load when you click Generate."
            )
        except Exception as exc:
            self._ready = False
            self._message = f"{type(exc).__name__}: {exc}"
        return self._ready

    def status_message(self) -> str:
        return self._message

    @staticmethod
    def _check_cancelled(cancel_event, cancelled_error) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise cancelled_error("Generation interrupted by user")

    @staticmethod
    def _report(progress, started, percent, label, step="—", block="—") -> None:
        progress({
            "percent": float(percent),
            "label": label,
            "step": step,
            "block": block,
            "elapsed": f"{time.perf_counter() - started:.1f}s",
        })

    def _load_vae(self, path: str, audio: bool):
        if not audio:
            raise RuntimeError("Video VAE must use the standalone Studio implementation.")
        runtime = self._core("studio.standalone_audio_vae.runtime")
        vae = runtime.StandaloneAudioVAE(path, device="cuda")
        latent_channels = vae.latent_channels
        if latent_channels != 8:
            vae.close()
            raise RuntimeError(
                f"Audio VAE latent channels {latent_channels}; expected 8."
            )
        if vae.latent_dim != 2:
            vae.close()
            raise RuntimeError(
                f"Audio VAE latent rank {vae.latent_dim}; expected 2."
            )
        if not hasattr(vae.first_stage_model, "num_of_latents_from_frames"):
            vae.close()
            raise RuntimeError(
                "Audio VAE does not expose num_of_latents_from_frames()."
            )
        return vae

    def _load_video_vae(self, path: str):
        runtime = self._core("studio.standalone_video_vae.runtime")
        vae = runtime.StandaloneVideoVAE(path)
        vae.downscale_index_formula = (8, 32, 32)
        return vae

    @staticmethod
    def _save_audio(waveform, sample_rate: int, path: Path) -> None:
        import numpy as np
        import torch

        audio = waveform.detach().to(device="cpu", dtype=torch.float32)
        if audio.ndim != 3 or audio.shape[0] < 1:
            raise RuntimeError(f"Unexpected decoded audio shape: {tuple(audio.shape)}")
        audio = audio[0].transpose(0, 1).contiguous().numpy()
        if audio.shape[1] < 1:
            raise RuntimeError("Audio VAE returned no audio channels.")
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setnchannels(int(pcm.shape[1]))
            output.setsampwidth(2)
            output.setframerate(int(sample_rate))
            output.writeframes(pcm.tobytes())
        del audio, pcm, torch

    @staticmethod
    def _save_video(images, audio_waveform, audio_sample_rate: int, frame_rate: float, path: Path) -> None:
        import torch
        from comfy_api.latest import InputImpl, Types

        frames = images.detach().to(device="cpu", dtype=torch.float32)
        if frames.ndim == 5:
            frames = frames[0]
        if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
            raise RuntimeError(
                "Video VAE returned an unsupported image tensor shape: "
                f"{tuple(frames.shape)}"
            )

        waveform = audio_waveform.detach().to(device="cpu", dtype=torch.float32)
        if waveform.ndim != 3:
            raise RuntimeError(
                f"Audio VAE returned an unsupported waveform shape: {tuple(waveform.shape)}"
            )

        audio = {
            "waveform": waveform,
            "sample_rate": int(audio_sample_rate),
        }
        video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=frames,
                audio=audio,
                frame_rate=Fraction(str(float(frame_rate))).limit_denominator(1001),
            )
        )
        video.save_to(
            str(path),
            format=Types.VideoContainer("mp4"),
            codec=Types.VideoCodec("h264"),
            crf=18,
            preset="ultrafast",
        )
        del frames, waveform, audio, video, torch

    def generate(
        self,
        payload: dict[str, Any],
        settings: dict[str, Any],
        progress: Callable[[dict[str, Any]], None],
        cancel_event,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self._validate_settings(settings)

        import torch
        import comfy.model_management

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
            self._report(progress, started, 84, "Decoding audio with the separate audio VAE")
            with torch.inference_mode():
                audio_decoded = audio_vae.decode(sampled_audio["samples"])
            # AudioVAE.decode() already returns channel-first [batch, channels, samples].
            # Keep this layout for VideoComponents; moving the sample axis here
            # makes the channel count equal to the waveform length and breaks PyAV.
            audio_waveform = audio_decoded.to(device="cpu")
            audio_sample_rate = int(audio_vae.first_stage_model.output_sample_rate)
            self._output_dir.mkdir(parents=True, exist_ok=True)
            del audio_decoded
            audio_vae.close()
            del audio_vae
            audio_vae = None
            gc.collect()
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 91, "Loading and decoding video VAE")
            video_vae = self._load_video_vae(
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
            video_vae.close()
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
            if audio_vae is not None:
                try:
                    audio_vae.close()
                except Exception:
                    pass
            if video_vae is not None:
                try:
                    video_vae.close()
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
