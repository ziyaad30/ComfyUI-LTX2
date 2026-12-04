from __future__ import annotations

import importlib
import json
import logging
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
SETTINGS_PATH = ROOT / "gemma_cache_settings.json"

DEFAULT_SETTINGS = {
    "gguf_path": r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\ltx-2.3-22b-distilled-1.1-Q3_K_S.gguf",
    "audio_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_audio_vae.safetensors",
}

app = Flask(__name__)
app.logger.setLevel(logging.WARNING)
STATE_LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "status": "idle",
    "stage": "Ready",
    "detail": "Uses dummy 480x480 latents; no video, audio, Gemma, or VAE generation.",
    "percent": 0,
    "elapsed_seconds": 0.0,
    "report": None,
}
CANCEL_EVENT: threading.Event | None = None
WORKER: threading.Thread | None = None

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 Block Prefetch Test</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:26px 16px}.wrap{max-width:850px;margin:auto}
.panel{background:#191f29;border:1px solid #303a49;border-radius:12px;padding:18px;margin:14px 0}
h1{font-size:24px;margin:0 0 8px}.sub,.note{color:#aab6c5;line-height:1.5}
.note{font-size:12px}.path{font:12px Consolas,monospace;overflow-wrap:anywhere;color:#c9d6e5}
button{border:0;border-radius:8px;padding:12px 16px;font-weight:700;cursor:pointer;margin:6px 8px 6px 0}
#run{background:#d8e5f6;color:#17202c}#stop{background:#a93636;color:white}
button:disabled{opacity:.45;cursor:not-allowed}
.track{height:13px;background:#0d1117;border:1px solid #354154;border-radius:99px;overflow:hidden;margin:12px 0 8px}
#bar{height:100%;width:0;background:#69a7f8;transition:width .2s}
.meta{display:flex;justify-content:space-between;gap:12px;font-size:13px;color:#c9d6e5;font-variant-numeric:tabular-nums}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:14px;border-radius:8px;min-height:90px}
</style>
</head>
<body><main class="wrap">
<h1>LTX-2.3 · Block Prefetch Benchmark</h1>
<p class="sub">Compares the existing sequential block loader against a debug-only double-buffered CUDA prefetch path. The production/Beta sampler is not modified.</p>
<section class="panel">
<strong>Workload</strong>
<p class="note">Dummy 480 × 480 video latents · 3.00 seconds · 24 FPS · 73 aligned frames · 10 temporal latent frames · 4 sampling steps · 48 transformer blocks per step. Dummy AV conditioning is used; the actual distilled GGUF supplies the block weights. Gemma and both VAEs are not loaded.</p>
<p class="note">The benchmark runs sequential first, then overlapped prefetch. The prefetch path uses two reusable staging pools, pinned host buffers, and a separate CUDA transfer stream. It does not change transformer math.</p>
<p class="path" id="model-path">Reading configured GGUF path…</p>
<button id="run" type="button" onclick="startTest()">Run comparison</button>
<button id="stop" type="button" onclick="stopTest()" disabled>STOP TEST</button>
</section>
<section class="panel" aria-live="polite">
<strong id="stage">Ready</strong>
<div class="track"><div id="bar"></div></div>
<div class="meta"><span id="percent">0%</span><span id="elapsed">00:00:00</span></div>
<p class="note" id="detail">Waiting to start.</p>
</section>
<section class="panel">
<strong>Compact report</strong>
<pre id="report">Ready. No model has been loaded.</pre>
<button type="button" onclick="navigator.clipboard.writeText(document.getElementById('report').textContent)">Copy all</button>
</section>
</main>
<script>
let poller=null;
function hms(value){
  const n=Math.max(0,Math.floor(Number(value)||0));
  return [Math.floor(n/3600),Math.floor((n%3600)/60),n%60].map(v=>String(v).padStart(2,'0')).join(':');
}
function render(s){
  document.getElementById('stage').textContent=s.stage||s.status||'Working';
  document.getElementById('detail').textContent=s.detail||'';
  document.getElementById('bar').style.width=(s.percent||0)+'%';
  document.getElementById('percent').textContent=(s.percent||0).toFixed?s.percent.toFixed(1)+'%':(s.percent||0)+'%';
  document.getElementById('elapsed').textContent=hms(s.elapsed_seconds);
  if(s.report) document.getElementById('report').textContent=JSON.stringify(s.report,null,2);
  const active=['starting','running','stopping'].includes(s.status);
  document.getElementById('run').disabled=active;
  document.getElementById('stop').disabled=!active;
  if(!active&&poller){clearInterval(poller);poller=null;}
}
async function refresh(){
  try{const r=await fetch('/api/status');render(await r.json());}
  catch(e){document.getElementById('detail').textContent='Status request failed: '+String(e);}
}
async function startTest(){
  document.getElementById('report').textContent='Starting benchmark…';
  const r=await fetch('/api/run',{method:'POST'});
  const d=await r.json();
  if(!r.ok){document.getElementById('report').textContent=JSON.stringify(d,null,2);return;}
  await refresh();
  if(!poller)poller=setInterval(refresh,500);
}
async function stopTest(){
  document.getElementById('stop').disabled=true;
  document.getElementById('detail').textContent='Stop requested. Waiting for the current safe block boundary…';
  await fetch('/api/stop',{method:'POST'});
  await refresh();
}
fetch('/api/status').then(r=>r.json()).then(s=>{
  document.getElementById('model-path').textContent=s.gguf_path||'GGUF path not configured';
  render(s);
  if(['starting','running','stopping'].includes(s.status)&&!poller)poller=setInterval(refresh,500);
});
</script>
</body></html>"""


def load_settings() -> dict[str, str]:
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_PATH.is_file():
        try:
            values = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(values, dict):
                for key in settings:
                    if values.get(key):
                        settings[key] = str(values[key]).strip()
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def update_state(**values: Any) -> None:
    with STATE_LOCK:
        STATE.update(values)
        started = STATE.get("_started_at")
        if started is not None:
            STATE["elapsed_seconds"] = round(time.perf_counter() - started, 1)


def read_state() -> dict[str, Any]:
    with STATE_LOCK:
        result = {key: value for key, value in STATE.items() if not key.startswith("_")}
        started = STATE.get("_started_at")
    if started is not None and result.get("status") in {"starting", "running", "stopping"}:
        result["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    result["gguf_path"] = load_settings()["gguf_path"]
    return result


def _load_private_modules():
    package_name = "_ltx2_studio_gemma_cache_core"
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(REPO_ROOT)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    prefix = package_name + "."
    sampler = importlib.import_module(prefix + "gemma_cache_sampler_v23")
    gguf_module = importlib.import_module(prefix + "studio.gemma_cache_runtime.gguf_mmap_v23")
    runtime = importlib.import_module(prefix + "studio.standalone_runtime.runtime_model")
    return sampler, gguf_module, runtime


def _audio_latent_geometry(path: str, frames: int, fps: float) -> tuple[int, int]:
    """Mirror StandaloneAudioVAE -> AudioVAE -> CausalAudioAutoencoder config handling."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
    raw_config = metadata.get("config")
    if not raw_config:
        raise ValueError("Audio VAE checkpoint is missing config metadata.")
    config = json.loads(raw_config) if isinstance(raw_config, str) else raw_config
    audio_config = config.get("audio_vae")
    if not isinstance(audio_config, dict):
        raise ValueError("Audio VAE metadata is missing config.audio_vae.")

    # Exact config paths/defaults used by CausalAudioAutoencoder.__init__.
    model_config = audio_config.get("model", {}).get("params", {})
    sample_rate = int(model_config.get("sampling_rate", audio_config.get("sampling_rate", 16000)))
    encoder_config = model_config.get("encoder", model_config.get("ddconfig", {}))
    mel_bins = int(encoder_config.get("mel_bins", 64))
    mel_hop_length = int(
        audio_config.get("preprocessing", {}).get("stft", {}).get("hop_length", 160)
    )

    # Exact latent-rate contract used by AudioVAE.latents_per_second and
    # AudioVAE.num_of_latents_from_frames in the production Studio engine.
    latents_per_second = sample_rate / mel_hop_length / 4
    latent_frames = round((float(frames) / float(fps)) * latents_per_second)
    frequency_bins = mel_bins // 4
    if latent_frames < 1 or frequency_bins != 16:
        raise ValueError(
            "Unexpected audio latent geometry from repository config: "
            f"time={latent_frames}, frequency={frequency_bins}; expected 16 frequency bins."
        )
    return latent_frames, frequency_bins


class PinnedAsyncStagingPool:
    """One reusable GPU block buffer plus pinned CPU source buffers for async H2D copies."""

    def __init__(self, base_pool_type, cancel_event):
        import torch

        self._base = base_pool_type()
        self._torch = torch
        self._cancel_event = cancel_event
        self._host_slots: dict[str, Any] = {}
        self.host_pinned_bytes = 0

    @property
    def allocations(self):
        return self._base.allocations

    @property
    def reuses(self):
        return self._base.reuses

    @property
    def reserved_bytes(self):
        return self._base.reserved_bytes

    def _check_cancelled(self):
        if self._cancel_event.is_set():
            raise RuntimeError("BLOCK_PREFETCH_CANCELLED")

    def _host_slot(self, key: str, shape: tuple[int, ...], dtype):
        torch = self._torch
        slot = self._host_slots.get(key)
        if slot is None or tuple(slot.shape) != tuple(shape) or slot.dtype != dtype:
            pinned = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            self._host_slots[key] = pinned
            self.host_pinned_bytes += pinned.numel() * pinned.element_size()
            return pinned
        return slot

    def dense(self, reader, name, shape, dtype=None):
        torch = self._torch
        self._check_cancelled()
        info, host = self._base._mapped_host_values(reader, name)
        key = ".".join(name.split(".")[2:])
        shape = tuple(int(x) for x in shape)
        pinned = self._host_slot(key, shape, host.dtype)
        pinned.copy_(host.reshape(shape))
        target = self._base._slot(key, shape, dtype or torch.float32)
        target.copy_(pinned, non_blocking=True)
        return target, target.numel() * target.element_size()

    def quantized(self, reader, name):
        import numpy as np
        import warnings
        torch = self._torch
        self._check_cancelled()
        info = reader.tensor_info(name)
        mapped = np.asarray(reader.tensor_data(name))
        if not mapped.flags.c_contiguous:
            raise RuntimeError(f"{name}: mmap tensor storage is not C-contiguous")
        raw = mapped.view(np.uint8).reshape(-1)
        if raw.nbytes != info.nbytes:
            raise RuntimeError(f"{name}: mmap byte view size mismatch")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            host = torch.from_numpy(raw)
        key = ".".join(name.split(".")[2:])
        shape = (info.nbytes,)
        pinned = self._host_slot(key, shape, torch.uint8)
        pinned.copy_(host)
        target = self._base._slot(key, shape, torch.uint8)
        target.copy_(pinned, non_blocking=True)
        return target, info.nbytes

    def release(self):
        self._host_slots.clear()
        self._base.release()


class DoubleBufferedPrefetch:
    """Two independent staging pools with next-block copies on a dedicated CUDA stream."""

    def __init__(self, sampler, reader, cancel_event):
        import torch

        self.torch = torch
        self.reader = reader
        self.cancel_event = cancel_event
        self.original_block_type = sampler.BlockSwapGGUFBlockWeights
        self.base_pool_type = sampler.ReusableBlockStagingPool
        self.stream = torch.cuda.Stream(device=torch.cuda.current_device())
        self.pools = [
            PinnedAsyncStagingPool(self.base_pool_type, cancel_event),
            PinnedAsyncStagingPool(self.base_pool_type, cancel_event),
        ]
        self.pending: dict[int, dict[str, Any]] = {}
        self.last_compute_event: dict[int, Any] = {}
        self.transfer_events: list[tuple[Any, Any]] = []
        self.metrics = {
            "blocks_prefetched": 0,
            "blocks_ready_before_use": 0,
            "blocks_still_transferring_at_use": 0,
            "prefetch_host_stage_seconds": 0.0,
            "prefetch_bytes": 0,
        }
        self._released = False

    @property
    def allocations(self):
        return sum(pool.allocations for pool in self.pools)

    @property
    def reserved_bytes(self):
        return sum(pool.reserved_bytes for pool in self.pools)

    @property
    def host_pinned_bytes(self):
        return sum(pool.host_pinned_bytes for pool in self.pools)

    def _enqueue(self, block_index: int, slot_index: int, wait_for=None):
        if self.cancel_event.is_set():
            return
        torch = self.torch
        pool = self.pools[slot_index]
        started = time.perf_counter()
        with torch.cuda.stream(self.stream):
            if wait_for is not None:
                self.stream.wait_event(wait_for)
            transfer_start = torch.cuda.Event(enable_timing=True)
            transfer_end = torch.cuda.Event(enable_timing=True)
            ready = torch.cuda.Event()
            transfer_start.record(self.stream)
            block = self.original_block_type(self.reader, block_index, pool)
            transfer_end.record(self.stream)
            ready.record(self.stream)
        self.pending[block_index] = {
            "block": block,
            "slot": slot_index,
            "ready": ready,
            "start": transfer_start,
            "end": transfer_end,
        }
        self.transfer_events.append((transfer_start, transfer_end))
        self.metrics["blocks_prefetched"] += 1
        self.metrics["prefetch_host_stage_seconds"] += time.perf_counter() - started
        self.metrics["prefetch_bytes"] += int(block.staged_bytes)

    def make_block(self, reader, block_index, _pool_sentinel):
        torch = self.torch
        if block_index not in self.pending:
            if block_index != 0:
                raise RuntimeError(f"Prefetch pipeline lost block {block_index}.")
            self._enqueue(block_index, 0)
        item = self.pending.pop(block_index)
        if block_index > 0:
            if item["ready"].query():
                self.metrics["blocks_ready_before_use"] += 1
            else:
                self.metrics["blocks_still_transferring_at_use"] += 1
        torch.cuda.current_stream().wait_event(item["ready"])
        block = item["block"]
        original_forward = block.forward
        slot_index = int(item["slot"])

        def forward_with_prefetch(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            self._after_forward(block_index, slot_index)
            return output

        block.forward = forward_with_prefetch
        return block

    def _after_forward(self, block_index: int, slot_index: int):
        if self.cancel_event.is_set() or block_index >= 47:
            return
        torch = self.torch
        compute_done = torch.cuda.Event()
        compute_done.record(torch.cuda.current_stream())
        self.last_compute_event[slot_index] = compute_done
        next_slot = 1 - slot_index
        wait_for = self.last_compute_event.get(next_slot)
        self._enqueue(block_index + 1, next_slot, wait_for=wait_for)

    def release(self):
        if self._released:
            return
        self._released = True
        try:
            self.stream.synchronize()
            self.torch.cuda.synchronize()
        except Exception:
            pass
        for item in self.pending.values():
            try:
                item["block"].release()
            except Exception:
                pass
        self.pending.clear()
        for pool in self.pools:
            pool.release()

    def report_metrics(self) -> dict[str, Any]:
        transfer_ms = 0.0
        for start, end in self.transfer_events:
            try:
                transfer_ms += float(start.elapsed_time(end))
            except Exception:
                pass
        return {
            **self.metrics,
            "prefetch_transfer_ms_total": round(transfer_ms, 1),
            "prefetch_host_stage_seconds": round(self.metrics["prefetch_host_stage_seconds"], 2),
            "gpu_staging_pool_mb": round(self.reserved_bytes / (1024 * 1024), 1),
            "pinned_host_pool_mb": round(self.host_pinned_bytes / (1024 * 1024), 1),
            "ready_before_use_percent": round(
                100.0 * self.metrics["blocks_ready_before_use"] /
                max(1, self.metrics["blocks_prefetched"] - 1), 1
            ),
        }


def run_benchmark(settings: dict[str, str], cancel_event: threading.Event):
    import gc
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This test has no CPU fallback.")
    gguf_path = Path(settings["gguf_path"]).expanduser()
    audio_vae_path = Path(settings["audio_vae_path"]).expanduser()
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF checkpoint not found: {gguf_path}")
    if not audio_vae_path.is_file():
        raise FileNotFoundError(f"Audio VAE checkpoint not found: {audio_vae_path}")

    sampler, gguf_module, runtime_module = _load_private_modules()
    handle = None
    controller = None
    original_pool_type = sampler.ReusableBlockStagingPool
    original_block_type = sampler.BlockSwapGGUFBlockWeights
    report: dict[str, Any] = {
        "test_id": "LTX23-BLOCK-PREFETCH-001",
        "result": "RUNNING",
        "workload": {
            "video_resolution": "480x480",
            "duration_seconds": 3.0,
            "fps": 24,
            "frames": 73,
            "video_latent_shape": [1, 128, 10, 15, 15],
            "steps": 4,
            "blocks_per_run": 192,
        },
        "disk_writes": 0,
        "production_files_modified": False,
    }
    try:
        update_state(stage="Mapping checkpoint", percent=1, detail="Opening the configured distilled GGUF; no model weights are copied yet.")
        handle = gguf_module.LTX23GGUFHandle(str(gguf_path))
        schema = sampler.validate_checkpoint_schema(handle)
        audio_time, audio_frequency = _audio_latent_geometry(str(audio_vae_path), 73, 24.0)
        report["checkpoint_blocks_validated"] = int(schema["blocks_ok"])
        report["audio_latent_shape"] = [1, 8, audio_time, audio_frequency]
        update_state(stage="Preparing dummy latents", percent=3, detail="Creating CPU dummy AV latents and 1024-token dummy conditioning.")

        video_template = {
            "samples": torch.zeros((1, 128, 10, 15, 15), dtype=torch.float32, device="cpu"),
            "downscale_ratio_spacial": 32,
        }
        audio_template = {
            "samples": torch.zeros((1, 8, audio_time, audio_frequency), dtype=torch.float32, device="cpu"),
            "type": "audio",
        }
        context = torch.zeros((1, 1024, 6144), dtype=torch.float32, device="cpu")
        attention_mask = torch.ones((1, 1024), dtype=torch.bool, device="cpu")
        positive = [(context, {"attention_mask": attention_mask})]
        runtime_model = runtime_module.LTX2RuntimeModel(trim_interval_blocks=15)
        native_model = runtime_module.LTX2NativeRuntime(
            runtime_model, handle, "Debug-only block prefetch benchmark"
        )

        def run_phase(name: str, percent_start: float, percent_span: float):
            phase_started = time.perf_counter()

            def progress(event):
                pct = percent_start + (float(event.get("percent", 0.0)) / 100.0) * percent_span
                update_state(
                    stage=f"{name} · step {event.get('step', '—')} · block {event.get('block', '—')}",
                    percent=round(pct, 1),
                    detail=str(event.get("label", "Processing transformer blocks")),
                )

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            output = sampler.sample_block_swap(
                native_model=native_model,
                positive=positive,
                video_template=video_template,
                audio_template=audio_template,
                frame_rate=24.0,
                seed=123456,
                causal_temporal_positioning=False,
                working_set_trim_interval=0,
                cancel_event=cancel_event,
                progress_callback=progress,
                steps=4,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - phase_started
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            video_cpu = output[0]["samples"].detach().to(device="cpu")
            audio_cpu = output[1]["samples"].detach().to(device="cpu")
            del output
            return {
                "elapsed_seconds": round(elapsed, 2),
                "peak_cuda_allocated_mb": round(peak_mb, 1),
                "video_output": video_cpu,
                "audio_output": audio_cpu,
            }

        if cancel_event.is_set():
            raise sampler.LTX2GenerationCancelled("Stopped before sequential baseline.")
        update_state(status="running", stage="Sequential baseline", percent=4, detail="Running the existing synchronous/reused-buffer path first.")
        baseline = run_phase("Sequential baseline", 4, 44)
        report["sequential"] = {
            "elapsed_seconds": baseline["elapsed_seconds"],
            "peak_cuda_allocated_mb": baseline["peak_cuda_allocated_mb"],
        }
        if cancel_event.is_set():
            raise sampler.LTX2GenerationCancelled("Stopped after sequential baseline.")

        # Keep this transition visible long enough for the browser's 500 ms
        # status poll to display it before prefetch progress replaces the label.
        update_state(
            stage="BASELINE COMPLETE — STARTING PREFETCH TEST",
            percent=49.5,
            detail=(
                f"Sequential baseline finished in {baseline['elapsed_seconds']:.2f}s. "
                "Next: DOUBLE-BUFFERED PREFETCH with two staging pools and a dedicated CUDA stream."
            ),
        )
        if cancel_event.wait(2.0):
            raise sampler.LTX2GenerationCancelled("Stopped between baseline and prefetch.")

        del video_template, audio_template, context, attention_mask, positive
        gc.collect()
        torch.cuda.empty_cache()

        # Recreate identical dummy inputs for the second run.
        video_template = {
            "samples": torch.zeros((1, 128, 10, 15, 15), dtype=torch.float32, device="cpu"),
            "downscale_ratio_spacial": 32,
        }
        audio_template = {
            "samples": torch.zeros((1, 8, audio_time, audio_frequency), dtype=torch.float32, device="cpu"),
            "type": "audio",
        }
        context = torch.zeros((1, 1024, 6144), dtype=torch.float32, device="cpu")
        attention_mask = torch.ones((1, 1024), dtype=torch.bool, device="cpu")
        positive = [(context, {"attention_mask": attention_mask})]

        if cancel_event.is_set():
            raise sampler.LTX2GenerationCancelled("Stopped before overlapped prefetch.")
        controller = DoubleBufferedPrefetch(sampler, handle, cancel_event)
        sampler.ReusableBlockStagingPool = lambda: controller
        sampler.BlockSwapGGUFBlockWeights = controller.make_block
        try:
            update_state(stage="Overlapped prefetch", percent=50, detail="Double-buffered run starting; next block transfers on a separate CUDA stream.")
            prefetched = run_phase("Overlapped prefetch", 50, 44)
        finally:
            sampler.ReusableBlockStagingPool = original_pool_type
            sampler.BlockSwapGGUFBlockWeights = original_block_type
            controller.release()

        video_diff = float((baseline["video_output"] - prefetched["video_output"]).abs().max().item())
        audio_diff = float((baseline["audio_output"] - prefetched["audio_output"]).abs().max().item())
        numerically_equal = bool(
            torch.allclose(baseline["video_output"], prefetched["video_output"], rtol=1e-4, atol=1e-4)
            and torch.allclose(baseline["audio_output"], prefetched["audio_output"], rtol=1e-4, atol=1e-4)
        )
        speedup = (
            (baseline["elapsed_seconds"] - prefetched["elapsed_seconds"]) /
            max(0.001, baseline["elapsed_seconds"])
        ) * 100.0
        benchmark_result = (
            "FAIL" if not numerically_equal
            else "PASS" if speedup > 1.0
            else "NO_SPEEDUP"
        )
        report.update({
            "result": benchmark_result,
            "sequential": report["sequential"],
            "prefetch_faster": speedup > 1.0,
            "overlapped": {
                "elapsed_seconds": prefetched["elapsed_seconds"],
                "peak_cuda_allocated_mb": prefetched["peak_cuda_allocated_mb"],
                **controller.report_metrics(),
            },
            "speed_change_percent": round(speedup, 1),
            "video_max_abs_difference": video_diff,
            "audio_max_abs_difference": audio_diff,
            "outputs_numerically_equal": numerically_equal,
            "total_seconds": round(
                report["sequential"]["elapsed_seconds"] + prefetched["elapsed_seconds"], 2
            ),
        })
        update_state(
            status="completed",
            stage="Benchmark completed",
            percent=100,
            detail=f"Numerical parity: {numerically_equal}. Speed change: {speedup:+.1f}%.",
            report=report,
        )
        return report
    finally:
        sampler.ReusableBlockStagingPool = original_pool_type
        sampler.BlockSwapGGUFBlockWeights = original_block_type
        if controller is not None:
            controller.release()
        if handle is not None:
            close = getattr(handle, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        gc.collect()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


def worker(cancel_event: threading.Event):
    started = time.perf_counter()
    settings = load_settings()
    try:
        if not cancel_event.is_set():
            update_state(status="running", stage="Starting", percent=0, detail="Checking CUDA and model paths.")
        report = run_benchmark(settings, cancel_event)
        report["total_seconds"] = round(time.perf_counter() - started, 2)
        update_state(status="completed", stage="Benchmark completed", percent=100, report=report)
    except Exception as exc:
        cancelled = "CANCELLED" in str(exc) or type(exc).__name__ == "LTX2GenerationCancelled"
        report = {
            "test_id": "LTX23-BLOCK-PREFETCH-001",
            "result": "ABORTED" if cancelled else "ERROR",
            "error": "Test stopped at a safe block boundary." if cancelled else f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 2),
            "disk_writes": 0,
            "production_files_modified": False,
        }
        update_state(
            status="cancelled" if cancelled else "failed",
            stage="Test stopped" if cancelled else "Test failed",
            detail=report["error"],
            report=report,
        )


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/status")
def api_status():
    return jsonify(read_state())


@app.post("/api/run")
def api_run():
    global CANCEL_EVENT, WORKER
    with STATE_LOCK:
        if STATE.get("status") in {"starting", "running", "stopping"}:
            return jsonify({"error": "A block benchmark is already running."}), 409
        CANCEL_EVENT = threading.Event()
        STATE.clear()
        STATE.update({
            "_started_at": time.perf_counter(),
            "status": "starting",
            "stage": "Starting",
            "detail": "Preparing the isolated block benchmark.",
            "percent": 0,
            "elapsed_seconds": 0.0,
            "report": None,
        })
        WORKER = threading.Thread(
            target=worker,
            args=(CANCEL_EVENT,),
            daemon=True,
            name="ltx23-debug-block-prefetch",
        )
        WORKER.start()
    return jsonify({"started": True})


@app.post("/api/stop")
def api_stop():
    with STATE_LOCK:
        event = CANCEL_EVENT
        if event is None or STATE.get("status") not in {"starting", "running", "stopping"}:
            return jsonify({"stopping": False, "status": STATE.get("status", "idle")})
        event.set()
        STATE["status"] = "stopping"
        STATE["stage"] = "Stop requested"
        STATE["detail"] = "Waiting for the current safe block boundary and releasing CUDA staging buffers."
    return jsonify({"stopping": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7863, threaded=True, debug=False)
