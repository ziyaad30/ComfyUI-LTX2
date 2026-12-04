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
    "detail": "Uses dummy 640x360 (16:9) latents; no video, audio, Gemma, or VAE generation.",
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
<p class="sub">Compares the existing sequential block loader against a debug-only single-GPU-pool asynchronous host-prefetch path. The production/Beta sampler is not modified.</p>
<section class="panel">
<strong>Workload</strong>
<p class="note">Dummy 640 × 360 (16:9) video · 3.00 seconds · 24 FPS · 73 frames · edge-padded to 640 × 384 for VAE alignment · latent grid 20 × 12 (240 tokens) · 4 sampling steps · 48 transformer blocks per step. This is close to the 225-token 480 × 480 workload. Dummy AV conditioning is used; the actual distilled GGUF supplies the block weights. Gemma and both VAEs are not loaded.</p>
<p class="note">The benchmark runs sequential first, then overlapped prefetch. The prefetch path uses one reusable GPU staging pool and one bounded (maximum 256 MiB) pinned host buffer set. It reads the next block into pinned RAM on a worker thread while the current block computes, then transfers into the single GPU pool after the current block finishes. It does not change transformer math.</p>
<p class="path" id="model-path">Reading configured GGUF path…</p>
<button id="preflight" type="button" onclick="preflightTest()">Quick preflight (no model/GPU)</button>\n<button id="run" type="button" onclick="startTest()">Run comparison</button>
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
async function preflightTest(){
  document.getElementById('report').textContent='Running quick host-buffer preflight…';
  const r=await fetch('/api/preflight',{method:'POST'});
  const d=await r.json();
  document.getElementById('report').textContent=JSON.stringify(d,null,2);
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


class SinglePoolPrefetch:
    """One GPU staging pool; one bounded pinned host buffer set; CPU prefetch overlaps GPU compute."""

    MAX_PINNED_BYTES = 256 * 1024 * 1024

    class Batch:
        def __init__(self, owner):
            self.owner = owner
            self.copies = []
            self.staged_bytes = 0

        def _host_slot(self, key, shape, dtype):
            torch = self.owner.torch
            shape = tuple(int(x) for x in shape)
            slot = self.owner.host_slots.get(key)
            if slot is None or tuple(slot.shape) != shape or slot.dtype != dtype:
                # This buffer is written by the background prefetch thread. Allocate it\n                # outside inference mode so cross-thread copy_ is always legal.\n                with torch.inference_mode(False):\n                    pinned = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)\n                if torch.is_inference(pinned):\n                    raise RuntimeError("Pinned host staging buffer was unexpectedly created as an inference tensor.")
                size = pinned.numel() * pinned.element_size()
                if self.owner.host_pinned_bytes + size > self.owner.MAX_PINNED_BYTES:
                    raise MemoryError(
                        "Pinned prefetch buffer would exceed the 256 MiB safety limit."
                    )
                self.owner.host_slots[key] = pinned
                self.owner.host_pinned_bytes += size
                return pinned
            return slot

        def dense(self, reader, name, shape, dtype=None):
            torch = self.owner.torch
            info, host = self.owner.base_pool._mapped_host_values(reader, name)
            key = ".".join(name.split(".")[2:])
            shape = tuple(int(x) for x in shape)
            pinned = self._host_slot(key, shape, host.dtype)
            pinned.copy_(host.reshape(shape))
            target = self.owner.base_pool._slot(key, shape, dtype or torch.float32)
            self.copies.append((target, pinned))
            size = target.numel() * target.element_size()
            self.staged_bytes += size
            return target, size

        def quantized(self, reader, name):
            import warnings
            import numpy as np
            torch = self.owner.torch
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
            pinned = self._host_slot(key, (info.nbytes,), torch.uint8)
            pinned.copy_(host)
            target = self.owner.base_pool._slot(key, (info.nbytes,), torch.uint8)
            self.copies.append((target, pinned))
            self.staged_bytes += info.nbytes
            return target, info.nbytes

    def __init__(self, sampler, reader, cancel_event):
        import torch
        self.torch = torch
        self.reader = reader
        self.cancel_event = cancel_event
        self.block_type = sampler.BlockSwapGGUFBlockWeights
        self.base_pool = sampler.ReusableBlockStagingPool()
        self.host_slots = {}
        self.host_pinned_bytes = 0
        self.prefetch_thread = None
        self.prefetched = None
        self.prefetch_error = None
        self.compute_done = None
        self.transfer_stream = torch.cuda.Stream(device=torch.cuda.current_device())
        self.transfer_ready = None
        self.transfer_events = []
        self.metrics = {
            "blocks_prefetched": 0,
            "blocks_ready_before_use": 0,
            "blocks_waited_for_host_prefetch": 0,
            "host_prefetch_seconds": 0.0,
            "host_prefetch_bytes": 0,
            "h2d_transfer_ms_total": 0.0,
        }
        self._released = False

    def validate_host_prefetch_buffer() -> dict[str, Any]:
    """Fast CPU-only regression test for pinned-buffer writes from a worker thread."""
    import torch

    source = torch.arange(256, dtype=torch.float32)
    with torch.inference_mode():
        with torch.inference_mode(False):
            pinned = torch.empty(source.shape, dtype=source.dtype, device="cpu", pin_memory=True)
        if torch.is_inference(pinned):
            raise RuntimeError("Pinned buffer is an inference tensor.")
    errors: list[str] = []

    def copy_on_worker():
        try:
            pinned.copy_(source)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    thread = threading.Thread(target=copy_on_worker, daemon=True)
    thread.start()
    thread.join()
    if errors:
        raise RuntimeError(errors[0])
    if not torch.equal(pinned, source):
        raise RuntimeError("Worker-thread pinned-buffer copy produced incorrect values.")
    return {
        "test_id": "LTX23-PREFETCH-HOST-BUFFER-001",
        "result": "PASS",
        "inference_tensor": bool(torch.is_inference(pinned)),
        "worker_thread_copy": True,
        "values_match": True,
        "disk_writes": 0,
        "production_files_modified": False,
    }


def _stage_block(self, block_index):
        batch = self.Batch(self)
        block = self.block_type(self.reader, block_index, batch)
        return {"block": block, "batch": batch, "index": block_index}

    def _prefetch_worker(self, block_index):
        started = time.perf_counter()
        try:
            if self.cancel_event.is_set():
                return
            item = self._stage_block(block_index)
            self.prefetched = item
            self.metrics["blocks_prefetched"] += 1
            self.metrics["host_prefetch_bytes"] += item["batch"].staged_bytes
        except Exception as exc:
            self.prefetch_error = exc
        finally:
            self.metrics["host_prefetch_seconds"] += time.perf_counter() - started

    def _start_prefetch(self, block_index):
        if self.cancel_event.is_set() or block_index >= 48:
            return
        # The previous block's H2D copies must have finished before the single
        # pinned host buffer set can be reused for the next block.
        if self.transfer_ready is not None and not self.transfer_ready.query():
            self.transfer_ready.synchronize()
        self.prefetched = None
        self.prefetch_error = None
        self.prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            args=(block_index,),
            daemon=True,
            name=f"ltx-block-host-prefetch-{block_index}",
        )
        self.prefetch_thread.start()

    def _activate(self, item):
        torch = self.torch
        batch = item["batch"]
        with torch.cuda.stream(self.transfer_stream):
            if self.compute_done is not None:
                self.transfer_stream.wait_event(self.compute_done)
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record(self.transfer_stream)
            for target, pinned in batch.copies:
                target.copy_(pinned, non_blocking=True)
            finished.record(self.transfer_stream)
            ready = torch.cuda.Event()
            ready.record(self.transfer_stream)
        torch.cuda.current_stream().wait_event(ready)
        self.transfer_ready = ready
        self.transfer_events.append((started, finished))
        # Keep pinned references alive until the DMA event completes.
        item["transfer_start"] = started
        item["transfer_end"] = finished
        item["ready"] = ready
        return item

    def make_block(self, reader, block_index, pool):
        if block_index == 0:
            item = self._stage_block(block_index)
        else:
            thread = self.prefetch_thread
            if thread is None:
                raise RuntimeError(f"No host prefetch was scheduled for block {block_index}.")
            ready_before_use = not thread.is_alive()
            thread.join()
            if ready_before_use:
                self.metrics["blocks_ready_before_use"] += 1
            else:
                self.metrics["blocks_waited_for_host_prefetch"] += 1
            if self.prefetch_error is not None:
                raise RuntimeError(f"Host prefetch failed: {self.prefetch_error}") from self.prefetch_error
            item = self.prefetched
            if item is None or item["index"] != block_index:
                raise RuntimeError(f"Host prefetch returned the wrong block for {block_index}.")
        item = self._activate(item)
        block = item["block"]
        original_forward = block.forward

        def forward_with_prefetch(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            self.compute_done = self.torch.cuda.Event()
            self.compute_done.record(self.torch.cuda.current_stream())
            self._start_prefetch(block_index + 1)
            return output

        block.forward = forward_with_prefetch
        return block

    def release(self):
        if self._released:
            return
        self._released = True
        if self.prefetch_thread is not None:
            self.prefetch_thread.join()
        try:
            self.transfer_stream.synchronize()
            self.torch.cuda.synchronize()
        except Exception:
            pass
        self.prefetched = None
        self.host_slots.clear()
        self.base_pool.release()

    def report_metrics(self):
        transfer_ms = 0.0
        for started, finished in self.transfer_events:
            try:
                transfer_ms += float(started.elapsed_time(finished))
            except Exception:
                pass
        ready_total = self.metrics["blocks_ready_before_use"] + self.metrics["blocks_waited_for_host_prefetch"]
        return {
            **self.metrics,
            "h2d_transfer_ms_total": round(transfer_ms, 1),
            "host_prefetch_ready_before_use_percent": round(
                100.0 * self.metrics["blocks_ready_before_use"] / max(1, ready_total), 1
            ),
            "gpu_staging_pool_mb": round(self.base_pool.reserved_bytes / (1024 * 1024), 1),
            "pinned_host_pool_mb": round(self.host_pinned_bytes / (1024 * 1024), 1),
            "gpu_staging_pool_count": 1,
            "pinned_host_buffer_sets": 1,
            "pinned_host_limit_mb": self.MAX_PINNED_BYTES // (1024 * 1024),
            "transfer_stream": "dedicated CUDA stream; waits for active block before reusing the single GPU pool",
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
            "video_resolution": "640x360 (16:9)",
            "vae_aligned_canvas": "640x384 (edge padding only)",
            "video_latent_grid": [20, 12],
            "video_tokens": 240,
            "comparison_reference": "480x480 = 225 video tokens; 640x360 padded to 640x384 = 240 video tokens",
            "duration_seconds": 3.0,
            "fps": 24,
            "frames": 73,
            "video_latent_shape": [1, 128, 10, 12, 20],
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
            "samples": torch.zeros((1, 128, 10, 12, 20), dtype=torch.float32, device="cpu"),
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
                working_set_trim_interval=15,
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
                "Next: SINGLE-POOL PREFETCH with one bounded pinned host buffer set."
            ),
        )
        if cancel_event.wait(2.0):
            raise sampler.LTX2GenerationCancelled("Stopped between baseline and prefetch.")

        del video_template, audio_template, context, attention_mask, positive
        gc.collect()
        torch.cuda.empty_cache()

        # Recreate identical dummy inputs for the second run.
        video_template = {
            "samples": torch.zeros((1, 128, 10, 12, 20), dtype=torch.float32, device="cpu"),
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
        controller = SinglePoolPrefetch(sampler, handle, cancel_event)
        sampler.ReusableBlockStagingPool = lambda: controller
        sampler.BlockSwapGGUFBlockWeights = controller.make_block
        try:
            update_state(stage="Overlapped prefetch", percent=50, detail="Single GPU pool; next block is staged in bounded pinned RAM while the current block computes.")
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


@app.post("/api/preflight")
def api_preflight():
    try:
        return jsonify(validate_host_prefetch_buffer())
    except Exception as exc:
        return jsonify({
            "test_id": "LTX23-PREFETCH-HOST-BUFFER-001",
            "result": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "disk_writes": 0,
            "production_files_modified": False,
        }), 500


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
