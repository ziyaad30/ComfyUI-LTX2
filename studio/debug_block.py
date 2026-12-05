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
<title>LTX-2.3 Transformer Profile</title>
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
<h1>LTX-2.3 · Transformer Step Profiler</h1>
<p class="sub">Profiles one real transformer denoising step using the configured distilled GGUF and dummy AV inputs. No Gemma or VAE is loaded. No prefetch benchmark, sequential comparison, or output files.</p>
<section class="panel">
<strong>Workload</strong>
<p class="note">640 × 360 (16:9), edge-aligned to 640 × 384 · latent grid 20 × 12 (240 video tokens) · 3 seconds · 24 FPS · 1024 context tokens · exactly 1 denoising step · 48 transformer blocks. This approximates the previous 480 × 480 test (225 video tokens).</p>
<p class="note">The one-step profile measures block staging and transformer compute. Kernel-only tuning compares tiled K-quant launch configurations against the batch kernel, checks numerical parity, and does not run transformer blocks or change dispatch.</p>
<p class="path" id="model-path">Reading configured GGUF path…</p>
<button id="run" type="button" onclick="startTest()">Run one-step profile</button>
<button id="tune" type="button" onclick="startTune()">Run multi-matrix validation</button>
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
<pre id="report">Ready. Ready. No model has been loaded.</pre>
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
  document.getElementById('tune').disabled=active;
  document.getElementById('stop').disabled=!active;
  if(!active&&poller){clearInterval(poller);poller=null;}
}
async function refresh(){
  try{const r=await fetch('/api/status');render(await r.json());}
  catch(e){document.getElementById('detail').textContent='Status request failed: '+String(e);}
}
async function startTest(){
  document.getElementById('report').textContent='Starting one-step transformer profile…';
  const r=await fetch('/api/run',{method:'POST'});
  const d=await r.json();
  if(!r.ok){document.getElementById('report').textContent=JSON.stringify(d,null,2);return;}
  await refresh();
  if(!poller)poller=setInterval(refresh,500);
}
async function startTune(){
  document.getElementById('report').textContent='Starting multi-matrix kernel validation; no transformer step will run…';
  const r=await fetch('/api/tune',{method:'POST'});
  const d=await r.json();
  if(!r.ok){document.getElementById('report').textContent=JSON.stringify(d,null,2);return;}
  await refresh();
  if(!poller)poller=setInterval(refresh,500);
}
async function stopTest(){
  document.getElementById('stop').disabled=true;
  document.getElementById('detail').textContent='Stop requested. Waiting for the current safe operation boundary…';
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


class TransformerBlockProfiler:
    """Measures block weight staging separately from transformer forward execution."""

    def __init__(self, block_type):
        self.block_type = block_type
        self.rows: list[dict[str, Any]] = []

    def __call__(self, reader, block_index, staging_pool):
        import torch

        row: dict[str, Any] = {"block": int(block_index)}
        stage_start = torch.cuda.Event(enable_timing=True)
        stage_end = torch.cuda.Event(enable_timing=True)
        host_started = time.perf_counter()
        stage_start.record()
        block = self.block_type(reader, block_index, staging_pool)
        stage_end.record()
        row["staging_cpu_ms"] = (time.perf_counter() - host_started) * 1000.0
        row["staging_cuda_events"] = (stage_start, stage_end)
        row["staged_bytes"] = int(block.staged_bytes)

        original_forward = block.forward

        def measured_forward(*args, **kwargs):
            compute_start = torch.cuda.Event(enable_timing=True)
            compute_end = torch.cuda.Event(enable_timing=True)
            forward_started = time.perf_counter()
            compute_start.record()
            output = original_forward(*args, **kwargs)
            compute_end.record()
            row["forward_cpu_ms"] = (time.perf_counter() - forward_started) * 1000.0
            row["forward_cuda_events"] = (compute_start, compute_end)
            self.rows.append(row)
            return output

        block.forward = measured_forward
        return block

    def report(self):
        rows = []
        for row in sorted(self.rows, key=lambda item: item["block"]):
            stage_start, stage_end = row["staging_cuda_events"]
            compute_start, compute_end = row["forward_cuda_events"]
            rows.append({
                "block": row["block"],
                "staging_cpu_ms": round(row["staging_cpu_ms"], 2),
                "staging_cuda_ms": round(float(stage_start.elapsed_time(stage_end)), 2),
                "forward_cpu_ms": round(row["forward_cpu_ms"], 2),
                "forward_cuda_ms": round(float(compute_start.elapsed_time(compute_end)), 2),
                "staged_mb": round(row["staged_bytes"] / (1024 * 1024), 2),
            })

        def summarize(key):
            values = [item[key] for item in rows]
            if not values:
                return {"total_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
            return {
                "total_ms": round(sum(values), 2),
                "mean_ms": round(sum(values) / len(values), 2),
                "min_ms": round(min(values), 2),
                "max_ms": round(max(values), 2),
            }

        return {
            "blocks_profiled": len(rows),
            "staging_cpu": summarize("staging_cpu_ms"),
            "staging_cuda": summarize("staging_cuda_ms"),
            "forward_cpu_dispatch": summarize("forward_cpu_ms"),
            "forward_cuda_compute": summarize("forward_cuda_ms"),
            "staged_weights_mb_total": round(sum(item["staged_mb"] for item in rows), 2),
            "per_block": rows,
        }



def _kquant_tiled_preflight(handle: Any) -> dict[str, Any]:
    """Compare the existing per-token kernel with tiled weight-reuse on a real GGUF matrix."""
    import torch

    package = "_ltx2_studio_gemma_cache_core."
    linear_module = importlib.import_module(package + "gemma_cache_quant_linear")
    kernel_module = importlib.import_module(package + "gemma_cache_kquant_kernels")
    candidates = [
        ("transformer_blocks.0.attn2.to_k.weight", 11, "Q3_K"),
        ("transformer_blocks.0.attn2.to_k.weight", 13, "Q5_K"),
    ]
    selected = None
    for name, kind, label in candidates:
        try:
            info = handle.tensor_info(name)
        except Exception:
            continue
        if info.ggml_type == label:
            selected = (name, kind, label, info)
            break
    if selected is None:
        raise RuntimeError("No supported Q3_K/Q5_K block-0 attention K matrix found for tiled-kernel parity test.")

    name, quant_kind, label, info = selected
    in_features, out_features = map(int, info.shape)
    layer = linear_module.LTX2PackedKQuantLinear.from_handle(handle, name, device="cuda")
    token_count = 1024
    torch.manual_seed(12345)
    inputs = torch.randn((token_count, in_features), device="cuda", dtype=torch.float32)
    baseline = torch.empty((token_count, out_features), device="cuda", dtype=torch.float32)
    tiled = torch.empty_like(baseline)
    blocks_per_row = in_features // 256
    batch_kernel = kernel_module._LTX2_FUSED_KQUANT_BATCH_KERNEL
    tiled_kernel = kernel_module._LTX2_FUSED_KQUANT_TILED_KERNEL
    if batch_kernel is None or tiled_kernel is None:
        raise RuntimeError("Both batch and tiled Triton K-quant kernels must be available.")

    def run_batch():
        batch_kernel[(out_features, token_count)](
            layer.packed_weights, inputs, baseline, in_features, blocks_per_row,
            quant_kind, layer.block_bytes, out_features, in_features, num_warps=8,
        )

    def run_tiled():
        tiled_kernel[(out_features, (token_count + 3) // 4)](
            layer.packed_weights, inputs, tiled, in_features, blocks_per_row,
            quant_kind, layer.block_bytes, out_features, token_count, 4, num_warps=4,
        )

    # Warm both JIT specializations before measuring or comparing.
    run_batch()
    run_tiled()
    torch.cuda.synchronize()
    max_abs = float((baseline - tiled).abs().max().item())
    mean_abs = float((baseline - tiled).abs().mean().item())
    values_match = bool(torch.allclose(baseline, tiled, rtol=5e-4, atol=5e-3))

    def timed(call):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end))

    batch_ms = timed(run_batch)
    tiled_ms = timed(run_tiled)
    del layer, inputs, baseline, tiled
    return {
        "test_id": "LTX23-KQUANT-TILED-PREFLIGHT-001",
        "result": "PASS" if values_match else "FAIL",
        "matrix": name,
        "quantization": label,
        "matrix_shape": [out_features, in_features],
        "tokens": token_count,
        "tile_tokens": 4,
        "values_match": values_match,
        "max_absolute_error": round(max_abs, 7),
        "mean_absolute_error": round(mean_abs, 7),
        "batch_kernel_ms": round(batch_ms, 2),
        "tiled_kernel_ms": round(tiled_ms, 2),
        "speedup": round(batch_ms / max(tiled_ms, 0.001), 3),
    }



def run_kernel_tuning(settings: dict[str, str], cancel_event: threading.Event):
    """Validate tile-8 against tile-4 and batch kernels across representative real matrices."""
    import statistics
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This test has no CPU fallback.")
    gguf_path = Path(settings["gguf_path"]).expanduser()
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF checkpoint not found: {gguf_path}")

    _sampler, gguf_module, _runtime = _load_private_modules()
    del _sampler, _runtime
    handle = None
    report: dict[str, Any] = {
        "test_id": "LTX23-KQUANT-MATRIX-VALIDATION-001",
        "result": "RUNNING",
        "scope": "five representative GGUF projections; batch vs tile-4 vs tile-8; no transformer execution",
        "disk_writes": 0,
        "production_files_modified": False,
    }
    matrix_names = [
        "transformer_blocks.0.attn2.to_k.weight",
        "transformer_blocks.0.attn1.to_q.weight",
        "transformer_blocks.0.ff.net.0.proj.weight",
        "transformer_blocks.0.audio_attn2.to_k.weight",
        "transformer_blocks.0.audio_ff.net.0.proj.weight",
    ]
    try:
        update_state(stage="Mapping GGUF", percent=2,
                     detail="Opening the GGUF and checking five representative video/audio projections.")
        handle = gguf_module.LTX23GGUFHandle(str(gguf_path))
        linear_module = importlib.import_module(
            "_ltx2_studio_gemma_cache_core.gemma_cache_quant_linear"
        )
        kernel_module = importlib.import_module(
            "_ltx2_studio_gemma_cache_core.gemma_cache_kquant_kernels"
        )
        batch_kernel = kernel_module._LTX2_FUSED_KQUANT_BATCH_KERNEL
        tiled_kernel = kernel_module._LTX2_FUSED_KQUANT_TILED_KERNEL
        if batch_kernel is None or tiled_kernel is None:
            raise RuntimeError("Required Triton K-quant kernels are unavailable.")

        def check_cancel():
            if cancel_event.is_set():
                raise RuntimeError("CANCELLED: stopped between matrix configurations.")

        def measure(call):
            samples = []
            for _ in range(3):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                call()
                end.record()
                torch.cuda.synchronize()
                samples.append(float(start.elapsed_time(end)))
            return round(statistics.median(samples), 2), [round(x, 2) for x in samples]

        matrix_results = []
        for matrix_index, name in enumerate(matrix_names):
            check_cancel()
            info = handle.tensor_info(name)
            if info.ggml_type not in ("Q3_K", "Q5_K"):
                matrix_results.append({
                    "matrix": name,
                    "quantization": info.ggml_type,
                    "result": "SKIPPED",
                    "reason": "Not a packed Q3_K/Q5_K matrix",
                })
                continue
            update_state(
                stage=f"Validating matrix {matrix_index + 1}/{len(matrix_names)}",
                percent=5 + matrix_index * 18,
                detail=f"Loading only {name} to CUDA; checking batch, tile-4 and tile-8.",
            )
            layer = linear_module.LTX2PackedKQuantLinear.from_handle(handle, name, device="cuda")
            in_features, out_features = map(int, info.shape)
            token_count = 1024
            torch.manual_seed(12345)
            inputs = torch.randn((token_count, in_features), device="cuda", dtype=torch.float32)
            baseline = torch.empty((token_count, out_features), device="cuda", dtype=torch.float32)
            candidate = torch.empty_like(baseline)
            blocks_per_row = in_features // 256

            def run_batch():
                batch_kernel[(out_features, token_count)](
                    layer.packed_weights, inputs, baseline, in_features, blocks_per_row,
                    layer.quant_kind, layer.block_bytes, out_features, in_features, num_warps=8,
                )

            def run_tiled(tile_tokens: int):
                tiled_kernel[(out_features, (token_count + tile_tokens - 1) // tile_tokens)](
                    layer.packed_weights, inputs, candidate, in_features, blocks_per_row,
                    layer.quant_kind, layer.block_bytes, out_features, token_count,
                    tile_tokens, num_warps=4,
                )

            run_batch()
            run_batch()
            torch.cuda.synchronize()
            baseline_ms, baseline_samples = measure(run_batch)
            variants = []
            for tile in (4, 8):
                check_cancel()
                run_tiled(tile)
                run_tiled(tile)
                torch.cuda.synchronize()
                max_abs = float((baseline - candidate).abs().max().item())
                mean_abs = float((baseline - candidate).abs().mean().item())
                values_match = bool(torch.allclose(
                    baseline, candidate, rtol=5e-4, atol=5e-3
                ))
                median_ms, samples = measure(lambda tile=tile: run_tiled(tile))
                variants.append({
                    "tile_tokens": tile,
                    "num_warps": 4,
                    "result": "PASS" if values_match else "FAIL",
                    "values_match": values_match,
                    "max_absolute_error": round(max_abs, 7),
                    "mean_absolute_error": round(mean_abs, 7),
                    "median_ms": median_ms,
                    "samples_ms": samples,
                    "speedup_vs_batch": round(baseline_ms / max(median_ms, 0.001), 3),
                })
            matrix_results.append({
                "matrix": name,
                "quantization": info.ggml_type,
                "shape": [out_features, in_features],
                "tokens": token_count,
                "batch_median_ms": baseline_ms,
                "batch_samples_ms": baseline_samples,
                "variants": variants,
                "tile8_faster_than_tile4": (
                    variants[1]["result"] == "PASS"
                    and variants[0]["result"] == "PASS"
                    and variants[1]["median_ms"] < variants[0]["median_ms"]
                ),
            })
            del layer, inputs, baseline, candidate
            torch.cuda.empty_cache()

        tested = [item for item in matrix_results if "variants" in item]
        if not tested:
            raise RuntimeError("No representative packed K-quant matrices were available.")
        all_parity = all(
            variant["result"] == "PASS"
            for item in tested for variant in item["variants"]
        )
        tile8_wins = sum(1 for item in tested if item["tile8_faster_than_tile4"])
        report.update({
            "result": "PASS" if all_parity else "FAIL",
            "matrices_tested": len(tested),
            "matrices_skipped": len(matrix_results) - len(tested),
            "all_variants_passed_parity": all_parity,
            "tile8_faster_on_matrices": tile8_wins,
            "matrix_results": matrix_results,
            "dispatch_changed": False,
            "disk_writes": 0,
            "production_files_modified": False,
        })
        update_state(
            status="completed" if all_parity else "failed",
            stage="Multi-matrix validation completed",
            percent=100,
            detail=f"{len(tested)} matrices checked; tile-8 faster than tile-4 on "
                   f"{tile8_wins}/{len(tested)}; parity {'passed' if all_parity else 'failed'}.",
            report=report,
        )
        return report
    finally:
        if handle is not None:
            close = getattr(handle, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        import gc
        gc.collect()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass

def kernel_tuning_worker(cancel_event: threading.Event):
    started = time.perf_counter()
    try:
        update_state(status="running", stage="Starting kernel tuning", percent=0,
                     detail="Kernel-only benchmark; no transformer step or VAE/Gemma load.")
        report = run_kernel_tuning(load_settings(), cancel_event)
        report["total_seconds"] = round(time.perf_counter() - started, 2)
        final_status = "completed" if report.get("result") == "PASS" else "failed"
        update_state(status=final_status, stage="Multi-matrix validation completed",
                     percent=100, report=report)
    except Exception as exc:
        cancelled = "CANCELLED" in str(exc)
        report = {
            "test_id": "LTX23-KQUANT-MATRIX-VALIDATION-001",
            "result": "ABORTED" if cancelled else "ERROR",
            "error": "Stopped between kernel configurations." if cancelled else f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 2),
            "disk_writes": 0,
            "production_files_modified": False,
        }
        update_state(status="cancelled" if cancelled else "failed",
                     stage="Tuning stopped" if cancelled else "Tuning failed",
                     detail=report["error"], report=report)

def run_benchmark(settings: dict[str, str], cancel_event: threading.Event):
    import gc
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This profiler has no CPU fallback.")
    gguf_path = Path(settings["gguf_path"]).expanduser()
    audio_vae_path = Path(settings["audio_vae_path"]).expanduser()
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF checkpoint not found: {gguf_path}")
    if not audio_vae_path.is_file():
        raise FileNotFoundError(f"Audio VAE checkpoint not found: {audio_vae_path}")

    sampler, gguf_module, runtime_module = _load_private_modules()
    handle = None
    profiler = None
    original_block_type = sampler.BlockSwapGGUFBlockWeights
    original_cuda_synchronize = torch.cuda.synchronize
    sync_metrics = {"calls": 0, "wait_ms": 0.0}
    report: dict[str, Any] = {
        "test_id": "LTX23-TRANSFORMER-PROFILE-002",
        "result": "RUNNING",
        "profile_scope": "one denoising step; 48 streamed transformer blocks",
        "workload": {
            "video_resolution": "640x360 (16:9)",
            "vae_aligned_canvas": "640x384 (edge padding only)",
            "video_latent_grid": [20, 12],
            "video_tokens": 240,
            "comparison_reference": "480x480 = 225 video tokens",
            "duration_seconds": 3.0,
            "fps": 24,
            "frames": 73,
            "video_latent_shape": [1, 128, 10, 12, 20],
            "context_tokens": 1024,
            "steps": 1,
            "blocks": 48,
        },
        "disk_writes": 0,
        "production_files_modified": False,
    }
    try:
        update_state(
            stage="Mapping checkpoint",
            percent=1,
            detail="Opening the configured distilled GGUF; no model weights copied yet.",
        )
        handle = gguf_module.LTX23GGUFHandle(str(gguf_path))
        schema = sampler.validate_checkpoint_schema(handle)
        kernel_preflight = _kquant_tiled_preflight(handle)
        if not kernel_preflight["values_match"]:
            raise RuntimeError("Tiled K-quant output failed numerical parity against the current batch kernel.")
        audio_time, audio_frequency = _audio_latent_geometry(str(audio_vae_path), 73, 24.0)
        report["checkpoint_blocks_validated"] = int(schema["blocks_ok"])
        report["kquant_kernel_preflight"] = kernel_preflight
        report["audio_latent_shape"] = [1, 8, audio_time, audio_frequency]

        update_state(
            stage="Preparing one-step profile",
            percent=3,
            detail="Creating dummy AV latents and 1024-token conditioning. Gemma and VAEs remain unloaded.",
        )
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
            runtime_model, handle, "Debug-only one-step transformer profiler"
        )

        profiler = TransformerBlockProfiler(original_block_type)
        sampler.BlockSwapGGUFBlockWeights = profiler

        def measured_synchronize(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original_cuda_synchronize(*args, **kwargs)
            finally:
                sync_metrics["calls"] += 1
                sync_metrics["wait_ms"] += (time.perf_counter() - started) * 1000.0

        torch.cuda.synchronize = measured_synchronize

        def progress(event):
            pct = 3.0 + (float(event.get("percent", 0.0)) * 0.94)
            update_state(
                stage=f"One-step profile · block {event.get('block', '—')}",
                percent=round(pct, 1),
                detail=str(event.get("label", "Profiling block staging and transformer compute")),
            )

        if cancel_event.is_set():
            raise sampler.LTX2GenerationCancelled("Stopped before profile run.")
        update_state(
            status="running",
            stage="One-step transformer profile",
            percent=3,
            detail="Running exactly one denoising step across 48 transformer blocks.",
        )
        original_cuda_synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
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
            steps=1,
        )
        original_cuda_synchronize()
        elapsed = time.perf_counter() - started
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        finite_output = bool(
            torch.isfinite(output[0]["samples"]).all().item()
            and torch.isfinite(output[1]["samples"]).all().item()
        )
        output_shapes = {
            "video": list(output[0]["samples"].shape),
            "audio": list(output[1]["samples"].shape),
        }
        del output

        block_report = profiler.report()
        stage_gpu = block_report["staging_cuda"]["total_ms"]
        compute_gpu = block_report["forward_cuda_compute"]["total_ms"]
        measured_gpu_total = stage_gpu + compute_gpu
        report.update({
            "result": "PASS" if finite_output and block_report["blocks_profiled"] == 48 else "FAIL",
            "elapsed_seconds": round(elapsed, 2),
            "peak_cuda_allocated_mb": round(peak_mb, 1),
            "cuda_synchronization": {
                "calls": sync_metrics["calls"],
                "host_wait_ms": round(sync_metrics["wait_ms"], 2),
            },
            "block_timing": block_report,
            "gpu_time_split": {
                "staging_cuda_ms": round(stage_gpu, 2),
                "transformer_forward_cuda_ms": round(compute_gpu, 2),
                "measured_total_cuda_ms": round(measured_gpu_total, 2),
                "forward_share_percent": round(100.0 * compute_gpu / max(1.0, measured_gpu_total), 1),
            },
            "output_shapes": output_shapes,
            "outputs_finite": finite_output,
            "disk_writes": 0,
            "production_files_modified": False,
            "total_seconds": round(elapsed, 2),
        })
        update_state(
            status="completed",
            stage="One-step profile completed",
            percent=100,
            detail=(
                f"48 blocks profiled. CUDA forward {compute_gpu / 1000:.1f}s; "
                f"CUDA staging {stage_gpu / 1000:.1f}s; explicit sync wait "
                f"{sync_metrics['wait_ms'] / 1000:.1f}s."
            ),
            report=report,
        )
        return report
    finally:
        sampler.BlockSwapGGUFBlockWeights = original_block_type
        torch.cuda.synchronize = original_cuda_synchronize
        if handle is not None:
            close = getattr(handle, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        gc.collect()
        try:
            original_cuda_synchronize()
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
            "test_id": "LTX23-TRANSFORMER-PROFILE-002",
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
            "detail": "Preparing the isolated one-step transformer profile.",
            "percent": 0,
            "elapsed_seconds": 0.0,
            "report": None,
        })
        WORKER = threading.Thread(
            target=worker,
            args=(CANCEL_EVENT,),
            daemon=True,
            name="ltx23-transformer-profile",
        )
        WORKER.start()
    return jsonify({"started": True})


@app.post("/api/tune")
def api_tune():
    global CANCEL_EVENT, WORKER
    with STATE_LOCK:
        if STATE.get("status") in {"starting", "running", "stopping"}:
            return jsonify({"error": "A benchmark is already running."}), 409
        CANCEL_EVENT = threading.Event()
        STATE.clear()
        STATE.update({
            "_started_at": time.perf_counter(),
            "status": "starting",
            "stage": "Starting kernel tuning",
            "detail": "Preparing isolated multi-matrix Triton validation.",
            "percent": 0,
            "elapsed_seconds": 0.0,
            "report": None,
        })
        WORKER = threading.Thread(
            target=kernel_tuning_worker,
            args=(CANCEL_EVENT,),
            daemon=True,
            name="ltx23-kquant-kernel-tuning",
        )
        WORKER.start()
    return jsonify({"started": True, "test_id": "LTX23-KQUANT-TUNING-001"})


@app.post("/api/stop")
def api_stop():
    with STATE_LOCK:
        event = CANCEL_EVENT
        if event is None or STATE.get("status") not in {"starting", "running", "stopping"}:
            return jsonify({"stopping": False, "status": STATE.get("status", "idle")})
        event.set()
        STATE["status"] = "stopping"
        STATE["stage"] = "Stop requested"
        STATE["detail"] = "Waiting for the current safe operation boundary."
    return jsonify({"stopping": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7863, threaded=True, debug=False)
