from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "settings.json"
DEFAULT_VIDEO_VAE = r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_video_vae_bf16.safetensors"

app = Flask(__name__)
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 Video VAE Load Diagnostics</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:32px 18px}.wrap{max-width:820px;margin:auto}h1{font-size:25px;margin:0 0 8px}
.sub,.note{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:22px;margin:16px 0}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}.head{display:flex;justify-content:space-between;align-items:center;gap:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:70px;color:#cbd8e8}
.note{font-size:12px}
</style></head><body><main class="wrap">
<h1>LTX-2 Video VAE · Load diagnostics</h1>
<p class="sub">Isolated debug process on port 5556. Loads the standalone Video VAE, samples Windows RAM / paging / disk I/O while loading, records the model's CPU weight footprint, then closes it. No encode/decode, no output files, and no production app changes.</p>
<section class="panel">
<button id="run" onclick="runTest(1)">Test 001 · FP32 host baseline</button> <button id="run2" onclick="runTest(2)">Test 002 · BF16 host storage</button> <button id="run3" onclick="runTest(3)">Test 003 · BF16 encode/decode</button> <button id="run4" onclick="runTest(4)">Test 004 · Repeatability / cleanup</button>
<p class="note">Uses the video_vae_path from studio/settings.json (or the standard ComfyUI model path). Keep other heavy workloads idle during the test if possible.</p>
</section>
<section class="panel"><div class="head"><strong>Diagnostic report</strong><button onclick="copyAll()">Copy all</button></div>
<pre id="report">Ready. Run Test 001.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";
async function runTest(test){
 const button=document.getElementById(test===1?"run":test===2?"run2":test===3?"run3":"run4"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Measuring load…";report.textContent="Sampling system RAM, pagefile and disk I/O while loading the standalone Video VAE…";
 try{const response=await fetch(test===3?"/api/video-vae-functional-diagnostic":test===4?"/api/video-vae-lifecycle-diagnostic":"/api/video-vae-load-diagnostic/"+test,{method:"POST"});const payload=await response.json();fullReport=JSON.stringify(payload,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent=test===1?"Test 001 · FP32 host baseline":test===2?"Test 002 · BF16 host storage":test===3?"Test 003 · BF16 encode/decode":"Test 004 · Repeatability / cleanup";}
}
async function copyAll(){try{await navigator.clipboard.writeText(fullReport||document.getElementById("report").textContent);document.getElementById("status").textContent="Copied.";}catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def load_settings() -> dict:
    settings = {"video_vae_path": DEFAULT_VIDEO_VAE}
    if SETTINGS_PATH.is_file():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("video_vae_path"):
                settings["video_vae_path"] = str(data["video_vae_path"])
        except (OSError, json.JSONDecodeError):
            pass
    return settings


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    path = Path(load_settings()["video_vae_path"]).expanduser()
    return jsonify({
        "app": "LTX-2 Video VAE Load Diagnostics",
        "port": 5556,
        "checkpoint_exists": path.is_file(),
        "checkpoint_path": str(path),
        "disk_writes": False,
    })


@app.post("/api/video-vae-load-diagnostic/<int:test>")
def video_vae_load_diagnostic(test: int):
    import gc
    import psutil
    import torch
    from standalone_video_vae.runtime import StandaloneVideoVAE

    if test not in (1, 2):
        return jsonify({"result": "FAIL", "error": "Unknown test number."}), 404
    test_id = f"LTX2-VIDEO-VAE-LOAD-DIAGNOSTIC-{test:03d}"
    path = Path(load_settings()["video_vae_path"]).expanduser()
    if not path.is_file():
        return jsonify({"test_id": test_id, "result": "FAIL", "error": f"Checkpoint not found: {path}"}), 400

    process = psutil.Process()
    vm_before = psutil.virtual_memory()
    swap_before = psutil.swap_memory()
    io_before = psutil.disk_io_counters()
    proc_io_before = process.io_counters()
    process_rss_before = process.memory_info().rss
    cuda_alloc_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    cuda_reserved_before = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0

    stop = threading.Event()
    samples = {
        "max_process_rss": process.memory_info().rss,
        "min_system_available": vm_before.available,
        "max_swap_used": swap_before.used,
    }

    def monitor():
        while not stop.wait(0.2):
            try:
                rss = process.memory_info().rss
                available = psutil.virtual_memory().available
                swap_used = psutil.swap_memory().used
                samples["max_process_rss"] = max(samples["max_process_rss"], rss)
                samples["min_system_available"] = min(samples["min_system_available"], available)
                samples["max_swap_used"] = max(samples["max_swap_used"], swap_used)
            except (psutil.Error, OSError):
                pass

    runtime = None
    started = time.perf_counter()
    watcher = threading.Thread(target=monitor, name="video-vae-load-monitor", daemon=True)
    watcher.start()
    try:
        runtime = StandaloneVideoVAE(str(path), allow_tiled_fallback=False, **({"cpu_storage_dtype": torch.bfloat16} if test == 2 else {}))
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - started
        stop.set()
        watcher.join(timeout=2)
        process_rss_after_load = process.memory_info().rss
        samples["max_process_rss"] = max(samples["max_process_rss"], process_rss_after_load)

        parameter_bytes = sum(p.numel() * p.element_size() for p in runtime.model.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in runtime.model.buffers())
        model_bytes = parameter_bytes + buffer_bytes
        report = {
            "test_id": test_id,
            "result": "PASS",
            "backend": "StandaloneVideoVAE constructor only (no encode/decode)",
            "host_storage_dtype": str(runtime.cpu_storage_dtype),
            "checkpoint": str(path),
            "checkpoint_size_mb": round(path.stat().st_size / 1024**2, 1),
            "compute_dtype": str(runtime.dtype),
            "cuda_device": torch.cuda.get_device_name(0),
            "checkpoint_tensor_count": int(runtime.checkpoint_tensor_count),
            "loaded_tensor_count": int(runtime.loaded_tensor_count),
            "model_parameter_mb": round(parameter_bytes / 1024**2, 1),
            "model_buffer_mb": round(buffer_bytes / 1024**2, 1),
            "model_total_cpu_weight_mb": round(model_bytes / 1024**2, 1),
            "load_seconds": round(load_seconds, 3),
            "process_rss_before_mb": round(process_rss_before / 1024**2, 1),
            "process_rss_after_load_mb": round(process_rss_after_load / 1024**2, 1),
            "process_rss_peak_mb": round(samples["max_process_rss"] / 1024**2, 1),
            "process_rss_delta_peak_mb": round((samples["max_process_rss"] - process_rss_before) / 1024**2, 1),
            "system_ram_total_mb": round(vm_before.total / 1024**2, 1),
            "system_ram_available_before_mb": round(vm_before.available / 1024**2, 1),
            "system_ram_available_min_mb": round(samples["min_system_available"] / 1024**2, 1),
            "system_ram_available_drop_mb": round((vm_before.available - samples["min_system_available"]) / 1024**2, 1),
            "pagefile_used_before_mb": round(swap_before.used / 1024**2, 1),
            "pagefile_used_peak_mb": round(samples["max_swap_used"] / 1024**2, 1),
            "pagefile_used_increase_mb": round((samples["max_swap_used"] - swap_before.used) / 1024**2, 1),
            "system_disk_read_mb": round((psutil.disk_io_counters().read_bytes - io_before.read_bytes) / 1024**2, 1),
            "system_disk_write_mb": round((psutil.disk_io_counters().write_bytes - io_before.write_bytes) / 1024**2, 1),
            "process_read_mb": round((process.io_counters().read_bytes - proc_io_before.read_bytes) / 1024**2, 1),
            "cuda_allocated_before_mb": round(cuda_alloc_before / 1024**2, 1),
            "cuda_allocated_after_load_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "cuda_reserved_before_mb": round(cuda_reserved_before / 1024**2, 1),
            "cuda_reserved_after_load_mb": round(torch.cuda.memory_reserved() / 1024**2, 1),
            "disk_writes": False,
        }
        return jsonify(report)
    except Exception as exc:
        app.logger.exception("Standalone Video VAE load diagnostic failed")
        return jsonify({
            "test_id": test_id,
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
        }), 500
    finally:
        stop.set()
        watcher.join(timeout=2)
        if runtime is not None:
            runtime.close()
        runtime = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



@app.post("/api/video-vae-functional-diagnostic")
def video_vae_functional_diagnostic():
    import gc
    import psutil
    import torch
    from standalone_video_vae.runtime import StandaloneVideoVAE

    test_id = "LTX2-VIDEO-VAE-BF16-ENCODE-DECODE-003"
    path = Path(load_settings()["video_vae_path"]).expanduser()
    if not path.is_file():
        return jsonify({"test_id": test_id, "result": "FAIL", "error": f"Checkpoint not found: {path}"}), 400

    process = psutil.Process()
    vm_before = psutil.virtual_memory()
    rss_before = process.memory_info().rss
    torch.cuda.reset_peak_memory_stats()
    runtime = None
    started = time.perf_counter()
    try:
        runtime = StandaloneVideoVAE(str(path), allow_tiled_fallback=False, cpu_storage_dtype=torch.bfloat16)
        load_seconds = time.perf_counter() - started
        generator = torch.Generator(device="cpu").manual_seed(3003)
        pixels = torch.rand((1, 512, 768, 3), generator=generator, dtype=torch.float32)

        encode_started = time.perf_counter()
        latent = runtime.encode(pixels)
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - encode_started
        encoder_restored_bf16 = all(
            p.device.type == "cpu" and p.dtype == torch.bfloat16
            for p in runtime.model.encoder.parameters()
        )

        decode_started = time.perf_counter()
        decoded = runtime.decode(latent)
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - decode_started
        decoder_restored_bf16 = all(
            p.device.type == "cpu" and p.dtype == torch.bfloat16
            for p in runtime.model.decoder.parameters()
        )
        latent_finite = bool(torch.isfinite(latent).all().item())
        decoded_finite = bool(torch.isfinite(decoded).all().item())
        if not (latent_finite and decoded_finite and encoder_restored_bf16 and decoder_restored_bf16):
            raise RuntimeError(
                f"Validation failed: latent_finite={latent_finite}, decoded_finite={decoded_finite}, "
                f"encoder_restored_bf16={encoder_restored_bf16}, decoder_restored_bf16={decoder_restored_bf16}"
            )

        model_bytes = sum(t.numel() * t.element_size()
                          for t in list(runtime.model.parameters()) + list(runtime.model.buffers()))
        report = {
            "test_id": test_id,
            "result": "PASS",
            "backend": "Standalone Video VAE · BF16 CPU storage / FP32 CUDA compute",
            "checkpoint": str(path),
            "host_storage_dtype": str(runtime.cpu_storage_dtype),
            "compute_dtype": str(runtime.dtype),
            "input_shape": list(pixels.shape),
            "latent_shape": list(latent.shape),
            "latent_dtype": str(latent.dtype),
            "decoded_shape": list(decoded.shape),
            "decoded_dtype": str(decoded.dtype),
            "latent_finite": latent_finite,
            "decoded_finite": decoded_finite,
            "encoder_returned_to_cpu_bf16": encoder_restored_bf16,
            "decoder_returned_to_cpu_bf16": decoder_restored_bf16,
            "model_cpu_weight_mb": round(model_bytes / 1024**2, 1),
            "load_seconds": round(load_seconds, 3),
            "encode_seconds": round(encode_seconds, 3),
            "decode_seconds": round(decode_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "process_rss_before_mb": round(rss_before / 1024**2, 1),
            "process_rss_after_mb": round(process.memory_info().rss / 1024**2, 1),
            "system_ram_available_before_mb": round(vm_before.available / 1024**2, 1),
            "system_ram_available_after_mb": round(psutil.virtual_memory().available / 1024**2, 1),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "disk_writes": False,
        }
        return jsonify(report)
    except Exception as exc:
        app.logger.exception("BF16 Video VAE functional diagnostic failed")
        return jsonify({"test_id": test_id, "result": "FAIL",
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                        "disk_writes": False}), 500
    finally:
        if runtime is not None:
            runtime.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



@app.post("/api/video-vae-lifecycle-diagnostic")
def video_vae_lifecycle_diagnostic():
    import gc
    import psutil
    import torch
    from standalone_video_vae.runtime import StandaloneVideoVAE

    test_id = "LTX2-VIDEO-VAE-BF16-LIFECYCLE-004"
    path = Path(load_settings()["video_vae_path"]).expanduser()
    if not path.is_file():
        return jsonify({"test_id": test_id, "result": "FAIL", "error": f"Checkpoint not found: {path}"}), 400

    generator = torch.Generator(device="cpu").manual_seed(4004)
    pixels = torch.rand((1, 512, 768, 3), generator=generator, dtype=torch.float32)
    process = psutil.Process()
    cuda_before = torch.cuda.memory_allocated()
    cycles = []
    first_latent = None
    first_decoded = None
    runtime = None
    started = time.perf_counter()

    try:
        for cycle in range(1, 3):
            runtime = StandaloneVideoVAE(
                str(path), allow_tiled_fallback=False, cpu_storage_dtype=torch.bfloat16
            )
            cycle_started = time.perf_counter()
            latent = runtime.encode(pixels)
            decoded = runtime.decode(latent)
            torch.cuda.synchronize()

            encoder_bf16_cpu = all(
                p.device.type == "cpu" and p.dtype == torch.bfloat16
                for p in runtime.model.encoder.parameters()
            )
            decoder_bf16_cpu = all(
                p.device.type == "cpu" and p.dtype == torch.bfloat16
                for p in runtime.model.decoder.parameters()
            )
            if cycle == 1:
                first_latent = latent.clone()
                first_decoded = decoded.clone()
                latent_diff = 0.0
                decoded_diff = 0.0
            else:
                latent_diff = float((latent - first_latent).abs().max().item())
                decoded_diff = float((decoded - first_decoded).abs().max().item())

            runtime.close()
            del runtime, latent, decoded
            runtime = None
            gc.collect()
            torch.cuda.empty_cache()
            cuda_after_close = torch.cuda.memory_allocated()
            cycles.append({
                "cycle": cycle,
                "seconds": round(time.perf_counter() - cycle_started, 3),
                "encoder_returned_to_cpu_bf16": encoder_bf16_cpu,
                "decoder_returned_to_cpu_bf16": decoder_bf16_cpu,
                "latent_max_abs_difference_from_cycle_1": latent_diff,
                "decoded_max_abs_difference_from_cycle_1": decoded_diff,
                "cuda_allocated_after_close_mb": round(cuda_after_close / 1024**2, 1),
                "result": "PASS" if encoder_bf16_cpu and decoder_bf16_cpu else "FAIL",
            })

        if any(item["result"] != "PASS" for item in cycles):
            raise RuntimeError("One or more cycles failed CPU BF16 restoration.")
        if cycles[1]["latent_max_abs_difference_from_cycle_1"] != 0.0:
            raise RuntimeError("Latents differ between identical BF16 storage cycles.")
        if cycles[1]["decoded_max_abs_difference_from_cycle_1"] != 0.0:
            raise RuntimeError("Decoded pixels differ between identical BF16 storage cycles.")

        return jsonify({
            "test_id": test_id,
            "result": "PASS",
            "backend": "Standalone Video VAE · BF16 CPU storage / FP32 CUDA compute",
            "compute_dtype": "torch.float32",
            "host_storage_dtype": "torch.bfloat16",
            "input_shape": list(pixels.shape),
            "cycle_count": len(cycles),
            "cycles": cycles,
            "cuda_allocated_before_mb": round(cuda_before / 1024**2, 1),
            "process_rss_after_mb": round(process.memory_info().rss / 1024**2, 1),
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
        })
    except Exception as exc:
        app.logger.exception("BF16 Video VAE lifecycle diagnostic failed")
        return jsonify({
            "test_id": test_id,
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
        }), 500
    finally:
        if runtime is not None:
            runtime.close()
            runtime = None
        first_latent = None
        first_decoded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5556, debug=False, threaded=False)
