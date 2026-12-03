from __future__ import annotations

import gc
import json
import logging
import math
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMFY_ROOT = r"C:\Users\User\PycharmProjects\pythonProject"
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="[LTX2-UTIL-DEBUG] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2UtilityDebug")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 Standalone Runtime Tests</title><style>
:root{color-scheme:dark;font-family:Segoe UI,Arial;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:780px;margin:auto}h1{font-size:24px}
.panel{background:#191f29;border:1px solid #303a49;border-radius:12px;padding:20px;margin:16px 0}
p{color:#9ba8b8;line-height:1.5}button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:80px}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px;color:#9ba8b8}
</style></head><body><main class="wrap"><h1>LTX-2 Standalone Runtime · Utility GPU Tests</h1>
<p>Port 5557. Compares the standalone utility primitives against installed ComfyUI on deterministic CUDA tensors, then benchmarks warmed repeated execution. No model checkpoints or test artifacts are written.</p>
<section class="panel"><button id="run" onclick="runTest()">Test 004 · CUDA parity + performance</button>
<p class="note">Tests I2V resize, video/audio patchification, mask resizing and timestep embeddings. Uses CUDA only; no CPU inference fallback.</p></section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Ready.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";async function runTest(){const b=document.getElementById("run"),r=document.getElementById("report");b.disabled=true;b.textContent="Running CUDA tests…";r.textContent="Warming up CUDA kernels and comparing reference outputs…";
try{const x=await fetch("/api/utility-gpu-test",{method:"POST"});const j=await x.json();fullReport=JSON.stringify(j,null,2);r.textContent=fullReport;}
catch(e){fullReport=String(e);r.textContent=fullReport;}finally{b.disabled=false;b.textContent="Test 004 · CUDA parity + performance";}}
async function copyAll(){try{await navigator.clipboard.writeText(fullReport||document.getElementById("report").textContent);document.getElementById("status").textContent="Copied.";}catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def _configure_comfy():
    import os
    root = Path(os.environ.get("LTX2_COMFY_ROOT", DEFAULT_COMFY_ROOT)).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ComfyUI root not found: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"app": "LTX-2 Standalone Runtime Utility Debug", "port": 5557,
                    "cuda_required": True, "disk_writes": False})


@app.post("/api/utility-gpu-test")
def utility_gpu_test():
    import torch
    from standalone_runtime import primitives as standalone

    test_id = "LTX2-STANDALONE-UTILITY-CUDA-004"
    started = time.perf_counter()
    if not torch.cuda.is_available():
        return jsonify({"test_id": test_id, "result": "FAIL",
                        "error": "CUDA is unavailable; CPU fallback is disabled."}), 500
    try:
        comfy_root = _configure_comfy()
        import comfy.utils
        from comfy.ldm.lightricks.symmetric_patchifier import SymmetricPatchifier, AudioPatchifier
        from comfy.ldm.modules.diffusionmodules.util import timestep_embedding as comfy_timestep_embedding

        device = torch.device("cuda")
        torch.manual_seed(20261203)
        torch.cuda.manual_seed_all(20261203)
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        # Fixed deterministic workloads representative of Studio's latent and conditioning paths.
        video = torch.randn((1, 128, 7, 16, 24), device=device, dtype=torch.float32)
        audio = torch.randn((1, 8, 77, 16), device=device, dtype=torch.float32)
        mask2 = torch.rand((1, 1, 512, 768), device=device, dtype=torch.float32)
        mask3 = torch.rand((1, 1, 7, 16, 24), device=device, dtype=torch.float32)
        steps = torch.linspace(0, 1, 64, device=device, dtype=torch.float32)
        image = torch.randn((1, 3, 768, 1344), device=device, dtype=torch.float32)

        video_patch_ref = SymmetricPatchifier(1)
        audio_patch_ref = AudioPatchifier(1, sample_rate=16000, hop_length=160,
                                          audio_latent_downsample_factor=4, is_causal=True)
        video_patch_st = standalone.SymmetricPatchifier(1)
        audio_patch_st = standalone.AudioPatchifier(1, sample_rate=16000, hop_length=160,
                                                     audio_latent_downsample_factor=4, is_causal=True)

        def compare(name, ref_fn, st_fn, repeats=60):
            with torch.inference_mode():
                ref = ref_fn()
                got = st_fn()
                if isinstance(ref, tuple):
                    diffs = [(a.float() - b.float()).abs().max().item() for a, b in zip(ref, got)]
                    max_diff = max(diffs, default=0.0)
                else:
                    max_diff = (ref.float() - got.float()).abs().max().item()
                # Warm both paths, then CUDA-event timing; no synchronization inside timed loop.
                for _ in range(3):
                    ref_fn(); st_fn()
                torch.cuda.synchronize()
                def timed(fn):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(repeats):
                        fn()
                    end.record(); end.synchronize()
                    return begin.elapsed_time(end) / repeats
                # Alternate measurement order across rounds to reduce GPU clock/order bias.
                ref_samples, st_samples = [], []
                for round_index in range(3):
                    if round_index % 2 == 0:
                        ref_samples.append(timed(ref_fn)); st_samples.append(timed(st_fn))
                    else:
                        st_samples.append(timed(st_fn)); ref_samples.append(timed(ref_fn))
                ref_ms = sorted(ref_samples)[1]
                st_ms = sorted(st_samples)[1]
                return {"max_abs_difference": max_diff, "comfy_reference_ms": round(ref_ms, 4),
                        "standalone_ms": round(st_ms, 4),
                        "speedup": round(ref_ms / st_ms, 3) if st_ms > 0 else None}

        results = {}
        results["i2v_center_bilinear_resize"] = compare(
            "resize",
            lambda: comfy.utils.common_upscale(image, 768, 512, "bilinear", "center"),
            lambda: standalone.common_upscale(image, 768, 512, "bilinear", "center"),
        )
        results["video_patchify"] = compare(
            "video_patchify",
            lambda: video_patch_ref.patchify(video),
            lambda: video_patch_st.patchify(video),
        )
        results["audio_patchify"] = compare(
            "audio_patchify",
            lambda: audio_patch_ref.patchify(audio),
            lambda: audio_patch_st.patchify(audio),
        )
        results["mask_2d"] = compare(
            "mask2d",
            lambda: comfy.utils.reshape_mask(mask2, (1, 128, 512, 768)),
            lambda: standalone.reshape_mask(mask2, (1, 128, 512, 768)),
            repeats=30,
        )
        results["mask_3d"] = compare(
            "mask3d",
            lambda: comfy.utils.reshape_mask(mask3, (1, 128, 7, 16, 24)),
            lambda: standalone.reshape_mask(mask3, (1, 128, 7, 16, 24)),
        )
        results["timestep_embedding"] = compare(
            "timestep",
            lambda: comfy_timestep_embedding(steps, 256),
            lambda: standalone.timestep_embedding(steps, 256),
        )

        # Video unpatchify round-trip, keeping exact output layout.
        patches, coords = video_patch_st.patchify(video)
        results["video_unpatchify"] = compare(
            "video_unpatchify",
            lambda: video_patch_ref.unpatchify(patches, 16, 24, 7, 128),
            lambda: video_patch_st.unpatchify(patches, 16, 24, 7, 128),
        )
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        max_diff = max(v["max_abs_difference"] for v in results.values())
        numerical_tolerance = 1e-6
        passed = all(v["max_abs_difference"] <= numerical_tolerance for v in results.values())
        return jsonify({
            "test_id": test_id, "result": "PASS" if passed else "FAIL",
            "backend": "Standalone utility primitives vs installed ComfyUI references",
            "comfyui_root": str(comfy_root), "device": torch.cuda.get_device_name(0),
            "device_type": "CUDA deterministic reference tensors",
            "comparisons": results, "max_abs_difference": max_diff,
            "numerical_tolerance": numerical_tolerance, "comparison_rule": "PASS when every max_abs_difference <= tolerance",
            "cuda_allocated_before_mb": round(allocated_before / 1024**2, 1),
            "cuda_allocated_after_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "cuda_peak_allocated_mb": round(peak / 1024**2, 1),
            "disk_writes": False, "production_files_modified": False,
            "total_seconds": round(time.perf_counter() - started, 3),
        })
    except Exception as exc:
        log.exception("Utility CUDA test failed")
        return jsonify({"test_id": test_id, "result": "FAIL",
                        "error": f"{type(exc).__name__}: {exc}",
                        "total_seconds": round(time.perf_counter() - started, 3),
                        "disk_writes": False, "production_files_modified": False}), 500
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5557, debug=False, threaded=False)
