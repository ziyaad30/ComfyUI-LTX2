from __future__ import annotations

import gc
import io
import json
import logging
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMFY_ROOT = r"C:\Users\User\PycharmProjects\pythonProject"
DEFAULT_VIDEO_VAE = r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_video_vae_bf16.safetensors"
SETTINGS_PATH = ROOT / "settings.json"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
logging.basicConfig(level=logging.INFO, format="[LTX2-I2V-DEBUG] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2I2VDebug")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 I2V Conditioning Test</title><style>
:root{color-scheme:dark;font-family:Segoe UI,Arial;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:780px;margin:auto}h1{font-size:24px}
.panel{background:#191f29;border:1px solid #303a49;border-radius:12px;padding:20px;margin:16px 0}
p{color:#9ba8b8;line-height:1.5}input{display:block;margin:14px 0;color:#dce5f0}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:80px}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px;color:#9ba8b8}
</style></head><body><main class="wrap"><h1>LTX-2 I2V Conditioning · Standalone Utility Test</h1>
<p>Port 5558. Upload a reference image. This runs the same image normalization, center-bilinear resize, standalone Video VAE reference encode, latent insertion, and noise-mask construction used by the production I2V path. The uploaded image is processed in memory only.</p>
<section class="panel"><input id="image" type="file" accept="image/png,image/jpeg,image/webp">
<button id="run" onclick="runTest()">Test 001 · I2V conditioning path</button>
<p class="note">Uses 768×512 output, 49 frames, strength 0.8, BF16 CPU VAE storage and FP32 CUDA compute. No output files or production changes.</p></section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Choose a reference image to begin.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";async function runTest(){const f=document.getElementById("image").files[0];if(!f){document.getElementById("report").textContent="Select a reference image first.";return;}
const b=document.getElementById("run"),r=document.getElementById("report");b.disabled=true;b.textContent="Running I2V conditioning test…";r.textContent="Resizing reference image and loading standalone Video VAE…";
try{const fd=new FormData();fd.append("image",f);const x=await fetch("/api/i2v-conditioning-test",{method:"POST",body:fd});const j=await x.json();fullReport=JSON.stringify(j,null,2);r.textContent=fullReport;}
catch(e){fullReport=String(e);r.textContent=fullReport;}finally{b.disabled=false;b.textContent="Test 001 · I2V conditioning path";}}
async function copyAll(){try{await navigator.clipboard.writeText(fullReport||document.getElementById("report").textContent);document.getElementById("status").textContent="Copied.";}catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def load_video_vae_path() -> Path:
    value = DEFAULT_VIDEO_VAE
    if SETTINGS_PATH.is_file():
        try:
            settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(settings, dict) and settings.get("video_vae_path"):
                value = str(settings["video_vae_path"])
        except (OSError, json.JSONDecodeError):
            pass
    return Path(value).expanduser()


def configure_comfy() -> Path:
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
    checkpoint = load_video_vae_path()
    return jsonify({
        "app": "LTX-2 I2V standalone conditioning debug",
        "port": 5558,
        "checkpoint_exists": checkpoint.is_file(),
        "checkpoint_path": str(checkpoint),
        "disk_writes": False,
        "production_files_modified": False,
    })


@app.post("/api/i2v-conditioning-test")
def i2v_conditioning_test():
    import numpy as np
    import torch
    from standalone_runtime.primitives import common_upscale
    from standalone_video_vae.runtime import StandaloneVideoVAE

    test_id = "LTX2-I2V-STANDALONE-CONDITIONING-002"
    started = time.perf_counter()
    runtime = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is disabled.")
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            raise ValueError("No reference image was uploaded.")
        raw = upload.read()
        if not raw:
            raise ValueError("Uploaded reference image is empty.")
        with Image.open(io.BytesIO(raw)) as source:
            source_rgb = source.convert("RGB")
            source_size = list(source_rgb.size)
            reference_image = np.asarray(source_rgb).copy()

        comfy_root = configure_comfy()
        import comfy.model_management
        production_source = (ROOT / "i2v_engine.py").read_text(encoding="utf-8")
        production_resize_standalone = (
            "from standalone_runtime.primitives import common_upscale" in production_source
            and "pixels = common_upscale(" in production_source
            and "comfy.utils" not in production_source
        )
        if not production_resize_standalone:
            raise RuntimeError("Production I2V engine is not using the standalone resize primitive.")

        checkpoint = load_video_vae_path()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {checkpoint}")

        # Match production I2V dimensions: 49 frames -> latent (1,128,7,16,24).
        frames, width, height, strength = 49, 768, 512, 0.8
        device = comfy.model_management.intermediate_device()
        template = torch.zeros((1, 128, ((frames - 1) // 8) + 1, height // 32, width // 32),
                               device=device)
        image_tensor = torch.from_numpy(reference_image).to(dtype=torch.float32).div_(255.0).unsqueeze(0)
        image_tensor = image_tensor.to(device=device)
        target_width = template.shape[-1] * 32
        target_height = template.shape[-2] * 32

        # Compare both resize implementations on the exact same normalized source tensor.
        comfy_pixels = comfy.utils.common_upscale(
            image_tensor.movedim(-1, 1), target_width, target_height, "bilinear", "center"
        ).movedim(1, -1)
        standalone_pixels = common_upscale(
            image_tensor.movedim(-1, 1), target_width, target_height, "bilinear", "center"
        ).movedim(1, -1)
        resize_max_abs = float((comfy_pixels.float() - standalone_pixels.float()).abs().max().item())
        if resize_max_abs > 1e-6:
            raise RuntimeError(f"Standalone resize differs from ComfyUI by {resize_max_abs:.9g}")

        runtime = StandaloneVideoVAE(
            str(checkpoint), allow_tiled_fallback=False, cpu_storage_dtype=torch.bfloat16
        )
        encode_started = time.perf_counter()
        encoded_image = runtime.encode(standalone_pixels[:, :, :, :3])
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - encode_started

        if encoded_image.ndim != 5 or encoded_image.shape[1] != 128:
            raise RuntimeError(f"Unexpected encoded reference latent shape: {tuple(encoded_image.shape)}")
        if encoded_image.shape[2] > template.shape[2]:
            raise RuntimeError("Reference image encoded to more temporal latent frames than the video template.")

        latent_samples = template.clone()
        latent_samples[:, :, :encoded_image.shape[2]] = encoded_image.to(
            device=latent_samples.device, dtype=latent_samples.dtype
        )
        noise_mask = torch.ones((latent_samples.shape[0], 1, latent_samples.shape[2], 1, 1),
                                dtype=torch.float32, device=latent_samples.device)
        noise_mask[:, :, :encoded_image.shape[2]] = 1.0 - strength

        expected_samples_shape = [1, 128, 7, 16, 24]
        expected_mask_shape = [1, 1, 7, 1, 1]
        checks = {
            "production_i2v_uses_standalone_resize": production_resize_standalone,
            "resize_matches_comfy_within_1e-6": resize_max_abs <= 1e-6,
            "encoded_latent_finite": bool(torch.isfinite(encoded_image).all().item()),
            "latent_template_shape_correct": list(latent_samples.shape) == expected_samples_shape,
            "noise_mask_shape_correct": list(noise_mask.shape) == expected_mask_shape,
            "reference_latent_inserted": bool(torch.equal(
                latent_samples[:, :, :encoded_image.shape[2]],
                encoded_image.to(device=latent_samples.device, dtype=latent_samples.dtype)
            )),
            "reference_noise_mask_value_correct": abs(float(noise_mask[0, 0, 0, 0, 0].item()) - 0.2) < 1e-6,
            "remaining_noise_mask_value_correct": bool(torch.all(noise_mask[:, :, encoded_image.shape[2]:] == 1).item()),
        }
        if not all(checks.values()):
            raise RuntimeError(f"I2V conditioning validation failed: {checks}")

        report = {
            "test_id": test_id,
            "result": "PASS",
            "backend": "Production I2V standalone resize + reference conditioning and Video VAE",
            "comfyui_root": str(comfy_root),
            "checkpoint": str(checkpoint),
            "device": torch.cuda.get_device_name(0),
            "source_image_size": source_size,
            "preprocessed_size": [target_width, target_height],
            "frames": frames,
            "strength": strength,
            "resize_max_abs_difference_vs_comfy": resize_max_abs,
            "encoded_reference_latent_shape": list(encoded_image.shape),
            "video_latent_shape": list(latent_samples.shape),
            "noise_mask_shape": list(noise_mask.shape),
            "noise_mask_reference_value": round(float(noise_mask[0, 0, 0, 0, 0].item()), 6),
            "noise_mask_remaining_value": round(float(noise_mask[0, 0, -1, 0, 0].item()), 6),
            "checks": checks,
            "encode_seconds": round(encode_seconds, 3),
            "cuda_allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "disk_writes": False,
            "production_files_modified": False,
            "total_seconds": round(time.perf_counter() - started, 3),
        }
        del reference_image, image_tensor, comfy_pixels, standalone_pixels, encoded_image
        del template, latent_samples, noise_mask
        return jsonify(report)
    except Exception as exc:
        log.exception("I2V conditioning test failed")
        return jsonify({
            "test_id": test_id,
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "disk_writes": False,
            "production_files_modified": False,
            "total_seconds": round(time.perf_counter() - started, 3),
        }), 500
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                log.exception("Video VAE cleanup failed")
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5558, debug=False, threaded=False)
