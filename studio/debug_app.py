from __future__ import annotations

import gc
import hashlib
import io
import json
import logging
import sys
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = ROOT / "settings.json"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

DEFAULT_SETTINGS = {
    "comfyui_root": r"C:\\Users\\User\\PycharmProjects\\pythonProject",
    "video_vae_path": r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\vae\\LTX2_video_vae_bf16.safetensors",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
logging.basicConfig(level=logging.INFO, format="[LTX2-VAE-DEBUG] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2VaeDebug")
_PREVIEWS: dict[str, bytes] = {}
_BASELINE: dict = {}


def load_settings() -> dict:
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_PATH.is_file():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in settings:
                    if saved.get(key):
                        settings[key] = str(saved[key])
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def configure_comfy_imports() -> None:
    root = Path(load_settings()["comfyui_root"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ComfyUI source folder not found: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 VAE Encode / Decode</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:32px 18px}.wrap{max-width:760px;margin:auto}h1{font-size:25px;margin:0 0 8px}
.sub,.note{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:22px;margin:16px 0}
label{display:block;color:#bdc8d7;font-size:13px;margin:0 0 8px}input{width:100%;box-sizing:border-box;background:#10151d;color:#e8edf5;border:1px solid #394657;border-radius:8px;padding:11px;margin-bottom:15px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}.head{display:flex;justify-content:space-between;align-items:center;gap:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:70px;color:#cbd8e8}
img{display:none;max-width:100%;margin-top:14px;border-radius:8px;background:#080a0e}.note{font-size:12px}
@media(max-width:520px){.grid{grid-template-columns:1fr}}
</style></head><body><main class="wrap">
<h1>LTX-2 VAE · Encode / Decode</h1>
<p class="sub">Clean VAE test bench on port 5555. One operation: encode a reference image, decode its latent, inspect the result. No MP4, audio, architecture audits or saved files.</p>
<section class="panel">
<label for="image">Reference image</label><input id="image" type="file" accept="image/png,image/jpeg,image/webp">
<div class="grid"><div><label for="width">Target width</label><input id="width" type="number" min="64" step="32" value="768"></div>
<div><label for="height">Target height</label><input id="height" type="number" min="64" step="32" value="512"></div></div>
<div style="display:flex;gap:10px;flex-wrap:wrap"><button id="run" onclick="runVae()">Test 001 · ComfyUI reference</button><button id="standalone" onclick="runStandalone()">Test 002 · Standalone VAE</button></div>
<p class="note">Test 001 · ComfyUI's native VAE wrapper is the reference baseline. Image, latent and decoded preview stay in memory; nothing is written to disk.</p>
</section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div>
<pre id="report">Waiting for an image.</pre><img id="preview" alt="Decoded VAE preview"><p class="note" id="status"></p></section>
</main><script>
let fullReport="";
async function runVae(){
 const file=document.getElementById("image").files[0],button=document.getElementById("run"),report=document.getElementById("report");
 if(!file){report.textContent="Choose a reference image first.";return;}
 button.disabled=true;button.textContent="Encoding and decoding…";report.textContent="Loading VAE, encoding image and decoding latent…";
 const data=new FormData();data.append("image",file);data.append("width",document.getElementById("width").value);data.append("height",document.getElementById("height").value);
 try{
  const response=await fetch("/api/vae-roundtrip",{method:"POST",body:data}),payload=await response.json();
  fullReport=JSON.stringify(payload,null,2);report.textContent=fullReport;
  const preview=document.getElementById("preview");
  if(payload.preview_url){preview.src=payload.preview_url+"?v="+Date.now();preview.style.display="block";}else{preview.removeAttribute("src");preview.style.display="none";}
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Run VAE Encode + Decode";}
}
async function runStandalone(){
 const file=document.getElementById("image").files[0],button=document.getElementById("standalone"),report=document.getElementById("report");
 if(!file){report.textContent="Choose the same reference image used for Test 001.";return;}
 button.disabled=true;button.textContent="Running standalone VAE…";report.textContent="Loading standalone VAE, encoding and decoding…";
 const data=new FormData();data.append("image",file);data.append("width",document.getElementById("width").value);data.append("height",document.getElementById("height").value);
 try{
  const response=await fetch("/api/standalone-roundtrip",{method:"POST",body:data}),payload=await response.json();
  fullReport=JSON.stringify(payload,null,2);report.textContent=fullReport;
  const preview=document.getElementById("preview");
  if(payload.preview_url){preview.src=payload.preview_url+"?v="+Date.now();preview.style.display="block";}else{preview.removeAttribute("src");preview.style.display="none";}
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test 002 · Standalone VAE";}
}
async function copyAll(){
 const value=fullReport||document.getElementById("report").textContent;
 try{await navigator.clipboard.writeText(value);document.getElementById("status").textContent="Copied.";}
 catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}
}
</script></body></html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    path = Path(load_settings()["video_vae_path"]).expanduser()
    return jsonify({"app": "LTX-2 VAE Encode/Decode Debug", "port": 5555, "checkpoint_exists": path.is_file()})


@app.post("/api/vae-roundtrip")
def vae_roundtrip():
    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify({"error": "Select a reference image."}), 400
    width, height = int(request.form.get("width", 768)), int(request.form.get("height", 512))
    if width < 64 or height < 64 or width % 32 or height % 32:
        return jsonify({"error": "Width and height must be at least 64 and divisible by 32."}), 400

    import time
    import numpy as np
    import torch
    from PIL import Image

    vae = state = pixels = encoded = decoded = None
    try:
        configure_comfy_imports()
        import comfy.model_management
        import comfy.sd
        import comfy.utils

        settings = load_settings()
        checkpoint = Path(settings["video_vae_path"]).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {checkpoint}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")

        image_payload = image_file.read()
        with Image.open(io.BytesIO(image_payload)) as source:
            source_size = list(source.size)
            rgb = np.asarray(source.convert("RGB")).copy()

        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        started = time.perf_counter()

        state, metadata = comfy.utils.load_torch_file(str(checkpoint), return_metadata=True)
        vae = comfy.sd.VAE(sd=state, metadata=metadata)
        vae.throw_exception_if_invalid()
        del state
        state = None
        if vae.latent_channels != 128 or vae.latent_dim != 3:
            raise RuntimeError(f"Unexpected VAE signature: channels={vae.latent_channels}, latent_dim={vae.latent_dim}")

        _, sy, sx = vae.downscale_index_formula
        target_width = (width // int(sx)) * int(sx)
        target_height = (height // int(sy)) * int(sy)
        image_tensor = torch.from_numpy(rgb).to(dtype=torch.float32).div_(255).unsqueeze(0)
        image_tensor = image_tensor.to(device=comfy.model_management.intermediate_device())
        pixels = comfy.utils.common_upscale(image_tensor.movedim(-1, 1), target_width, target_height, "bilinear", "center").movedim(1, -1)

        with torch.inference_mode():
            encoded = vae.encode(pixels[..., :3])
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - started
        if encoded.ndim != 5 or encoded.shape[1] != 128:
            raise RuntimeError(f"Unexpected latent tensor: {tuple(encoded.shape)}")

        decode_started = time.perf_counter()
        with torch.inference_mode():
            decoded = vae.decode(encoded)
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - decode_started
        if decoded.ndim != 5 or decoded.shape[-1] < 3:
            raise RuntimeError(f"Unexpected decoded tensor: {tuple(decoded.shape)}")

        latent = encoded.detach().float()
        output = decoded[0, 0, ..., :3].detach().float().clamp(0, 1)
        preview_buffer = io.BytesIO()
        preview_array = output.mul(255).round().to(device="cpu", dtype=torch.uint8).numpy()
        Image.fromarray(preview_array, mode="RGB").save(preview_buffer, format="PNG")
        preview_id = uuid.uuid4().hex
        _PREVIEWS.clear()
        _PREVIEWS[preview_id] = preview_buffer.getvalue()

        _BASELINE.clear()
        _BASELINE.update({
            "image_sha256": hashlib.sha256(image_payload).hexdigest(),
            "width": width, "height": height,
            "latent": encoded.detach().to(device="cpu", dtype=torch.float32).clone(),
            "decoded": decoded.detach().to(device="cpu", dtype=torch.float32).clone(),
        })
        return jsonify({
            "test_id": "LTX2-VAE-ENCODE-DECODE-001",
            "result": "PASS",
            "backend": "ComfyUI native VAE reference baseline",
            "checkpoint": str(checkpoint),
            "source_image_size": source_size,
            "preprocessed_size": [target_width, target_height],
            "latent_shape": list(encoded.shape),
            "latent_dtype": str(encoded.dtype),
            "latent_min": round(float(latent.min()), 6),
            "latent_max": round(float(latent.max()), 6),
            "latent_mean": round(float(latent.mean()), 6),
            "latent_std": round(float(latent.std(unbiased=False)), 6),
            "decoded_shape": list(decoded.shape),
            "decoded_dtype": str(decoded.dtype),
            "decoded_min": round(float(decoded.min()), 6),
            "decoded_max": round(float(decoded.max()), 6),
            "encode_seconds": round(encode_seconds, 3),
            "decode_seconds": round(decode_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "cuda_allocated_mb": round(torch.cuda.memory_allocated(0) / 1048576, 1),
            "preview_url": "/api/preview/" + preview_id,
            "disk_writes": False,
        })
    except Exception as exc:
        log.exception("VAE encode/decode test failed")
        return jsonify({"test_id": "LTX2-VAE-ENCODE-DECODE-001", "result": "ERROR", "error": f"{type(exc).__name__}: {exc}"}), 500
    finally:
        vae = state = encoded = decoded = pixels = None
        gc.collect()
        try:
            import comfy.model_management
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



@app.post("/api/standalone-roundtrip")
def standalone_roundtrip():
    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify({"error": "Select the same reference image used for Test 001."}), 400
    width, height = int(request.form.get("width", 768)), int(request.form.get("height", 512))
    if width < 64 or height < 64 or width % 32 or height % 32:
        return jsonify({"error": "Width and height must be at least 64 and divisible by 32."}), 400
    import time
    import numpy as np
    import torch
    from PIL import Image
    vae = encoded = decoded = pixels = None
    try:
        configure_comfy_imports()
        import comfy.model_management
        import comfy.utils
        from standalone_video_vae.runtime import StandaloneVideoVAE
        checkpoint = Path(load_settings()["video_vae_path"]).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {checkpoint}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")
        image_payload = image_file.read()
        image_hash = hashlib.sha256(image_payload).hexdigest()
        with Image.open(io.BytesIO(image_payload)) as source:
            source_size = list(source.size)
            rgb = np.asarray(source.convert("RGB")).copy()
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        started = time.perf_counter()
        image_tensor = torch.from_numpy(rgb).to(dtype=torch.float32).div_(255).unsqueeze(0)
        image_tensor = image_tensor.to(device=comfy.model_management.intermediate_device())
        target_width, target_height = (width // 32) * 32, (height // 32) * 32
        pixels = comfy.utils.common_upscale(
            image_tensor.movedim(-1, 1), target_width, target_height, "bilinear", "center"
        ).movedim(1, -1)
        vae = StandaloneVideoVAE(str(checkpoint), allow_tiled_fallback=False)
        with torch.inference_mode():
            encoded = vae.encode(pixels[..., :3])
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - started
        with torch.inference_mode():
            decoded = vae.decode(encoded)
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - started - encode_seconds
        latent_cpu = encoded.detach().float().cpu()
        decoded_cpu = decoded.detach().float().cpu()
        same_input = (_BASELINE.get("image_sha256") == image_hash
                      and _BASELINE.get("width") == width and _BASELINE.get("height") == height)
        comparison = {"reference_available_for_same_input": bool(same_input)}
        if same_input:
            ref_latent, ref_decoded = _BASELINE["latent"], _BASELINE["decoded"]
            if ref_latent.shape == latent_cpu.shape and ref_decoded.shape == decoded_cpu.shape:
                ld = (latent_cpu - ref_latent).abs()
                dd = (decoded_cpu - ref_decoded).abs()
                comparison.update({
                    "latent_max_abs_difference": round(float(ld.max()), 7),
                    "latent_mean_abs_difference": round(float(ld.mean()), 7),
                    "decoded_max_abs_difference": round(float(dd.max()), 7),
                    "decoded_mean_abs_difference": round(float(dd.mean()), 7),
                })
            else:
                comparison.update({"shape_match": False,
                    "reference_latent_shape": list(ref_latent.shape),
                    "standalone_latent_shape": list(latent_cpu.shape),
                    "reference_decoded_shape": list(ref_decoded.shape),
                    "standalone_decoded_shape": list(decoded_cpu.shape)})
        parity_pass = False
        if comparison.get("reference_available_for_same_input") and "latent_mean_abs_difference" in comparison:
            parity_pass = (
                comparison["latent_mean_abs_difference"] <= 1e-4
                and comparison["latent_max_abs_difference"] <= 1e-3
                and comparison["decoded_mean_abs_difference"] <= 1e-4
                and comparison["decoded_max_abs_difference"] <= 1e-3
            )
        preview_array = decoded_cpu[0, 0, ..., :3].clamp(0, 1).mul(255).round().to(dtype=torch.uint8).numpy()
        preview_buffer = io.BytesIO()
        Image.fromarray(preview_array, mode="RGB").save(preview_buffer, format="PNG")
        preview_id = uuid.uuid4().hex
        _PREVIEWS.clear()
        _PREVIEWS[preview_id] = preview_buffer.getvalue()
        return jsonify({
            "test_id": "LTX2-VAE-STANDALONE-ENCODE-DECODE-002",
            "result": "PASS" if parity_pass else "FAIL",
            "backend": "Studio standalone VideoVAE runtime",
            "compute_dtype": str(vae.dtype),
            "checkpoint": str(checkpoint),
            "source_image_size": source_size,
            "preprocessed_size": [target_width, target_height],
            "latent_shape": list(latent_cpu.shape),
            "latent_dtype": str(encoded.dtype),
            "latent_min": round(float(latent_cpu.min()), 6),
            "latent_max": round(float(latent_cpu.max()), 6),
            "latent_mean": round(float(latent_cpu.mean()), 6),
            "latent_std": round(float(latent_cpu.std(unbiased=False)), 6),
            "decoded_shape": list(decoded_cpu.shape),
            "decoded_dtype": str(decoded.dtype),
            "decoded_min": round(float(decoded_cpu.min()), 6),
            "decoded_max": round(float(decoded_cpu.max()), 6),
            "encode_seconds": round(encode_seconds, 3),
            "decode_seconds": round(decode_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "cuda_allocated_mb": round(torch.cuda.memory_allocated(0) / 1048576, 1),
            "comparison_to_test_001": comparison,
            "preview_url": "/api/preview/" + preview_id,
            "disk_writes": False,
        })
    except Exception as exc:
        log.exception("Standalone VAE encode/decode test failed")
        return jsonify({"test_id": "LTX2-VAE-STANDALONE-ENCODE-DECODE-002", "result": "ERROR",
                        "error": f"{type(exc).__name__}: {exc}"}), 500
    finally:
        if vae is not None:
            try:
                vae.close()
            except Exception:
                log.exception("Standalone VAE cleanup failed")
        vae = encoded = decoded = pixels = None
        gc.collect()
        try:
            import comfy.model_management
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/api/preview/<preview_id>")
def preview(preview_id: str):
    content = _PREVIEWS.get(preview_id)
    if content is None:
        return jsonify({"error": "Preview expired; run the test again."}), 404
    return send_file(io.BytesIO(content), mimetype="image/png")


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image upload exceeds the 20 MB limit."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
