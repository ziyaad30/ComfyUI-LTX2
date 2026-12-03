from __future__ import annotations

import json
import logging
import sys
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
SETTINGS_PATH = ROOT / "settings.json"
UPLOAD_DIR = ROOT / "debug_uploads"
OUTPUT_DIR = ROOT / "debug_outputs"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

DEFAULT_SETTINGS = {
    "comfyui_root": r"C:\Users\User\PycharmProjects\pythonProject",
    "video_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_video_vae_bf16.safetensors",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
logging.basicConfig(level=logging.INFO, format="[LTX2-VAE-DEBUG] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2VaeDebug")


def load_settings() -> dict:
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_PATH.is_file():
        try:
            stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                for key in DEFAULT_SETTINGS:
                    value = stored.get(key)
                    if value:
                        settings[key] = str(value)
        except (OSError, json.JSONDecodeError):
            log.warning("Could not read Studio settings; using debug defaults.")
    return settings


def configure_comfy_imports() -> Path:
    root = Path(load_settings()["comfyui_root"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ComfyUI source folder not found: {root}")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    return root


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 Video VAE Debug</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:36px 18px}.wrap{max-width:760px;margin:auto}
h1{font-size:25px;margin:0 0 8px}.sub{color:#9ba8b8;margin:0 0 24px;line-height:1.5}
.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:22px;margin:16px 0}
label{display:block;color:#bdc8d7;font-size:13px;margin:0 0 8px}
input{width:100%;box-sizing:border-box;background:#10151d;color:#e8edf5;border:1px solid #394657;border-radius:8px;padding:11px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;color:#cbd8e8;min-height:70px}
.note{font-size:12px;color:#98a6b8;line-height:1.5}
a{color:#9fc5ff}
@media(max-width:520px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body><div class="wrap">
<h1>LTX-2 Video VAE · Debug Bench</h1>
<p class="sub">Isolated reference test on port 5555. This does not start or modify the production Studio app.</p>
<div class="panel">
<label for="image">Reference image (PNG, JPG or WebP)</label>
<input id="image" type="file" accept="image/png,image/jpeg,image/webp">
<div class="grid">
<div><label for="width">Target width</label><input id="width" type="number" min="64" step="32" value="768"></div>
<div><label for="height">Target height</label><input id="height" type="number" min="64" step="32" value="512"></div>
</div>
<button id="run" onclick="runEncode()">Run reference encode</button>
<p class="note">First milestone: capture the exact ComfyUI reference latent shape, dtype, scaling metadata and timing. The independent encoder comes after this baseline is verified.</p>
</div>
<div class="panel"><label>Encoding report</label><pre id="result">Waiting for an image.</pre><div id="download"></div></div>
</div>
<script>
async function runEncode(){
 const file=document.getElementById("image").files[0];
 if(!file){document.getElementById("result").textContent="Choose an image first.";return;}
 const button=document.getElementById("run");
 const result=document.getElementById("result");
 const download=document.getElementById("download");
 button.disabled=true;button.textContent="Encoding…";download.textContent="";
 result.textContent="Loading the reference VAE and encoding image. Please wait…";
 const data=new FormData();data.append("image",file);
 data.append("width",document.getElementById("width").value);
 data.append("height",document.getElementById("height").value);
 try{
  const response=await fetch("/api/encode",{method:"POST",body:data});
  const payload=await response.json();
  result.textContent=JSON.stringify(payload,null,2);
  if(payload.latent_file){
   const link=document.createElement("a");link.href=payload.latent_file;link.textContent="Download reference latent (.pt)";
   download.appendChild(link);
  }
 }catch(error){result.textContent=String(error);}
 finally{button.disabled=false;button.textContent="Run reference encode";}
}
</script></body></html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    settings = load_settings()
    vae_path = Path(settings["video_vae_path"]).expanduser()
    return jsonify({
        "app": "LTX-2 Video VAE Debug Bench",
        "port": 5555,
        "vae_file_exists": vae_path.is_file(),
        "vae_path": str(vae_path),
    })


@app.post("/api/encode")
def encode():
    image = request.files.get("image")
    if image is None or not image.filename:
        return jsonify({"error": "Select an image file."}), 400

    width = int(request.form.get("width", "768"))
    height = int(request.form.get("height", "512"))
    if width < 64 or height < 64 or width % 32 or height % 32:
        return jsonify({"error": "Width and height must be at least 64 and divisible by 32."}), 400

    suffix = Path(secure_filename(image.filename)).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        return jsonify({"error": "Supported formats: PNG, JPG and WebP."}), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    image.save(image_path)

    try:
        configure_comfy_imports()
        from debug_video_vae import encode_reference_image
        report = encode_reference_image(
            image_path=image_path,
            width=width,
            height=height,
            settings=load_settings(),
            output_dir=OUTPUT_DIR,
        )
        report["latent_file"] = f"/api/latent/{report.pop('latent_filename')}"
        return jsonify(report)
    except Exception as exc:
        log.exception("Reference VAE encode failed")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    finally:
        try:
            image_path.unlink(missing_ok=True)
        except OSError:
            pass


@app.get("/api/latent/<filename>")
def download_latent(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".pt"):
        return jsonify({"error": "Invalid latent filename."}), 400
    return send_file(OUTPUT_DIR / safe_name, as_attachment=True)


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image upload exceeds the 20 MB limit."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
