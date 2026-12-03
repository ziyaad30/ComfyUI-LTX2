from __future__ import annotations

import io
import json
import logging
import sys
import traceback
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
SETTINGS_PATH = ROOT / "settings.json"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

DEFAULT_SETTINGS = {
    "comfyui_root": r"C:\Users\User\PycharmProjects\pythonProject",
    "video_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_video_vae_bf16.safetensors",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
logging.basicConfig(level=logging.INFO, format="[LTX2-VAE-DEBUG] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2VaeDebug")
_VIDEO_PREVIEWS: dict[str, bytes] = {}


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
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}.secondary{background:#303b4b;color:#e8edf5}.report-head{display:flex;align-items:center;justify-content:space-between;gap:12px}.report-head label{margin:0}video{display:none;width:100%;margin-top:14px;border-radius:8px;background:#080a0e}
button:disabled{opacity:.55;cursor:wait}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;color:#cbd8e8;min-height:70px}
.note{font-size:12px;color:#98a6b8;line-height:1.5}
a{color:#9fc5ff}
@media(max-width:520px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body><div class="wrap">
<h1>LTX-2 VAE Debug Bench</h1>
<p class="sub">Isolated reference test on port 5555. This does not start or modify the production Studio app.</p>
<div class="panel">
<label for="image">Reference image (PNG, JPG or WebP)</label>
<input id="image" type="file" accept="image/png,image/jpeg,image/webp">
<div class="grid">
<div><label for="width">Target width</label><input id="width" type="number" min="64" step="32" value="768"></div>
<div><label for="height">Target height</label><input id="height" type="number" min="64" step="32" value="512"></div>
</div>
<div style="display:flex;gap:10px;flex-wrap:wrap"><button id="inspect" class="secondary" onclick="inspectCheckpoint()">Run Test 006 · Inspect VAE checkpoint</button><button id="map" class="secondary" onclick="mapArchitecture()">Run Test 007 · Map VAE architecture</button><button id="manifest" class="secondary" onclick="mapManifest()">Run Test 008 · Tensor manifest</button><button id="audit" class="secondary" onclick="auditConfig()">Run Test 009 · ComfyUI config audit</button><button id="standalone" class="secondary" onclick="testStandalone()">Run Test 010 · Standalone VAE model parity</button><button id="cudaDecode" class="secondary" onclick="testCudaDecode()">Run Test 011 · Load weights + CUDA decode</button><button id="run" onclick="runEncode()">Run MP4 round-trip test</button></div>
<p class="note">Test 006 inspects checkpoint metadata. Test 007 maps the VAE architecture. Test 008 inventories tensor names, shapes and dtypes. Test 009 checks the checkpoint config, including its explicit override of ComfyUI's v2 defaults. Test 010 constructs the standalone PyTorch VAE graph on meta and checks every parameter shape; no weights are loaded. Test 011 loads the actual checkpoint tensors onto CUDA as FP16 (for GTX 1650 compatibility) and runs a minimal decode. Test 005 remains the temporary ComfyUI reference encode and MP4 round-trip. Nothing is saved.</p>
</div>
<div class="panel"><div class="report-head"><label>Test report</label><button class="secondary" onclick="copyReport()" type="button">▢ Copy all</button></div><pre id="result">Waiting for an image.</pre><video id="preview" controls playsinline></video><p class="note" id="copyStatus" aria-live="polite"></p></div>
</div>
<script>
let latestReportText="";
function displayReport(payload){
 latestReportText=JSON.stringify(payload,null,2);
 let shown=payload;
 if(payload && (payload.test_id==="LTX2-VAE-CHECKPOINT-INSPECT-006" || payload.test_id==="LTX2-VAE-ARCHITECTURE-MAP-007" || payload.test_id==="LTX2-VAE-TENSOR-MANIFEST-008" || payload.test_id==="LTX2-VAE-COMFY-CONFIG-AUDIT-009" || payload.test_id==="LTX2-STANDALONE-VIDEO-VAE-PARITY-010")){
  shown={};
  for(const key of ["test_id","result","checkpoint","checkpoint_tensor_count","standalone_state_dict_tensor_count","matched_tensor_count","ignored_legacy_statistics_count","ignored_legacy_statistics","ignored_legacy_shape_mismatches","missing_model_keys","unexpected_model_keys","shape_mismatches","total_mismatch_count","model_device","weights_loaded","config_source","comfyui_default_timestep_conditioning","checkpoint_timestep_conditioning","timestep_conditioning_is_metadata_override","config_fields_checked","config_fields_matched","mismatched_fields","actual_core_config","encoder_stage_count","decoder_stage_count","tensor_count","parameter_count","dtype_counts","module_type_counts","module_group_count","top_module_groups","top_level_key_groups","latent_channels","encoder_base_channels","decoder_base_channels","patch_size","encoder_stage_count","decoder_stage_count","encoder_stages","decoder_stages","tensor_groups","distinct_shape_count","largest_shape_groups","cuda_device","cuda_total_vram_mb","cuda_free_mb","estimated_fp16_weight_mb","required_reserve_mb","compute_device","compute_dtype","source_checkpoint_dtype","cpu_fallback","checkpoint_weight_tensor_reads","model_parameter_tensors_loaded","input_latent_shape","output_video_shape","output_finite","output_min","output_max","cuda_allocated_after_load_mb","cuda_peak_allocated_mb","elapsed_seconds","error"]){
   if(payload[key]!==undefined)shown[key]=payload[key];
  }
 }else if(payload && typeof payload==="object"){
  shown={...payload};
  delete shown.traceback;
  for(const [key,value] of Object.entries(shown)){
   if(Array.isArray(value)&&value.length>8)shown[key]=value.slice(0,8).concat(["… "+(value.length-8)+" more"]);
   else if(value&&typeof value==="object"&&!Array.isArray(value)){
    const entries=Object.entries(value);
    if(entries.length>10)shown[key]=Object.fromEntries(entries.slice(0,10));
   }
  }
 }
 document.getElementById("result").textContent=JSON.stringify(shown,null,2);
}
async function mapArchitecture(){
 const button=document.getElementById("map");
 button.disabled=true;button.textContent="Mapping architecture…";
 document.getElementById("result").textContent="Reading VAE config and tensor shapes…";
 try{
  const response=await fetch("/api/architecture-map",{method:"POST"});
  displayReport(await response.json());
 }catch(error){displayReport({error:String(error)});}
 finally{button.disabled=false;button.textContent="Run Test 007 · Map VAE architecture";}
}
async function mapManifest(){
 const button=document.getElementById("manifest");
 button.disabled=true;button.textContent="Building tensor manifest…";
 document.getElementById("result").textContent="Reading all tensor names, shapes and dtypes…";
 try{
  const response=await fetch("/api/tensor-manifest",{method:"POST"});
  displayReport(await response.json());
 }catch(error){displayReport({error:String(error)});}
 finally{button.disabled=false;button.textContent="Run Test 008 · Tensor manifest";}
}
async function auditConfig(){
 const button=document.getElementById("audit");
 button.disabled=true;button.textContent="Comparing configs…";
 document.getElementById("result").textContent="Comparing checkpoint config with ComfyUI's LTX-2 VAE v2 definition…";
 try{
  const response=await fetch("/api/config-audit",{method:"POST"});
  displayReport(await response.json());
 }catch(error){displayReport({error:String(error)});}
 finally{button.disabled=false;button.textContent="Run Test 009 · ComfyUI config audit";}
}
async function testStandalone(){
 const button=document.getElementById("standalone");
 button.disabled=true;button.textContent="Building standalone model…";
 document.getElementById("result").textContent="Constructing the real VAE module graph on meta and comparing every checkpoint tensor shape…";
 try{
  const response=await fetch("/api/standalone-vae-parity",{method:"POST"});
  displayReport(await response.json());
 }catch(error){displayReport({error:String(error)});}
 finally{button.disabled=false;button.textContent="Run Test 010 · Standalone VAE model parity";}
}
async function testCudaDecode(){
 const button=document.getElementById("cudaDecode");
 button.disabled=true;button.textContent="Loading weights + decoding…";
 document.getElementById("result").textContent="Checking free VRAM, loading the real VAE checkpoint onto CUDA, then decoding a tiny latent…";
 try{
  const response=await fetch("/api/standalone-vae-cuda-decode",{method:"POST"});
  displayReport(await response.json());
 }catch(error){displayReport({error:String(error)});}
 finally{button.disabled=false;button.textContent="Run Test 011 · Load weights + CUDA decode";}
}
async function inspectCheckpoint(){
 const button=document.getElementById("inspect");
 const result=document.getElementById("result");
 button.disabled=true;button.textContent="Inspecting checkpoint…";
 result.textContent="Inspecting checkpoint…";
 try{
  const response=await fetch("/api/checkpoint-inspect",{method:"POST"});
  const payload=await response.json();
  displayReport(payload);
 }catch(error){displayReport({error:String(error)});}
 finally{button.disabled=false;button.textContent="Run Test 006 · Inspect VAE checkpoint";}
}
async function runEncode(){
 const file=document.getElementById("image").files[0];
 if(!file){document.getElementById("result").textContent="Choose an image first.";return;}
 const button=document.getElementById("run");
 const result=document.getElementById("result");
 button.disabled=true;button.textContent="Encoding…";
 result.textContent="Loading the reference VAE and encoding image. Please wait…";
 const data=new FormData();data.append("image",file);
 data.append("width",document.getElementById("width").value);
 data.append("height",document.getElementById("height").value);
 try{
  const response=await fetch("/api/encode",{method:"POST",body:data});
  const payload=await response.json();
  displayReport(payload);
  const preview=document.getElementById("preview");
  if(payload.preview_url){preview.src=payload.preview_url;preview.style.display="block";}
  else{preview.removeAttribute("src");preview.style.display="none";}
 }catch(error){result.textContent=String(error);}
 finally{button.disabled=false;button.textContent="Run MP4 round-trip test";}
}
async function copyReport(){
 const reportText=latestReportText||document.getElementById("result").textContent;
 const status=document.getElementById("copyStatus");
 try{await navigator.clipboard.writeText(reportText);status.textContent="Report copied.";}
 catch(error){
  const area=document.createElement("textarea");area.value=reportText;document.body.appendChild(area);area.select();
  const copied=document.execCommand("copy");area.remove();
  status.textContent=copied?"Report copied.":"Clipboard access was blocked by the browser.";
 }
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

    suffix = Path(image.filename).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        return jsonify({"error": "Supported formats: PNG, JPG and WebP."}), 400

    try:
        configure_comfy_imports()
        from debug_video_vae import encode_reference_image
        report = encode_reference_image(
            image_bytes=image.read(),
            width=width,
            height=height,
            settings=load_settings(),
        )
        mp4_bytes = report.pop("_preview_mp4_bytes")
        _VIDEO_PREVIEWS.clear()
        preview_id = uuid.uuid4().hex
        _VIDEO_PREVIEWS[preview_id] = mp4_bytes
        report["preview_url"] = "/api/video-preview/" + preview_id
        return jsonify(report)
    except Exception as exc:
        log.exception("Reference VAE encode failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
        }), 500




@app.post("/api/checkpoint-inspect")
def checkpoint_inspect():
    try:
        from debug_vae_checkpoint import inspect_video_vae_checkpoint
        settings = load_settings()
        report = inspect_video_vae_checkpoint(settings["video_vae_path"])
        return jsonify(report)
    except Exception as exc:
        log.exception("Standalone VAE checkpoint inspection failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
        }), 500


@app.post("/api/architecture-map")
def architecture_map():
    try:
        from debug_vae_architecture import inspect_video_vae_architecture
        settings = load_settings()
        report = inspect_video_vae_architecture(settings["video_vae_path"])
        return jsonify(report)
    except Exception as exc:
        log.exception("Standalone VAE architecture mapping failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
        }), 500


@app.post("/api/tensor-manifest")
def tensor_manifest():
    try:
        from debug_vae_manifest import inspect_video_vae_manifest
        report = inspect_video_vae_manifest(load_settings()["video_vae_path"])
        return jsonify(report)
    except Exception as exc:
        log.exception("Standalone VAE tensor manifest failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
        }), 500


@app.post("/api/config-audit")
def config_audit():
    try:
        from debug_vae_config_audit import audit_video_vae_config
        report = audit_video_vae_config(load_settings()["video_vae_path"])
        return jsonify(report)
    except Exception as exc:
        log.exception("ComfyUI VAE config parity audit failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
        }), 500


@app.post("/api/standalone-vae-parity")
def standalone_vae_parity():
    try:
        from debug_standalone_video_vae import inspect_standalone_video_vae
        report = inspect_standalone_video_vae(load_settings()["video_vae_path"])
        return jsonify(report)
    except Exception as exc:
        log.exception("Standalone video VAE model parity failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
        }), 500

@app.post("/api/standalone-vae-cuda-decode")
def standalone_vae_cuda_decode():
    try:
        from debug_standalone_video_vae_cuda import run_standalone_video_vae_cuda_decode
        report = run_standalone_video_vae_cuda_decode(load_settings()["video_vae_path"])
        return jsonify(report)
    except Exception as exc:
        log.exception("Standalone CUDA VAE decode failed")
        trace_lines = traceback.format_exc().strip().splitlines()
        return jsonify({
            "test_id": "LTX2-STANDALONE-VIDEO-VAE-CUDA-DECODE-011",
            "result": "STANDALONE_VIDEO_VAE_CUDA_DECODE_ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": trace_lines[-8:],
            "cpu_fallback": False,
        }), 500


@app.get("/api/video-preview/<preview_id>")
def video_preview(preview_id: str):
    mp4_bytes = _VIDEO_PREVIEWS.get(preview_id)
    if mp4_bytes is None:
        return jsonify({"error": "Video preview has expired. Run the test again."}), 404
    return send_file(io.BytesIO(mp4_bytes), mimetype="video/mp4", as_attachment=False)

@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image upload exceeds the 20 MB limit."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
