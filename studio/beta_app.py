from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parent
BETA_SETTINGS_PATH = ROOT / "beta_settings.json"

DEFAULT_BETA_SETTINGS: dict[str, str] = {
    "gguf_path": r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\ltx-2.3-22b-distilled-1.1-Q3_K_S.gguf",
    "gemma_model_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\gemma-3-12b-it-Q3_K_S.gguf",
    "connector_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
    "video_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_video_vae.safetensors",
    "audio_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_audio_vae.safetensors",
}

app = Flask(__name__)


def load_beta_settings() -> dict[str, str]:
    settings = DEFAULT_BETA_SETTINGS.copy()
    if BETA_SETTINGS_PATH.is_file():
        try:
            saved = json.loads(BETA_SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in settings:
                    value = saved.get(key)
                    if value is not None and str(value).strip():
                        settings[key] = str(value).strip()
        except (OSError, json.JSONDecodeError):
            app.logger.warning("Ignoring unreadable beta_settings.json")
    return settings


def save_beta_settings(payload: dict[str, Any]) -> dict[str, str]:
    settings = {
        key: str(payload.get(key, "")).strip()
        for key in DEFAULT_BETA_SETTINGS
    }
    BETA_SETTINGS_PATH.write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )
    return settings


def checkpoint_status(settings: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        key: {
            "path": value,
            "exists": Path(value).expanduser().is_file(),
        }
        for key, value in settings.items()
    }


BETA_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 Studio Beta</title>
<style>
:root{color-scheme:dark;font:15px/1.5 Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{max-width:900px;margin:40px auto;padding:0 20px}h1{margin-bottom:4px}
.sub{color:#9aa8bb;margin:0 0 28px}.panel{background:#191f29;border:1px solid #303b4b;border-radius:12px;padding:22px;margin:18px 0}
label{display:block;color:#b8c4d5;margin:15px 0 5px}input{box-sizing:border-box;width:100%;padding:11px;border-radius:7px;border:1px solid #465367;background:#0e131a;color:#f4f7fb}
button{margin-top:20px;padding:11px 18px;border:0;border-radius:7px;background:#8bb8ff;color:#101722;font-weight:700;cursor:pointer}
#status{white-space:pre-wrap;color:#b9c9dc}.warning{color:#f0c879}
</style></head>
<body>
<h1>LTX-2.3 Studio <span class="warning">BETA</span></h1>
<p class="sub">Isolated beta configuration · production settings and runtime are not loaded.</p>
<section class="panel"><h2>Beta checkpoints</h2>
<form id="settings"></form><button form="settings" type="submit">Save beta settings</button>
</section>
<section class="panel"><h2>Checkpoint status</h2><div id="status">Checking…</div></section>
<script>
const fields=[
 ["gguf_path","LTX-2.3 diffusion GGUF"],["gemma_model_path","Gemma 3 GGUF"],
 ["connector_path","V2 aggregate projection checkpoint"],["video_vae_path","Beta video VAE"],
 ["audio_vae_path","Beta audio VAE"]
];
const form=document.getElementById("settings");
for(const [id,label] of fields){const l=document.createElement("label");l.htmlFor=id;l.textContent=label;const i=document.createElement("input");i.id=id;i.name=id;i.required=true;form.append(l,i);}
async function refresh(){
 const r=await fetch("/api/status"),d=await r.json();
 for(const [id,value] of Object.entries(d.settings)){const e=document.getElementById(id);if(e)e.value=value;}
 document.getElementById("status").textContent=Object.entries(d.checkpoints).map(([k,v])=>(v.exists?"✓ ":"✗ ")+k+": "+(v.exists?"found":"not found")).join("\n");
}
form.addEventListener("submit",async e=>{e.preventDefault();const data={};for(const [id] of fields)data[id]=document.getElementById(id).value;
 const r=await fetch("/api/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
 const d=await r.json();document.getElementById("status").textContent=d.saved?"Beta settings saved.\n"+Object.entries(d.checkpoints).map(([k,v])=>(v.exists?"✓ ":"✗ ")+k+": "+(v.exists?"found":"not found")).join("\n"):d.error;
});
refresh();
</script></body></html>"""


@app.get("/")
def beta_index():
    return render_template_string(BETA_PAGE)


@app.get("/api/status")
def beta_status():
    settings = load_beta_settings()
    return jsonify({
        "application": "LTX-2.3 Studio Beta",
        "production_runtime_loaded": False,
        "settings_file": str(BETA_SETTINGS_PATH),
        "settings": settings,
        "checkpoints": checkpoint_status(settings),
        "generation_ready": False,
        "message": "Beta checkpoint configuration is isolated. V2 generation runtime is not wired yet.",
    })


@app.post("/api/settings")
def beta_save_settings():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"saved": False, "error": "Expected a JSON object."}), 400
    settings = save_beta_settings(payload)
    return jsonify({
        "saved": True,
        "settings": settings,
        "checkpoints": checkpoint_status(settings),
        "production_settings_modified": False,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7861, threaded=True, debug=False)
