from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
SETTINGS_PATH = ROOT / "settings.json"
DEFAULT_COMFY_ROOT = r"C:\Users\User\PycharmProjects\pythonProject"

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 Standalone Runtime Tests</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:820px;margin:auto}h1{font-size:24px;margin:0 0 8px}
p{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:20px;margin:16px 0}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:80px;color:#cbd8e8}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px}
</style></head><body><main class="wrap">
<h1>LTX-2 · Standalone Runtime Debug</h1>
<p>Isolated test bench on port 5557. Production app and generation engines are not modified by these tests.</p>
<section class="panel">
<strong>Test 001 · Utility parity</strong>
<p>Compares the new standalone implementations against the currently installed ComfyUI implementations using deterministic CPU tensors. Covers timestep embeddings, video/audio patchification, mask resizing and I2V center-crop bilinear resizing.</p>
<button id="run" onclick="runTest()">Run Test 001</button>
</section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div>
<pre id="report">Ready. Run Test 001.</pre><p class="note" id="status"></p></section>
</main><script>
let reportText="";
async function runTest(){
 const b=document.getElementById("run"),r=document.getElementById("report");
 b.disabled=true;b.textContent="Running parity tests…";r.textContent="Comparing standalone helpers with ComfyUI reference implementations…";
 try{const res=await fetch("/api/test-001",{method:"POST"});const data=await res.json();reportText=JSON.stringify(data,null,2);r.textContent=reportText;}
 catch(e){reportText=String(e);r.textContent=reportText;}
 finally{b.disabled=false;b.textContent="Run Test 001";}
}
async function copyAll(){const t=reportText||document.getElementById("report").textContent;try{await navigator.clipboard.writeText(t);document.getElementById("status").textContent="Copied.";}catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""

app = Flask(__name__)


def _settings():
    if SETTINGS_PATH.is_file():
        try:
            value = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            root = value.get("comfyui_root") if isinstance(value, dict) else None
            if root:
                return str(Path(root).expanduser())
        except Exception:
            pass
    return DEFAULT_COMFY_ROOT


def _max_diff(a, b):
    import torch
    if tuple(a.shape) != tuple(b.shape):
        raise AssertionError(f"shape mismatch: {tuple(a.shape)} != {tuple(b.shape)}")
    if a.numel() == 0:
        return 0.0
    return float((a.detach().float() - b.detach().float()).abs().max().item())


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/test-001")
def test_001():
    started = time.perf_counter()
    try:
        import torch
        import torch.nn.functional as F

        comfy_root = Path(_settings()).resolve()
        if not comfy_root.is_dir():
            raise FileNotFoundError(f"ComfyUI root not found: {comfy_root}")
        if str(comfy_root) not in sys.path:
            sys.path.insert(0, str(comfy_root))

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        import comfy.utils
        from comfy.ldm.lightricks.model import get_timestep_embedding
        from comfy.ldm.lightricks.symmetric_patchifier import (
            AudioPatchifier as ComfyAudioPatchifier,
            SymmetricPatchifier as ComfySymmetricPatchifier,
        )
        from studio.standalone_runtime.primitives import (
            AudioPatchifier,
            SymmetricPatchifier,
            common_upscale,
            get_timestep_embedding as standalone_timestep,
            reshape_mask,
        )

        torch.manual_seed(20261203)
        comparisons = {}

        times = torch.tensor([0.0, 0.125, 0.5, 0.875, 1.0], dtype=torch.float32)
        reference = get_timestep_embedding(times, 256)
        candidate = standalone_timestep(times, 256)
        comparisons["timestep_embedding_max_abs"] = _max_diff(reference, candidate)

        video = torch.randn(1, 128, 2, 4, 6)
        ref_patch, ref_coords = ComfySymmetricPatchifier(1, start_end=True).patchify(video)
        new_patch, new_coords = SymmetricPatchifier(1, start_end=True).patchify(video)
        comparisons["video_patchify_max_abs"] = _max_diff(ref_patch, new_patch)
        comparisons["video_patch_coordinates_max_abs"] = _max_diff(ref_coords, new_coords)
        ref_video = ComfySymmetricPatchifier(1, start_end=True).unpatchify(
            ref_patch, 4, 6, 2, 128
        )
        new_video = SymmetricPatchifier(1, start_end=True).unpatchify(
            new_patch, 4, 6, 2, 128
        )
        comparisons["video_unpatchify_max_abs"] = _max_diff(ref_video, new_video)

        audio = torch.randn(1, 8, 12, 16)
        ref_audio, ref_audio_coords = ComfyAudioPatchifier(1, start_end=True).patchify(audio)
        new_audio, new_audio_coords = AudioPatchifier(1, start_end=True).patchify(audio)
        comparisons["audio_patchify_max_abs"] = _max_diff(ref_audio, new_audio)
        comparisons["audio_patch_coordinates_max_abs"] = _max_diff(ref_audio_coords, new_audio_coords)

        mask2d = torch.rand(2, 1, 12, 16)
        ref_mask2d = comfy.utils.reshape_mask(mask2d, (2, 4, 24, 32))
        new_mask2d = reshape_mask(mask2d, (2, 4, 24, 32))
        comparisons["mask_2d_max_abs"] = _max_diff(ref_mask2d, new_mask2d)

        mask3d = torch.rand(1, 1, 3, 8, 10)
        ref_mask3d = comfy.utils.reshape_mask(mask3d, (1, 2, 5, 16, 20))
        new_mask3d = reshape_mask(mask3d, (1, 2, 5, 16, 20))
        comparisons["mask_3d_max_abs"] = _max_diff(ref_mask3d, new_mask3d)

        image = torch.rand(1, 3, 640, 1152)
        ref_image = comfy.utils.common_upscale(image, 768, 512, "bilinear", "center")
        new_image = common_upscale(image, 768, 512, "bilinear", "center")
        comparisons["i2v_center_bilinear_upscale_max_abs"] = _max_diff(ref_image, new_image)

        max_error = max(comparisons.values())
        passed = max_error == 0.0
        return jsonify({
            "test_id": "LTX2-STANDALONE-UTILITY-PARITY-001",
            "result": "PASS" if passed else "FAIL",
            "backend": "Standalone utility primitives vs installed ComfyUI references",
            "device": "CPU deterministic reference tensors",
            "comfyui_root": str(comfy_root),
            "comparisons": comparisons,
            "max_abs_difference": max_error,
            "disk_writes": False,
            "production_files_modified": False,
            "total_seconds": round(time.perf_counter() - started, 3),
        })
    except Exception as exc:
        return jsonify({
            "test_id": "LTX2-STANDALONE-UTILITY-PARITY-001",
            "result": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5557, threaded=True, debug=False)
