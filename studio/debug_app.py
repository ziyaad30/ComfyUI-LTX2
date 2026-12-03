from __future__ import annotations

import logging
import time
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

DEFAULT_CONNECTOR = r"C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors"
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="[LTX23-CONNECTOR-INVENTORY] %(levelname)s: %(message)s")
log = logging.getLogger("LTX23ConnectorInventory")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 Connector Checkpoint Inventory</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:900px;margin:auto}h1{font-size:25px;margin:0 0 8px}
.sub,.note{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:20px;margin:16px 0}
label{display:block;font-size:13px;color:#bdc8d7;margin:12px 0 6px}
input{box-sizing:border-box;width:100%;background:#10151d;color:#e8edf5;border:1px solid #394657;border-radius:8px;padding:10px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:90px;color:#cbd8e8}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px}
</style></head><body><main class="wrap">
<h1>LTX-2.3 · Connector Checkpoint Inventory</h1>
<p class="sub">Compact, header-only inspection. No Gemma inference, CUDA, tensor payload loading, or production changes.</p>
<section class="panel">
<label for="connector">LTX-2.3 embeddings connector checkpoint</label>
<input id="connector" value="C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors">
<p class="note">Reports tensor groups, a few sample keys, and relevant projection keys only. No full tensor listing.</p>
<button id="run" onclick="runTest()">Inspect connector checkpoint</button>
</section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Ready.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";
async function runTest(){
 const button=document.getElementById("run"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Reading checkpoint header…";report.textContent="Inspecting tensor metadata…";
 try{const response=await fetch("/api/test/connector-inventory",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({connector_path:document.getElementById("connector").value})});
 const result=await response.json();fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Inspect connector checkpoint";}
}
async function copyAll(){const value=fullReport||document.getElementById("report").textContent;
 try{await navigator.clipboard.writeText(value);document.getElementById("status").textContent="Copied.";}
 catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def _inspect_checkpoint(path: Path) -> dict:
    from safetensors import safe_open

    if not path.is_file():
        raise FileNotFoundError(f"Connector checkpoint not found: {path}")

    with safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        keys = sorted(sf.keys())
        groups = Counter()
        dtypes = Counter()
        samples = []
        relevant = []
        for key in keys:
            parts = key.split(".")
            groups[parts[0]] += 1
            view = sf.get_slice(key)
            dtype = str(view.get_dtype())
            dtypes[dtype] += 1
            shape = list(view.get_shape())
            if len(samples) < 8:
                samples.append({"name": key, "shape": shape, "dtype": dtype})
            low = key.lower()
            if any(term in low for term in ("video", "audio", "aggregate_embed", "connector")):
                if len(relevant) < 20:
                    relevant.append({"name": key, "shape": shape, "dtype": dtype})

    return {
        "tensor_count": len(keys),
        "metadata_keys": sorted(metadata.keys()),
        "metadata_config_present": "config" in metadata,
        "metadata_values_omitted": True,
        "dtype_counts": dict(dtypes),
        "top_level_groups": dict(groups.most_common(12)),
        "sample_tensors": samples,
        "relevant_tensors_first_20": relevant,
        "relevant_tensors_truncated": sum(
            1 for key in keys
            if any(term in key.lower() for term in ("video", "audio", "aggregate_embed", "connector"))
        ) > len(relevant),
    }


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"app": "LTX-2.3 connector checkpoint inventory",
                    "test_id": "LTX23-CONNECTOR-INVENTORY-001",
                    "disk_writes": False})


@app.post("/api/test/connector-inventory")
def connector_inventory_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        inventory = _inspect_checkpoint(path)
        return jsonify({
            "test_id": "LTX23-CONNECTOR-INVENTORY-001",
            "result": "PASS",
            **inventory,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.exception("Connector inventory failed")
        return jsonify({
            "test_id": "LTX23-CONNECTOR-INVENTORY-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
