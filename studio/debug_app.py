from __future__ import annotations

import json
import struct
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string

app = Flask(__name__)

UPSCALE_CHECKPOINT = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\latent_upscale_models\ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
)

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 Spatial Upscaler Tests</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:900px;margin:auto}
.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:20px;margin:16px 0}
.sub,.note{color:#9ba8b8;line-height:1.5}.note{font-size:12px}
h1{font-size:25px;margin:0 0 8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:70px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:10px 14px;font-weight:700;cursor:pointer;margin:5px 8px 5px 0}
button:disabled{opacity:.55;cursor:wait}
.path{font:12px Consolas,monospace;overflow-wrap:anywhere;color:#c9d6e5}
</style>
</head>
<body><main class="wrap">
<h1>LTX-2.3 · Spatial Upscaler Test Bench</h1>
<p class="sub">Isolated testing with pre-generated video. T2V and I2V generation engines and sampler are not part of this test bench.</p>
<section class="panel">
<strong>Test 1 · Checkpoint header and architecture inventory</strong>
<p class="note">Reads only the safetensors header. It does not load the 996 MB tensor payload, allocate CUDA memory, encode video, or modify files.</p>
<p class="path">ltx-2.3-spatial-upscaler-x2-1.1.safetensors</p>
<button id="run" type="button" onclick="runInventory()">Inspect checkpoint</button>
</section>
<section class="panel">
<strong>Report</strong>
<pre id="report">Ready · run Test 1 to verify the local checkpoint and its tensor schema.</pre>
<button type="button" onclick="navigator.clipboard.writeText(document.getElementById('report').textContent)">Copy all</button>
</section>
</main>
<script>
async function runInventory(){
  const button=document.getElementById('run'), report=document.getElementById('report');
  button.disabled=true; report.textContent='Inspecting checkpoint header…';
  try{
    const response=await fetch('/api/test/upscaler-checkpoint',{method:'POST'});
    const data=await response.json();
    report.textContent=JSON.stringify(data,null,2);
  }catch(error){
    report.textContent=JSON.stringify({test_id:'LTX23-SPATIAL-UPSCALER-CHECKPOINT-001',result:'ERROR',error:String(error)},null,2);
  }finally{button.disabled=false;}
}
</script>
</body></html>
"""


def _read_safetensors_header(path: Path) -> tuple[dict, dict]:
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("File is too small to contain a safetensors header.")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size <= 0 or header_size > min(file_size - 8, 64 * 1024 * 1024):
            raise ValueError(f"Invalid safetensors header length: {header_size}")
        raw_header = stream.read(header_size)
    header = json.loads(raw_header.decode("utf-8"))
    metadata = header.pop("__metadata__", {}) or {}
    return header, metadata


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/test/upscaler-checkpoint")
def inspect_upscaler_checkpoint():
    started = time.perf_counter()
    report = {
        "test_id": "LTX23-SPATIAL-UPSCALER-CHECKPOINT-001",
        "result": "FAIL",
        "checkpoint": UPSCALE_CHECKPOINT.name,
        "disk_writes": 0,
        "production_files_modified": False,
    }
    try:
        if not UPSCALE_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {UPSCALE_CHECKPOINT}")
        tensors, metadata = _read_safetensors_header(UPSCALE_CHECKPOINT)
        if not tensors:
            raise ValueError("Safetensors header contains no tensors.")

        dtypes = {}
        total_parameters = 0
        shape_samples = []
        for name, entry in tensors.items():
            dtype = str(entry.get("dtype", "unknown"))
            dtypes[dtype] = dtypes.get(dtype, 0) + 1
            shape = entry.get("shape", [])
            count = 1
            for dimension in shape:
                count *= int(dimension)
            total_parameters += count
            if len(shape_samples) < 8:
                shape_samples.append({"name": name, "shape": shape, "dtype": dtype})

        config_text = metadata.get("config")
        config = None
        if config_text:
            try:
                config = json.loads(config_text)
            except (TypeError, json.JSONDecodeError):
                config = {"metadata_config": str(config_text)[:500]}

        expected_input_channels = any(
            entry.get("shape") and 128 in entry["shape"]
            for entry in tensors.values()
        )
        report.update({
            "result": "PASS" if expected_input_channels else "CHECK_REQUIRED",
            "file_size_mb": round(UPSCALE_CHECKPOINT.stat().st_size / (1024 * 1024), 1),
            "tensor_count": len(tensors),
            "parameter_count": total_parameters,
            "dtypes": dtypes,
            "metadata": metadata,
            "config": config,
            "contains_128_channel_dimension": expected_input_channels,
            "tensor_samples": shape_samples,
            "header_only": True,
            "tensor_payload_loaded": False,
            "cuda_allocated": False,
        })
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["total_seconds"] = round(time.perf_counter() - started, 3)
    return jsonify(report)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=True)
