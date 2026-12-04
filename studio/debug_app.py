from __future__ import annotations

import json
import struct
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string
import torch
from safetensors import safe_open
from torch import nn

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
<button id="cuda-run" type="button" onclick="runCudaSmoke()">Run CUDA smoke test</button>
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
async function runCudaSmoke(){
  const button=document.getElementById('cuda-run'), report=document.getElementById('report');
  button.disabled=true; report.textContent='Loading the 2× upscaler and running a tiny CUDA latent…';
  try{
    const response=await fetch('/api/test/upscaler-cuda-smoke',{method:'POST'});
    const data=await response.json();
    report.textContent=JSON.stringify(data,null,2);
  }catch(error){
    report.textContent=JSON.stringify({test_id:'LTX23-SPATIAL-UPSCALER-CUDA-SMOKE-001',result:'ERROR',error:String(error)},null,2);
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



class _UpscalerResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        self.activation = nn.SiLU()

    def forward(self, x):
        residual = x
        x = self.activation(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.activation(x + residual)


class _LTXSpatialUpscaler(nn.Module):
    def __init__(self):
        super().__init__()
        channels = 1024
        self.initial_conv = nn.Conv3d(128, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.initial_activation = nn.SiLU()
        self.res_blocks = nn.ModuleList([_UpscalerResidualBlock(channels) for _ in range(4)])
        self.upsampler = nn.Sequential(nn.Conv2d(channels, 4 * channels, 3, padding=1), nn.PixelShuffle(2))
        self.post_upsample_res_blocks = nn.ModuleList([_UpscalerResidualBlock(channels) for _ in range(4)])
        self.final_conv = nn.Conv3d(channels, 128, 3, padding=1)

    def forward(self, latent):
        batch, _, frames, _, _ = latent.shape
        x = self.initial_activation(self.initial_norm(self.initial_conv(latent)))
        for block in self.res_blocks:
            x = block(x)
        _, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        x = self.upsampler(x)
        out_h, out_w = x.shape[-2:]
        x = x.reshape(batch, frames, channels, out_h, out_w).permute(0, 2, 1, 3, 4)
        for block in self.post_upsample_res_blocks:
            x = block(x)
        return self.final_conv(x)


def _load_and_test_spatial_upscaler():
    started = time.perf_counter()
    report = {
        "test_id": "LTX23-SPATIAL-UPSCALER-CUDA-SMOKE-001",
        "result": "FAIL",
        "checkpoint": UPSCALE_CHECKPOINT.name,
        "device": "cuda:0",
        "compute_dtype": "float16",
        "input_shape": [1, 128, 1, 2, 2],
        "expected_output_shape": [1, 128, 1, 4, 4],
        "disk_writes": 0,
        "production_files_modified": False,
    }
    model = None
    try:
        if not UPSCALE_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {UPSCALE_CHECKPOINT}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is disabled.")
        device = torch.device("cuda:0")
        free_before, total_memory = torch.cuda.mem_get_info(device)
        report["gpu_name"] = torch.cuda.get_device_name(device)
        report["vram_total_mb"] = round(total_memory / 1024**2, 1)
        report["vram_free_before_mb"] = round(free_before / 1024**2, 1)
        if free_before < 1250 * 1024**2:
            raise RuntimeError(f"Insufficient free VRAM: {free_before / 1024**2:.0f} MB; 1250 MB required.")
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            with torch.device("meta"):
                model = _LTXSpatialUpscaler()
        finally:
            torch.set_default_dtype(previous_dtype)
        model = model.to_empty(device=device).eval()
        model_keys = set(model.state_dict().keys())
        loaded = set()
        with safe_open(str(UPSCALE_CHECKPOINT), framework="pt", device="cpu") as checkpoint:
            checkpoint_keys = set(checkpoint.keys())
            missing = sorted(model_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - model_keys)
            if missing or unexpected:
                raise RuntimeError(f"Checkpoint/model key mismatch: missing={missing[:4]}, unexpected={unexpected[:4]}")
            with torch.no_grad():
                state = model.state_dict()
                for name, target in state.items():
                    source = checkpoint.get_tensor(name)
                    if tuple(source.shape) != tuple(target.shape):
                        raise RuntimeError(f"Shape mismatch for {name}: {tuple(source.shape)} vs {tuple(target.shape)}")
                    target.copy_(source.to(device=device, dtype=torch.float16))
                    loaded.add(name)
                    del source
        del state
        torch.cuda.synchronize(device)
        report["loaded_tensor_count"] = len(loaded)
        report["checkpoint_tensor_count"] = len(model_keys)
        report["weight_conversion"] = "BF16 checkpoint to FP16 CUDA"
        report["vram_after_load_mb"] = round((total_memory - torch.cuda.mem_get_info(device)[0]) / 1024**2, 1)
        sample = torch.randn((1, 128, 1, 2, 2), device=device, dtype=torch.float16)
        with torch.inference_mode():
            output = model(sample)
        torch.cuda.synchronize(device)
        actual_shape = list(output.shape)
        report["actual_output_shape"] = actual_shape
        report["output_finite"] = bool(torch.isfinite(output).all().item())
        report["vram_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
        if actual_shape != [1, 128, 1, 4, 4]:
            raise RuntimeError(f"Unexpected output shape: {actual_shape}")
        if not report["output_finite"]:
            raise RuntimeError("Output contains NaN or Inf.")
        report["result"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        if torch.cuda.is_available():
            try:
                report["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            except Exception:
                pass
    finally:
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report["total_seconds"] = round(time.perf_counter() - started, 3)
    return report


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/test/upscaler-cuda-smoke")
def test_upscaler_cuda_smoke():
    return jsonify(_load_and_test_spatial_upscaler())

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
