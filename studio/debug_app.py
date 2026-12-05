from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import io
import json
import struct
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file
import torch
from safetensors import safe_open
from torch import nn

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024

VIDEO_VAE_CHECKPOINT = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_video_vae.safetensors"
)
LAST_VIDEO_OUTPUT = None

_VIDEO_PROGRESS_LOCK = threading.Lock()
_VIDEO_PROGRESS = {
    "status": "idle", "percent": 0, "stage": "Ready",
    "detail": "Waiting for a video test.", "elapsed_seconds": 0.0,
    "eta_seconds": None,
}


def _set_video_progress(stage, percent, detail=None, status="running", eta_seconds=None):
    now = time.perf_counter()
    with _VIDEO_PROGRESS_LOCK:
        started = _VIDEO_PROGRESS.get("_started_at", now)
        _VIDEO_PROGRESS.update({
            "status": status,
            "percent": max(0, min(100, round(float(percent), 1))),
            "stage": str(stage),
            "detail": str(detail or stage),
            "elapsed_seconds": round(now - started, 1),
            "eta_seconds": round(float(eta_seconds), 1) if eta_seconds is not None else None,
        })


def _begin_video_progress(test_id):
    with _VIDEO_PROGRESS_LOCK:
        _VIDEO_PROGRESS.clear()
        _VIDEO_PROGRESS.update({
            "_started_at": time.perf_counter(),
            "test_id": test_id,
            "status": "running",
            "percent": 0,
            "stage": "Starting",
            "detail": "Preparing uploaded video…",
            "elapsed_seconds": 0.0,
            "eta_seconds": None,
        })


def _read_video_progress():
    with _VIDEO_PROGRESS_LOCK:
        result = {key: value for key, value in _VIDEO_PROGRESS.items() if not key.startswith("_")}
        started = _VIDEO_PROGRESS.get("_started_at")
    if started is not None and result.get("status") == "running":
        result["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    return result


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
.compare-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.compare-grid video{display:block;width:100%;max-height:420px;background:#080b10;border-radius:8px}
.compare-label{font-weight:700;margin:4px 0 8px}
.progress-track{height:14px;background:#0d1117;border:1px solid #354154;border-radius:99px;overflow:hidden;margin:12px 0 8px}
#video-progress-bar{display:block;width:0;height:100%;background:#69a7f8;transition:width .25s ease}
.progress-meta{display:flex;justify-content:space-between;gap:12px;color:#c9d6e5;font-size:13px;font-variant-numeric:tabular-nums}
.progress-detail{color:#9ba8b8;font-size:12px;margin-top:6px}
@media(max-width:700px){.compare-grid{grid-template-columns:1fr}}
</style>
</head>
<body><main class="wrap">
<h1>LTX-2.3 · Spatial Upscaler Test Bench</h1>
<p class="sub">Isolated testing with pre-generated video. Existing T2V and I2V generation paths remain untouched; Test 4 invokes a separate debug-only refinement pass.</p>
<section class="panel">
<strong>Test 1 · Checkpoint header and architecture inventory</strong>
<p class="note">Reads only the safetensors header. It does not load the 996 MB tensor payload, allocate CUDA memory, encode video, or modify files.</p>
<p class="path">ltx-2.3-spatial-upscaler-x2-1.1.safetensors</p>
<button id="run" type="button" onclick="runInventory()">Inspect checkpoint</button>
<button id="cuda-run" type="button" onclick="runCudaSmoke()">Run CUDA smoke test</button>
</section>
<section class="panel" id="video-preview">
<strong>Test 3 · Pre-generated video 2× preview</strong>
<p class="note">Processes the first up to 25 frames (at least 9), preserves the source dimensions (edge-padding only for VAE alignment, then crops to exact 2× output), runs VAE encode → per-channel un-normalize → 2× latent upscale → normalize → VAE decode. Audio packets are copied without re-encoding when present. All processing stays in memory.</p>
<input id="source-video" type="file" accept="video/*">
<button id="video-run" type="button" onclick="runVideoPreview()">Run 2× video preview (upscale only)</button>
<div style="margin-top:12px">
  <label for="refinement-prompt"><strong>Test 4 · Refinement prompt</strong></label>
  <p class="note">Describe the visible content of the source video. The distilled LTX-2.3 GGUF will run a separate 3-step high-resolution refinement pass after the 2× latent upscaler.</p>
  <label for="source-start-image"><strong>Original I2V start image (optional)</strong></label>
  <p class="note">Upload the exact full-quality still image used for the original I2V generation. Leave empty for T2V-style refinement.</p>
  <input id="source-start-image" type="file" accept="image/*" style="display:block;margin:6px 0 12px">
  <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:8px 0">
    <label>Duration (seconds)<input id="refine-duration" type="number" min="0.1" max="120" step="0.1" value="2" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;background:#0d1117;color:#e8edf5;border:1px solid #303a49;border-radius:7px"></label>
    <label>Frame rate (FPS)<input id="refine-fps" type="number" min="1" max="120" step="0.1" value="24" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;background:#0d1117;color:#e8edf5;border:1px solid #303a49;border-radius:7px"></label>
    <label>Refinement steps<select id="refine-steps" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;background:#0d1117;color:#e8edf5;border:1px solid #303a49;border-radius:7px"><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option></select></label>
  </div>
  <p id="refine-frame-estimate" class="note">Actual duration: 2.00 s · 49 frames (LTX temporal alignment)</p>
  <textarea id="refinement-prompt" rows="3" style="box-sizing:border-box;width:100%;margin:6px 0 10px;padding:10px;border-radius:8px;background:#0d1117;color:#e8edf5;border:1px solid #303a49" placeholder="Describe the people, objects, action and scene in the video"></textarea>
  <button id="refine-run" type="button" onclick="runVideoRefinement()">Run 2× + sampler refinement</button>
</div>
<section class="panel" id="video-progress-panel" hidden aria-live="polite">
<strong id="video-progress-stage">Preparing video</strong>
<div class="progress-track"><span id="video-progress-bar"></span></div>
<div class="progress-meta"><span id="video-progress-percent">0%</span><span id="video-progress-time">0.0s elapsed</span></div>
<div class="progress-detail" id="video-progress-detail">Waiting for progress…</div>
</section>
<button id="video-download" type="button" hidden onclick="downloadVideoPreview()">Download upscaled MP4</button>
</section>
<section class="panel" id="video-comparison" hidden>
<strong>Side-by-side comparison</strong>
<p class="note">The two previews are time-synchronised. The original is muted; the upscaled preview keeps its copied audio.</p>
<div class="compare-grid">
  <div><div class="compare-label">Original</div><video id="original-preview" controls muted playsinline></video></div>
  <div><div class="compare-label">2× upscaled</div><video id="upscaled-preview" controls playsinline></video></div>
</div>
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
let originalPreviewUrl=null,upscaledPreviewUrl=null,comparisonSync=false;

let videoProgressTimer=null;
function renderVideoProgress(data){
  if(!data||!data.status)return;
  const panel=document.getElementById('video-progress-panel');
  panel.hidden=false;
  document.getElementById('video-progress-stage').textContent=data.stage||'Working';
  document.getElementById('video-progress-bar').style.width=(data.percent||0)+'%';
  document.getElementById('video-progress-percent').textContent=(data.percent||0)+'%';
  const elapsed=Number(data.elapsed_seconds||0).toFixed(1);
  const eta=data.eta_seconds==null?'':(' · ~'+Number(data.eta_seconds).toFixed(0)+'s remaining');
  document.getElementById('video-progress-time').textContent=elapsed+'s elapsed'+eta;
  document.getElementById('video-progress-detail').textContent=data.detail||'';
  if(data.status==='complete'||data.status==='failed'){
    document.getElementById('video-progress-bar').style.background=data.status==='complete'?'#55c58a':'#e06b6b';
  }else{
    document.getElementById('video-progress-bar').style.background='#69a7f8';
  }
}
async function pollVideoProgress(){
  try{
    const response=await fetch('/api/test/upscaler-progress',{cache:'no-store'});
    if(response.ok)renderVideoProgress(await response.json());
  }catch(_error){}
}
function startVideoProgressPolling(){
  document.getElementById('video-progress-panel').hidden=false;
  pollVideoProgress();
  if(videoProgressTimer)clearInterval(videoProgressTimer);
  videoProgressTimer=setInterval(pollVideoProgress,500);
}
function stopVideoProgressPolling(){
  if(videoProgressTimer){clearInterval(videoProgressTimer);videoProgressTimer=null;}
  pollVideoProgress();
}
function showVideoComparison(sourceFile,upscaledBlob){
  if(originalPreviewUrl)URL.revokeObjectURL(originalPreviewUrl);
  if(upscaledPreviewUrl)URL.revokeObjectURL(upscaledPreviewUrl);
  originalPreviewUrl=URL.createObjectURL(sourceFile);
  upscaledPreviewUrl=URL.createObjectURL(upscaledBlob);
  const original=document.getElementById('original-preview');
  const upscaled=document.getElementById('upscaled-preview');
  original.src=originalPreviewUrl;upscaled.src=upscaledPreviewUrl;
  document.getElementById('video-comparison').hidden=false;
  for(const [from,to] of [[original,upscaled],[upscaled,original]]){
    from.onplay=()=>{if(!comparisonSync){comparisonSync=true;to.currentTime=from.currentTime;to.play().catch(()=>{});comparisonSync=false;}};
    from.onpause=()=>{if(!comparisonSync){comparisonSync=true;to.pause();comparisonSync=false;}};
    from.onseeking=()=>{if(!comparisonSync){comparisonSync=true;to.currentTime=from.currentTime;comparisonSync=false;}};
  }
}
async function runVideoPreview(){
  const button=document.getElementById('video-run'), report=document.getElementById('report');
  const file=document.getElementById('source-video').files[0];
  const download=document.getElementById('video-download');
  download.hidden=true;document.getElementById('video-comparison').hidden=true;
  if(!file){report.textContent='Select a short source video first.';return;}
  button.disabled=true;report.textContent='Encoding, upscaling and decoding the preview…';
  startVideoProgressPolling();
  try{
    const body=new FormData();body.append('video',file);
    const response=await fetch('/api/test/upscaler-video-preview',{method:'POST',body});
    const data=await response.json();report.textContent=JSON.stringify(data,null,2);
    download.hidden=data.result!=='PASS';
    if(data.result==='PASS'){
      const previewResponse=await fetch('/api/test/upscaler-video-download');
      if(!previewResponse.ok)throw new Error('The upscaled preview could not be loaded for comparison.');
      showVideoComparison(file,await previewResponse.blob());
    }
  }catch(error){
    report.textContent=JSON.stringify({test_id:'LTX23-SPATIAL-UPSCALER-VIDEO-001',result:'ERROR',error:String(error)},null,2);
  }finally{button.disabled=false;stopVideoProgressPolling();}
}
function updateRefinementFrameEstimate(){
  const seconds=Number(document.getElementById('refine-duration').value);
  const fps=Number(document.getElementById('refine-fps').value);
  if(!Number.isFinite(seconds)||seconds<=0||!Number.isFinite(fps)||fps<=0)return;
  const intervals=Math.max(1,Math.floor((seconds*fps/8)+0.5));
  const frames=intervals*8+1;
  document.getElementById('refine-frame-estimate').textContent=
    'Actual duration: '+((frames-1)/fps).toFixed(2)+' s · '+frames+' frames (LTX temporal alignment)';
}
document.getElementById('refine-duration').addEventListener('input',updateRefinementFrameEstimate);
document.getElementById('refine-fps').addEventListener('input',updateRefinementFrameEstimate);
async function runVideoRefinement(){
  const button=document.getElementById('refine-run'), report=document.getElementById('report');
  const file=document.getElementById('source-video').files[0];
  const prompt=document.getElementById('refinement-prompt').value.trim();
  const download=document.getElementById('video-download');
  download.hidden=true;document.getElementById('video-comparison').hidden=true;
  if(!file){report.textContent='Select a source video first.';return;}
  if(!prompt){report.textContent='Enter a prompt describing the source video before refinement.';return;}
  const duration=Number(document.getElementById('refine-duration').value);
  const fps=Number(document.getElementById('refine-fps').value);
  const steps=Number(document.getElementById('refine-steps').value);
  if(!Number.isFinite(duration)||duration<=0||duration>120||!Number.isFinite(fps)||fps<1||fps>120){
    report.textContent='Duration must be 0.1–120 seconds and FPS must be 1–120.';return;
  }
  const startImage=document.getElementById('source-start-image').files[0];
  button.disabled=true;report.textContent='Running VAE encode, 2× latent upscaler and '+steps+'-step LTX-2.3 refinement…';
  startVideoProgressPolling();
  try{
    const body=new FormData();body.append('video',file);if(startImage)body.append('start_image',startImage);
    body.append('prompt',prompt);body.append('duration_seconds',String(duration));body.append('frame_rate',String(fps));body.append('steps',String(steps));
    const response=await fetch('/api/test/upscaler-video-refine',{method:'POST',body});
    const data=await response.json();report.textContent=JSON.stringify(data,null,2);
    download.hidden=data.result!=='PASS';
    if(data.result==='PASS'){
      const previewResponse=await fetch('/api/test/upscaler-video-download');
      if(!previewResponse.ok)throw new Error('The refined preview could not be loaded.');
      showVideoComparison(file,await previewResponse.blob());
    }
  }catch(error){
    report.textContent=JSON.stringify({test_id:'LTX23-SPATIAL-UPSCALER-REFINEMENT-001',result:'ERROR',error:String(error)},null,2);
  }finally{button.disabled=false;stopVideoProgressPolling();}
}
async function downloadVideoPreview(){
  const response=await fetch('/api/test/upscaler-video-download');
  if(!response.ok){document.getElementById('report').textContent='Preview download is no longer available. Run Test 3 again.';return;}
  const blob=await response.blob(),url=URL.createObjectURL(blob),link=document.createElement('a');
  link.href=url;link.download='ltx23-spatial-upscale-2x-preview.mp4';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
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
        _set_video_progress("Loading spatial upscaler", 35, "Loading the 2× latent upscaler weights onto CUDA.")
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
    if report["result"] == "PASS":
        _set_video_progress("Complete", 100, "Preview is ready.", status="complete", eta_seconds=0)
    else:
        _set_video_progress("Failed", _read_video_progress().get("percent", 0), report.get("error", "Test failed."), status="failed")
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


STAGE_2_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)
_REFINEMENT_LOCK = threading.Lock()


def _load_refinement_settings():
    settings = {
        "gguf_path": r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\ltx-2.3-22b-distilled-1.1-Q3_K_S.gguf",
        "gemma_model_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\gemma-3-12b-it-Q3_K_S.gguf",
        "connector_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
        "audio_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_audio_vae.safetensors",
    }
    settings_path = Path(__file__).resolve().parent / "beta_settings.json"
    if settings_path.is_file():
        try:
            saved = json.loads(settings_path.read_text(encoding="utf-8"))
            for key in settings:
                value = saved.get(key) if isinstance(saved, dict) else None
                if value and str(value).strip():
                    settings[key] = str(value).strip()
        except (OSError, json.JSONDecodeError):
            raise RuntimeError("Could not read studio/beta_settings.json for refinement model paths.")
    model_name = Path(settings["gguf_path"]).stem.casefold()
    if "distilled" not in model_name or "dev" in model_name:
        raise ValueError("This isolated refinement test uses the configured LTX-2.3 Distilled GGUF and its distilled stage-2 schedule.")
    for key, value in settings.items():
        if not Path(value).expanduser().is_file():
            raise FileNotFoundError(f"Refinement {key} not found: {value}")
    return settings


def _configure_refinement_imports():
    repo_root = Path(__file__).resolve().parents[1]
    repo_parent = str(repo_root.parent)
    if repo_parent not in sys.path:
        sys.path.insert(0, repo_parent)
    package_name = repo_root.name
    package_module = sys.modules.get(package_name)
    if package_module is None:
        # Treat the repository as a package namespace for its standalone modules.
        # Do not execute the root __init__.py: it imports ComfyUI node registrations
        # and therefore requires folder_paths, which is absent in this standalone app.
        package_spec = importlib.machinery.ModuleSpec(
            package_name, loader=None, is_package=True
        )
        package_spec.submodule_search_locations = [str(repo_root)]
        package_module = importlib.util.module_from_spec(package_spec)
        sys.modules[package_name] = package_module
    return package_name


def _refinement_module(module_path):
    package_name = _configure_refinement_imports()
    return importlib.import_module(f"{package_name}.{module_path}")


def _encode_source_audio_latent(video_bytes, frame_count, frame_rate, audio_present, audio_vae_path):
    import av
    import numpy as np
    import torch
    audio_runtime = _refinement_module("studio.standalone_audio_vae.runtime")
    audio_vae = audio_runtime.StandaloneAudioVAE(audio_vae_path, device="cuda")
    try:
        latent_count = audio_vae.num_of_latents_from_frames(frame_count, float(frame_rate))
        if audio_present:
            pieces = []
            with av.open(io.BytesIO(video_bytes), mode="r") as container:
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=44100)
                for frame in container.decode(stream):
                    converted_frames = resampler.resample(frame) or []
                    for converted in converted_frames:
                        array = converted.to_ndarray()
                        if array.ndim == 1:
                            array = array.reshape(1, -1)
                        pieces.append(array.astype(np.float32, copy=False))
                try:
                    for converted in (resampler.resample(None) or []):
                        array = converted.to_ndarray()
                        if array.ndim == 1:
                            array = array.reshape(1, -1)
                        pieces.append(array.astype(np.float32, copy=False))
                except (TypeError, ValueError):
                    pass
            if not pieces:
                raise RuntimeError("The source audio stream could not be decoded for AV refinement.")
            waveform = np.concatenate(pieces, axis=1)
            target_samples = max(1, int(round(frame_count / float(frame_rate) * 44100)))
            waveform = waveform[:, :target_samples]
            if waveform.shape[1] < target_samples:
                waveform = np.pad(waveform, ((0, 0), (0, target_samples - waveform.shape[1])))
            waveform_tensor = torch.from_numpy(waveform.copy()).unsqueeze(0)
            encoded = audio_vae.encode(waveform_tensor, sample_rate=44100)
            if not isinstance(encoded, torch.Tensor):
                raise RuntimeError("Audio VAE returned an unsupported latent object.")
            audio_latent = encoded.detach()
        else:
            audio_latent = torch.zeros((1, audio_vae.latent_channels, latent_count, audio_vae.latent_frequency_bins), dtype=torch.float32)
        if audio_latent.ndim != 4 or audio_latent.shape[1] != 8 or audio_latent.shape[-1] != 16:
            raise RuntimeError(f"Unexpected source audio latent shape: {tuple(audio_latent.shape)}")
        audio_length_delta = int(latent_count) - int(audio_latent.shape[2])
        if abs(audio_length_delta) > 2:
            raise RuntimeError(
                f"Source audio latent length {audio_latent.shape[2]} is not aligned with video length {latent_count}."
            )
        if audio_length_delta > 0:
            audio_latent = torch.nn.functional.pad(audio_latent, (0, 0, 0, audio_length_delta))
        elif audio_length_delta < 0:
            audio_latent = audio_latent[:, :, :latent_count, :]
        if not bool(torch.isfinite(audio_latent).all().item()):
            raise RuntimeError("Source audio latent contains NaN or Inf.")
        return audio_latent.to(device="cpu", dtype=torch.float32).contiguous()
    finally:
        audio_vae.close()
        del audio_vae
        torch.cuda.empty_cache()


def _stage2_sigma_schedule(steps):
    """Resample the established stage-2 sigma curve to steps + 1 values."""
    steps = int(steps)
    if steps < 2 or steps > 4:
        raise ValueError("Refinement steps must be 2, 3, or 4.")
    base = STAGE_2_SIGMAS
    values = []
    for index in range(steps + 1):
        position = index * (len(base) - 1) / steps
        left = int(position)
        right = min(left + 1, len(base) - 1)
        fraction = position - left
        values.append(float(base[left] * (1.0 - fraction) + base[right] * fraction))
    return tuple(values)


def _prepare_ltx23_conditioning(prompt):
    """Run Gemma and connector conditioning before loading either VAE or sampler."""
    import torch

    settings = _load_refinement_settings()
    _configure_refinement_imports()
    conditioning_module = _refinement_module("studio.beta_runtime.conditioning_v23")
    _set_video_progress("Gemma prompt encoding", 12, "Loading Gemma first and encoding the refinement prompt.")
    # No GGUF handle is opened here. encode_prompt_v23 captures and closes
    # Gemma first, then opens the GGUF reader only for connector conditioning.
    positive = conditioning_module.encode_prompt_v23(
        prompt=prompt,
        gemma_path=settings["gemma_model_path"],
        projection_path=settings["connector_path"],
        gguf_path=settings["gguf_path"],
        gpu_layers=15,
    )
    # Keep the compact AV context in host RAM during VAE work; release its
    # CUDA allocation before the video VAE is loaded.
    positive_cpu = []
    for context, metadata in positive:
        cpu_metadata = {
            key: value.detach().to(device="cpu") if isinstance(value, torch.Tensor) else value
            for key, value in metadata.items()
        }
        positive_cpu.append([context.detach().to(device="cpu"), cpu_metadata])
    del positive
    torch.cuda.empty_cache()
    return settings, positive_cpu


def _run_ltx23_refinement(upscaled_video_latent, start_image_latent, video_bytes, frame_count, frame_rate, audio_present, settings, positive_cpu, steps=3, seed=0):
    import torch

    _configure_refinement_imports()
    _set_video_progress("Encoding source audio", 54, "Creating the audio latent used by AV cross-attention.")
    audio_latent = _encode_source_audio_latent(
        video_bytes, frame_count, frame_rate, audio_present, settings["audio_vae_path"]
    )
    _set_video_progress("Loading sampler", 58, "Loading the 48-block GGUF runtime after Gemma and VAE preparation.")
    package = _refinement_module("studio.beta_runtime.gguf_mmap_v23")
    runtime_module = _refinement_module("studio.standalone_runtime.runtime_model")
    sampler_module = _refinement_module("studio.gemma_cache_sampler_v23")
    gguf_handle = None
    native_runtime = None
    sampled_video = None
    positive = None
    try:
        gguf_handle = package.LTX23GGUFHandle(settings["gguf_path"])
        schema = sampler_module.validate_checkpoint_schema(gguf_handle)
        if schema.get("blocks_ok") != 48:
            raise RuntimeError("The configured GGUF did not pass the 48-block LTX-2.3 schema check.")
        runtime_model = runtime_module.LTX2RuntimeModel(trim_interval_blocks=15)
        native_runtime = runtime_module.LTX2NativeRuntime(
            runtime_model, gguf_handle, "Debug-only LTX-2.3 spatial upscaler stage-2 refinement"
        )
        positive = [
            [
                context.to(device="cuda", non_blocking=False),
                {
                    key: value.to(device="cuda", non_blocking=False) if isinstance(value, torch.Tensor) else value
                    for key, value in metadata.items()
                },
            ]
            for context, metadata in positive_cpu
        ]
        del positive_cpu
        runtime_management = _refinement_module("studio.standalone_runtime.model_management")
        runtime_management.collect_runtime_garbage()

        video_samples = upscaled_video_latent.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
        video_template = {"samples": video_samples, "downscale_ratio_spacial": 32}
        if start_image_latent is not None:
            reference_latent = start_image_latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
            expected_reference_shape = (
                video_samples.shape[0], video_samples.shape[1], 1,
                video_samples.shape[3], video_samples.shape[4],
            )
            if tuple(reference_latent.shape) != expected_reference_shape:
                raise RuntimeError(
                    f"I2V start-image latent shape {tuple(reference_latent.shape)}; "
                    f"expected {expected_reference_shape}."
                )
            if not bool(torch.isfinite(reference_latent).all().item()):
                raise RuntimeError("I2V start-image latent contains NaN or Inf.")
            video_samples[:, :, :1] = reference_latent
            video_noise_mask = torch.ones(
                (video_samples.shape[0], 1, video_samples.shape[2], 1, 1),
                dtype=torch.float32,
            )
            video_noise_mask[:, :, :1] = 0.0
            video_template["noise_mask"] = video_noise_mask
        audio_template = {"samples": audio_latent, "type": "audio"}
        sigma_schedule = _stage2_sigma_schedule(steps)
        original_make_noise = sampler_module._make_noise
        original_sigma_schedule = sampler_module._sigma_schedule

        def stage2_make_noise(video, audio, stage_seed):
            noisy_video, noisy_audio = original_make_noise(video, audio, stage_seed)
            clean_video = video["samples"].to(device="cuda", dtype=noisy_video["samples"].dtype)
            clean_audio = audio["samples"].to(device="cuda", dtype=noisy_audio["samples"].dtype)
            noisy_video["samples"] = torch.lerp(
                clean_video.float(), noisy_video["samples"].float(), float(sigma_schedule[0])
            ).to(dtype=noisy_video["samples"].dtype)
            noisy_audio["samples"] = torch.lerp(
                clean_audio.float(), noisy_audio["samples"].float(), float(sigma_schedule[0])
            ).to(dtype=noisy_audio["samples"].dtype)
            return noisy_video, noisy_audio

        with _REFINEMENT_LOCK:
            sampler_module._make_noise = stage2_make_noise
            sampler_module._sigma_schedule = lambda steps=None: sigma_schedule
            try:
                def sampler_progress(item):
                    sampler_percent = float(item.get("percent", 0.0))
                    _set_video_progress(
                        "Sampler refinement",
                        65.0 + sampler_percent * 0.22,
                        f"Step {item.get('step', '?')} · transformer block {item.get('block', '?')} · {item.get('label', 'Sampling')}",
                        eta_seconds=item.get("eta_seconds"),
                    )

                _set_video_progress("Sampler refinement", 65, f"Starting the {steps}-step high-resolution denoising pass.")
                sampled_video, _ = sampler_module.sample_block_swap(
                    native_model=native_runtime,
                    positive=positive,
                    video_template=video_template,
                    audio_template=audio_template,
                    frame_rate=float(frame_rate),
                    seed=int(seed),
                    causal_temporal_positioning=False,
                    working_set_trim_interval=15,
                    steps=steps,
                    progress_callback=sampler_progress,
                )
            finally:
                sampler_module._make_noise = original_make_noise
                sampler_module._sigma_schedule = original_sigma_schedule

        result = sampled_video["samples"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if tuple(result.shape) != tuple(upscaled_video_latent.shape):
            raise RuntimeError(
                f"Refinement changed latent shape from {tuple(upscaled_video_latent.shape)} to {tuple(result.shape)}."
            )
        if not bool(torch.isfinite(result).all().item()):
            raise RuntimeError("Refinement sampler produced NaN or Inf.")
        return result, {
            "refinement_model": Path(settings["gguf_path"]).name,
            "refinement_mode": "configured distilled GGUF used directly for the isolated second pass",
            "refinement_steps": int(steps),
            "refinement_sigma_schedule": list(sigma_schedule),
            "refinement_initialization": f"torch.lerp(clean_latent, gaussian_noise, {sigma_schedule[0]:.6f})",
            "refinement_reference_conditioning": "original I2V start image inserted at latent frame 0 and preserved with noise_mask=0" if start_image_latent is not None else "none; T2V-style refinement without a reference image",
            "refinement_audio_input": "source audio VAE latent for AV cross-attention; original audio packets are preserved" if audio_present else "zero audio latent for AV cross-attention; source has no audio",
            "refinement_transformer_blocks": 48,
        }
    finally:
        if native_runtime is not None:
            del native_runtime
        if gguf_handle is not None:
            close = getattr(gguf_handle, "close", None)
            if callable(close):
                close()
        del sampled_video
        try:
            runtime_management = _refinement_module("studio.standalone_runtime.model_management")
            runtime_management.collect_runtime_garbage()
        except Exception:
            pass
        torch.cuda.empty_cache()


def _latent_numeric_summary(tensor):
    import torch
    values = tensor.detach().float()
    finite = torch.isfinite(values)
    finite_count = int(finite.sum().item())
    total_count = int(values.numel())
    if finite_count:
        safe = values[finite]
        return {
            "finite": finite_count == total_count,
            "finite_values": finite_count,
            "total_values": total_count,
            "min": round(float(safe.min().item()), 6),
            "max": round(float(safe.max().item()), 6),
            "mean_abs": round(float(safe.abs().mean().item()), 6),
        }
    return {
        "finite": False,
        "finite_values": 0,
        "total_values": total_count,
        "min": None,
        "max": None,
        "mean_abs": None,
    }


def _run_spatial_video_preview(video_bytes: bytes, refinement_prompt: str | None = None, start_image_bytes: bytes | None = None, requested_frames: int | None = None, requested_fps: float | None = None, refinement_steps: int = 3):
    """In-memory LTX VAE/upscaler preview, optionally followed by isolated sampler refinement."""
    global LAST_VIDEO_OUTPUT
    started = time.perf_counter()
    _set_video_progress("Reading source video", 3, "Inspecting video stream and decoding the first frames.")
    report = {
        "test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001" if refinement_prompt else "LTX23-SPATIAL-UPSCALER-VIDEO-001",
        "result": "FAIL",
        "checkpoint": UPSCALE_CHECKPOINT.name,
        "video_vae": VIDEO_VAE_CHECKPOINT.name,
        "max_source_frames": None if refinement_prompt else 25,
        "requested_frames": int(requested_frames) if refinement_prompt and requested_frames is not None else None,
        "refinement_steps_requested": int(refinement_steps) if refinement_prompt else None,
        "input_resize": "none; edge-pad to VAE alignment, then crop decoded output to exactly 2x source dimensions",
        "normalization": "VAE un_normalize -> upscaler -> VAE normalize",
        "audio_mode": "packet copy; no audio re-encoding",
        "disk_writes": 0,
        "production_files_modified": False,
    }
    vae = None
    upscaler = None
    refinement_settings = None
    refinement_positive = None
    try:
        import av
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        from standalone_video_vae.runtime import StandaloneVideoVAE

        if not UPSCALE_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Spatial upscaler checkpoint not found: {UPSCALE_CHECKPOINT}")
        if not VIDEO_VAE_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {VIDEO_VAE_CHECKPOINT}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is disabled.")
        device = torch.device("cuda:0")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        report["gpu_name"] = torch.cuda.get_device_name(device)
        report["vram_free_before_mb"] = round(free_before / 1024**2, 1)
        report["vram_total_mb"] = round(total_vram / 1024**2, 1)
        if free_before < 1500 * 1024**2:
            raise RuntimeError("At least 1500 MB free VRAM is required before starting Test 3.")
        torch.cuda.reset_peak_memory_stats(device)

        source_io = io.BytesIO(video_bytes)
        with av.open(source_io, mode="r") as input_container:
            if not input_container.streams.video:
                raise ValueError("The uploaded file contains no video stream.")
            video_stream = input_container.streams.video[0]
            source_width = int(video_stream.codec_context.width)
            source_height = int(video_stream.codec_context.height)
            frame_rate = Fraction(video_stream.average_rate or Fraction(24, 1))
            if refinement_prompt and requested_fps is not None and abs(float(frame_rate) - float(requested_fps)) > 0.05:
                raise ValueError(
                    f"Selected FPS ({requested_fps:g}) does not match the source video FPS ({float(frame_rate):g}). "
                    "Set the FPS field to the source video's frame rate."
                )
            decoded_frames = []
            requested_frames = int(requested_frames) if refinement_prompt and requested_frames is not None else 25
            for frame in input_container.decode(video_stream):
                decoded_frames.append(frame.to_ndarray(format="rgb24"))
                if len(decoded_frames) >= requested_frames:
                    break
            audio_present = bool(input_container.streams.audio)
        if refinement_prompt and requested_frames is not None and len(decoded_frames) < requested_frames:
            raise ValueError(
                f"The source video contains only {len(decoded_frames)} decodable frames; "
                f"{requested_frames} are required for the selected duration."
            )
        valid_count = 1 + ((len(decoded_frames) - 1) // 8) * 8 if decoded_frames else 0
        if valid_count < 9:
            raise ValueError("The source video must contain at least 9 decodable frames.")
        decoded_frames = decoded_frames[:valid_count]
        _set_video_progress("Preparing frames", 8, f"Prepared {valid_count} frames at {source_width}×{source_height} source resolution.")

        # LTX VAE requires spatial dimensions aligned to 32 pixels. Preserve
        # every source pixel: edge-pad only the right/bottom, then crop the
        # decoded 2x result back to exactly twice the original dimensions.
        target_width = max(64, ((source_width + 31) // 32) * 32)
        target_height = max(64, ((source_height + 31) // 32) * 32)
        pad_right = target_width - source_width
        pad_bottom = target_height - source_height
        prepared = []
        for frame in decoded_frames:
            if frame.shape[1] != source_width or frame.shape[0] != source_height:
                raise RuntimeError("Decoded frame dimensions changed within the source video.")
            if pad_right or pad_bottom:
                frame = np.pad(
                    frame,
                    ((0, pad_bottom), (0, pad_right), (0, 0)),
                    mode="edge",
                )
            prepared.append(frame)
        pixels = torch.from_numpy(np.stack(prepared)).to(dtype=torch.float32)
        pixels = pixels.permute(3, 0, 1, 2).unsqueeze(0).div_(255.0)
        pixels = pixels.mul_(2.0).sub_(1.0)
        del prepared, decoded_frames

        report.update({
            "audio_present": audio_present,
            "source_resolution": [source_width, source_height],
            "vae_input_resolution": [target_width, target_height],
            "vae_alignment_padding": {"right": pad_right, "bottom": pad_bottom},
            "expected_output_resolution": [source_width * 2, source_height * 2],
            "frames_processed": valid_count,
            "frame_rate": f"{frame_rate.numerator}/{frame_rate.denominator}",
        })

        if refinement_prompt:
            refinement_settings, refinement_positive = _prepare_ltx23_conditioning(
                str(refinement_prompt).strip()
            )
        _set_video_progress("Loading video VAE", 18 if refinement_prompt else 12, "Loading the video encoder and decoder after Gemma conditioning.")
        vae = StandaloneVideoVAE(
            str(VIDEO_VAE_CHECKPOINT),
            allow_tiled_fallback=False,
            cpu_storage_dtype=torch.bfloat16,
        )
        encoder = vae.model.encoder
        _set_video_progress("VAE encoding", 20, f"Encoding {valid_count} frames into LTX video latents.")
        try:
            encoder.to(device=device, dtype=vae.dtype)
            with torch.inference_mode():
                encoded = vae.model.encode(pixels.to(dtype=vae.dtype), device=device)
            latent_normalized = encoded.to(device="cpu", dtype=torch.float32)
        finally:
            encoder.to(device="cpu", dtype=vae.cpu_storage_dtype)
            torch.cuda.empty_cache()
        del pixels, encoded
        _set_video_progress("VAE encode complete", 32, "Video latent created; checking normalization and finite values.")

        if latent_normalized.ndim != 5 or latent_normalized.shape[1] != 128:
            raise RuntimeError(f"Unexpected VAE latent shape: {tuple(latent_normalized.shape)}")
        if not bool(torch.isfinite(latent_normalized).all().item()):
            raise RuntimeError("VAE encoder produced NaN or Inf.")
        report["latent_input_shape"] = list(latent_normalized.shape)

        latent_raw = vae.model.per_channel_statistics.un_normalize(latent_normalized)
        report["latent_normalized_stats"] = _latent_numeric_summary(latent_normalized)
        report["latent_unnormalized_stats"] = _latent_numeric_summary(latent_raw)
        if not report["latent_unnormalized_stats"]["finite"]:
            raise ValueError("VAE un_normalize produced NaN/Inf before the spatial upscaler.")
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            with torch.device("meta"):
                upscaler = _LTXSpatialUpscaler()
        finally:
            torch.set_default_dtype(previous_dtype)
        upscaler = upscaler.to_empty(device=device).eval()
        model_state = upscaler.state_dict()
        loaded = 0
        with safe_open(str(UPSCALE_CHECKPOINT), framework="pt", device="cpu") as checkpoint:
            checkpoint_keys = set(checkpoint.keys())
            model_keys = set(model_state.keys())
            if checkpoint_keys != model_keys:
                raise RuntimeError("Upscaler checkpoint tensor names do not match the verified model architecture.")
            with torch.no_grad():
                for name, target in model_state.items():
                    source = checkpoint.get_tensor(name)
                    if tuple(source.shape) != tuple(target.shape):
                        raise RuntimeError(f"Upscaler tensor shape mismatch: {name}")
                    target.copy_(source.to(device=device, dtype=torch.float16))
                    loaded += 1
                    del source
        del model_state
        if loaded != 72:
            raise RuntimeError(f"Expected 72 upscaler tensors, loaded {loaded}.")
        _set_video_progress("Running 2× latent upscaler", 44, "Applying the spatial upscaler to the VAE latent.")
        upscaler_input = latent_raw.to(device=device, dtype=torch.float16)
        report["upscaler_input_stats"] = _latent_numeric_summary(upscaler_input)
        if not report["upscaler_input_stats"]["finite"]:
            raise ValueError("FP16 conversion produced NaN/Inf in the spatial upscaler input.")
        with torch.inference_mode():
            upscaled_raw = upscaler(upscaler_input)
        torch.cuda.synchronize(device)
        report["upscaler_raw_stats"] = _latent_numeric_summary(upscaled_raw)
        if not report["upscaler_raw_stats"]["finite"]:
            raise ValueError("FP16 spatial upscaler produced NaN/Inf at 2x latent resolution.")
        upscaled_raw = upscaled_raw.to(device="cpu", dtype=torch.float32)
        del upscaler, latent_raw
        upscaler = None
        torch.cuda.empty_cache()

        latent_upscaled = vae.model.per_channel_statistics.normalize(upscaled_raw)
        report["latent_renormalized_stats"] = _latent_numeric_summary(latent_upscaled)
        del upscaled_raw, latent_normalized
        if not report["latent_renormalized_stats"]["finite"]:
            raise ValueError("VAE normalize produced NaN/Inf after the spatial upscaler.")
        _set_video_progress("Checking upscaled latent", 51, "Validating 2× latent dimensions and numerical range.")
        expected_spatial = [target_height // 16, target_width // 16]
        if list(latent_upscaled.shape[-2:]) != expected_spatial:
            raise RuntimeError(
                f"Unexpected 2x latent size {list(latent_upscaled.shape[-2:])}; expected {expected_spatial}."
            )
        report["latent_output_shape"] = list(latent_upscaled.shape)
        if refinement_prompt:
            if not str(refinement_prompt).strip():
                raise ValueError("Enter a prompt describing the source video for refinement.")
            start_image_latent = None
            if start_image_bytes:
                _set_video_progress("Encoding original I2V image", 52, "Encoding the separately uploaded original I2V still at the 2x output resolution.")
                with Image.open(io.BytesIO(start_image_bytes)) as source_image:
                    source_image = ImageOps.exif_transpose(source_image).convert("RGB")
                    source_image = ImageOps.fit(
                        source_image, (source_width * 2, source_height * 2),
                        method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)
                    )
                    start_array = np.asarray(source_image, dtype=np.uint8)
                    if pad_right or pad_bottom:
                        start_array = np.pad(
                            start_array,
                            ((0, pad_bottom * 2), (0, pad_right * 2), (0, 0)),
                            mode="edge",
                        )
                    start_pixels = torch.from_numpy(start_array.copy())
                start_pixels = start_pixels.to(dtype=torch.float32).unsqueeze(0).div_(255.0)
                start_image_latent = vae.encode(start_pixels).contiguous()
                expected_start_shape = (1, 128, 1, target_height // 16, target_width // 16)
                if tuple(start_image_latent.shape) != expected_start_shape:
                    raise RuntimeError(
                        f"I2V start-image latent shape {tuple(start_image_latent.shape)}; "
                        f"expected {expected_start_shape}."
                    )
                if not bool(torch.isfinite(start_image_latent).all().item()):
                    raise RuntimeError("I2V start-image VAE encoding contains NaN or Inf.")
                report["i2v_start_image"] = {
                    "source": "separately uploaded original full-quality I2V start image",
                    "encoded_resolution": [target_width * 2, target_height * 2],
                    "latent_shape": list(start_image_latent.shape),
                    "preserved_temporal_latent_frames": 1,
                }
                del start_pixels
            else:
                report["i2v_start_image"] = None
                report["refinement_mode"] = "T2V-style; no reference image supplied"
            _set_video_progress("Preparing refinement", 53, "Freeing video VAE memory before the transformer pass.")
            vae.close()
            vae = None
            torch.cuda.empty_cache()
            latent_upscaled, refinement_report = _run_ltx23_refinement(
                latent_upscaled,
                start_image_latent,
                video_bytes,
                valid_count,
                frame_rate,
                audio_present,
                refinement_settings,
                refinement_positive,
                steps=refinement_steps,
                seed=0,
            )
            refinement_positive = None
            report.update(refinement_report)
            report["refinement_prompt"] = str(refinement_prompt).strip()
            vae = StandaloneVideoVAE(
                str(VIDEO_VAE_CHECKPOINT),
                allow_tiled_fallback=False,
                cpu_storage_dtype=torch.bfloat16,
            )
            torch.cuda.empty_cache()
        _set_video_progress("VAE decoding", 88 if refinement_prompt else 60, "Decoding the final upscaled latent into RGB frames.")
        with torch.inference_mode():
            decoded = vae.decode(latent_upscaled)
        if decoded.ndim != 5 or decoded.shape[0] != 1 or decoded.shape[-1] != 3:
            raise RuntimeError(f"Unexpected decoded video shape: {tuple(decoded.shape)}")
        if not bool(torch.isfinite(decoded).all().item()):
            raise RuntimeError("VAE decoder produced NaN or Inf.")
        decoded_padded_shape = list(decoded.shape)
        decoded = decoded[:, :, :source_height * 2, :source_width * 2, :]
        output_frames = decoded[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
        output_height, output_width = output_frames.shape[1:3]
        report["decoded_video_padded_shape"] = decoded_padded_shape
        report["output_resolution"] = [output_width, output_height]
        if [output_width, output_height] != [source_width * 2, source_height * 2]:
            raise RuntimeError(
                f"2x output resolution mismatch: got {output_width}x{output_height}; "
                f"expected {source_width * 2}x{source_height * 2}."
            )
        del decoded, latent_upscaled
        vae.close()
        vae = None
        torch.cuda.empty_cache()

        _set_video_progress("Encoding MP4 and copying audio", 94 if refinement_prompt else 78, "Encoding preview frames and copying original audio packets.")
        output_buffer = io.BytesIO()
        output_container = av.open(output_buffer, mode="w", format="mp4")
        video_out = output_container.add_stream("libx264", rate=frame_rate)
        video_out.width = output_width
        video_out.height = output_height
        video_out.pix_fmt = "yuv420p"
        video_out.options = {"crf": "18", "preset": "ultrafast"}
        video_time_base = Fraction(frame_rate.denominator, frame_rate.numerator)
        video_out.time_base = video_time_base
        packet_items = []
        for index, array in enumerate(output_frames):
            video_frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            video_frame.pts = index
            video_frame.time_base = video_time_base
            for packet in video_out.encode(video_frame):
                stamp = packet.dts if packet.dts is not None else packet.pts
                packet_tb = packet.time_base or video_out.time_base
                packet_items.append((float(stamp * packet_tb), packet))
        for packet in video_out.encode(None):
            stamp = packet.dts if packet.dts is not None else packet.pts
            packet_tb = packet.time_base or video_out.time_base
            packet_items.append((float(stamp * packet_tb), packet))
        del output_frames

        audio_codec = None
        audio_copy_count = 0
        if audio_present:
            with av.open(io.BytesIO(video_bytes), mode="r") as audio_container:
                audio_in = audio_container.streams.audio[0]
                audio_codec = audio_in.codec_context.name
                audio_out = output_container.add_stream_from_template(audio_in)
                audio_start = audio_in.start_time or 0
                clip_duration = Fraction(valid_count, 1) / frame_rate
                for packet in audio_container.demux(audio_in):
                    if packet.size <= 0:
                        continue
                    packet_tb = packet.time_base or audio_in.time_base
                    stamp_pts = packet.pts
                    stamp_dts = packet.dts
                    if stamp_pts is not None and (stamp_pts - audio_start) * packet_tb >= clip_duration:
                        continue
                    if stamp_pts is not None:
                        packet.pts = stamp_pts - audio_start
                    if stamp_dts is not None:
                        packet.dts = stamp_dts - audio_start
                    packet.stream = audio_out
                    stamp = packet.dts if packet.dts is not None else packet.pts
                    packet_items.append((float(stamp * packet_tb) if stamp is not None else 0.0, packet))
                    audio_copy_count += 1
            if audio_present and audio_copy_count == 0:
                raise RuntimeError("The source has an audio stream, but no audio packets could be copied into the preview.")

        for _, packet in sorted(packet_items, key=lambda item: item[0]):
            output_container.mux(packet)
        output_container.close()
        LAST_VIDEO_OUTPUT = output_buffer.getvalue()
        if not LAST_VIDEO_OUTPUT:
            raise RuntimeError("MP4 encoder returned an empty output.")
        report.update({
            "result": "PASS",
            "upscaler_tensors_loaded": loaded,
            "audio_preserved": bool(audio_present and audio_copy_count > 0),
            "audio_codec": audio_codec,
            "audio_packets_copied": audio_copy_count,
            "output_size_mb": round(len(LAST_VIDEO_OUTPUT) / 1024**2, 2),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1),
        })
    except Exception as exc:
        LAST_VIDEO_OUTPUT = None
        report["error"] = f"{type(exc).__name__}: {exc}"
        try:
            import torch
            if torch.cuda.is_available():
                report["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        except Exception:
            pass
    finally:
        if upscaler is not None:
            del upscaler
        if vae is not None:
            vae.close()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    report["total_seconds"] = round(time.perf_counter() - started, 3)
    if report["result"] == "PASS":
        _set_video_progress("Complete", 100, "Preview is ready.", status="complete", eta_seconds=0)
    else:
        _set_video_progress(
            "Failed",
            _read_video_progress().get("percent", 0),
            report.get("error", "The video test failed."),
            status="failed",
        )
    return report


@app.post("/api/test/upscaler-video-preview")
def test_upscaler_video_preview():
    upload = request.files.get("video")
    if upload is None or not upload.filename:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-VIDEO-001", "result": "FAIL", "error": "Select a source video."}), 400
    payload = upload.read()
    if not payload:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-VIDEO-001", "result": "FAIL", "error": "Uploaded video is empty."}), 400
    _begin_video_progress("LTX23-SPATIAL-UPSCALER-VIDEO-001")
    return jsonify(_run_spatial_video_preview(payload))


@app.post("/api/test/upscaler-video-refine")
def test_upscaler_video_refine():
    upload = request.files.get("video")
    start_image_upload = request.files.get("start_image")
    prompt = str(request.form.get("prompt", "")).strip()
    try:
        duration_seconds = float(request.form.get("duration_seconds", "2"))
        requested_fps = float(request.form.get("frame_rate", "24"))
        refinement_steps = int(request.form.get("steps", "3"))
    except (TypeError, ValueError):
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Duration, FPS and steps must be numeric."}), 400
    if not 0.1 <= duration_seconds <= 120 or not 1 <= requested_fps <= 120:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Duration must be 0.1–120 seconds and FPS 1–120."}), 400
    if refinement_steps not in {2, 3, 4}:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Refinement steps must be 2, 3, or 4."}), 400
    intervals = max(1, int((duration_seconds * requested_fps / 8) + 0.5))
    requested_frames = intervals * 8 + 1
    if upload is None or not upload.filename:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Select a source video."}), 400
    if not prompt:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Enter a prompt describing the source video."}), 400
    start_image_payload = start_image_upload.read() if start_image_upload and start_image_upload.filename else None
    if start_image_upload and start_image_upload.filename and not start_image_payload:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Uploaded original I2V start image is empty."}), 400
    payload = upload.read()
    if not payload:
        return jsonify({"test_id": "LTX23-SPATIAL-UPSCALER-REFINEMENT-001", "result": "FAIL", "error": "Uploaded video is empty."}), 400
    _begin_video_progress("LTX23-SPATIAL-UPSCALER-REFINEMENT-001")
    return jsonify(_run_spatial_video_preview(
        payload,
        refinement_prompt=prompt,
        start_image_bytes=start_image_payload,
        requested_frames=requested_frames,
        requested_fps=requested_fps,
        refinement_steps=refinement_steps,
    ))


@app.get("/api/test/upscaler-progress")
def get_upscaler_video_progress():
    return jsonify(_read_video_progress())


@app.get("/api/test/upscaler-video-download")
def download_upscaled_video_preview():
    if not LAST_VIDEO_OUTPUT:
        return jsonify({"error": "No completed preview is available."}), 404
    return send_file(
        io.BytesIO(LAST_VIDEO_OUTPUT),
        mimetype="video/mp4",
        as_attachment=True,
        download_name="ltx23-spatial-upscale-2x-preview.mp4",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=True)
