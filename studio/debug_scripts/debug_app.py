from __future__ import annotations

import gc
import hashlib
import io
import json
import logging
import sys
import uuid
import wave
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "settings.json"
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_AUDIO_SECONDS = 30.0

DEFAULT_SETTINGS = {
    "comfyui_root": r"C:\Users\User\PycharmProjects\pythonProject",
    "audio_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_audio_vae_bf16.safetensors",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
logging.basicConfig(level=logging.INFO, format="[LTX2-AUDIO-VAE-DEBUG] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2AudioVaeDebug")

_AUDIO_PREVIEWS: dict[str, bytes] = {}
_BASELINE: dict[str, dict] = {}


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
<title>LTX-2 Audio VAE Tests</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:32px 18px}.wrap{max-width:760px;margin:auto}h1{font-size:25px;margin:0 0 8px}
.sub,.note{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:22px;margin:16px 0}
label{display:block;color:#bdc8d7;font-size:13px;margin:0 0 8px}input{width:100%;box-sizing:border-box;background:#10151d;color:#e8edf5;border:1px solid #394657;border-radius:8px;padding:11px;margin-bottom:15px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}.head{display:flex;justify-content:space-between;align-items:center;gap:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:70px;color:#cbd8e8}
audio{width:100%;margin-top:14px}.note{font-size:12px}
</style></head><body><main class="wrap">
<h1>LTX-2 Audio VAE · Encode / Decode</h1>
<p class="sub">Audio VAE test bench on port 5555. First establish the exact ComfyUI native baseline; then compare the standalone encoder and decoder against the same uploaded audio. No audio or latent files are written to disk.</p>
<section class="panel">
<label for="audio">Source audio (WAV, MP3, FLAC, M4A, OGG)</label><input id="audio" type="file" accept="audio/*">
<div style="display:flex;gap:10px;flex-wrap:wrap"><button id="baseline" onclick="runBaseline()">Test 001 · ComfyUI native Audio VAE</button><button id="standalone" onclick="runStandalone()">Test 002 · Standalone Audio VAE</button><button id="lifecycle" onclick="runLifecycle()">Test 003 · Load / Inference / Cleanup</button></div>
<p class="note">Use a short audio sample (up to 30 seconds). Keep the same source file for the standalone comparison. The baseline latent and decoded waveform are held in RAM only.</p>
</section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div>
<pre id="report">Choose an audio file to begin.</pre><audio id="preview" controls style="display:none"></audio><p class="note" id="status"></p></section>
</main><script>
let fullReport="";
async function runBaseline(){
 const file=document.getElementById("audio").files[0],button=document.getElementById("baseline"),report=document.getElementById("report");
 if(!file){report.textContent="Choose an audio file first.";return;}
 button.disabled=true;button.textContent="Running native Audio VAE…";report.textContent="Loading ComfyUI Audio VAE, encoding waveform and decoding latent…";
 const data=new FormData();data.append("audio",file);
 try{
  const response=await fetch("/api/audio-comfy-roundtrip",{method:"POST",body:data}),payload=await response.json();
  fullReport=JSON.stringify(payload,null,2);report.textContent=fullReport;
  const preview=document.getElementById("preview");
  if(payload.audio_url){preview.src=payload.audio_url+"?v="+Date.now();preview.style.display="block";}else{preview.removeAttribute("src");preview.style.display="none";}
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test 001 · ComfyUI native Audio VAE";}
}
async function runStandalone(){
 const file=document.getElementById("audio").files[0],button=document.getElementById("standalone"),report=document.getElementById("report");
 if(!file){report.textContent="Select the exact same source file used for Test 001.";return;}
 button.disabled=true;button.textContent="Running standalone Audio VAE…";report.textContent="Loading standalone Audio VAE and comparing tensors against Test 001…";
 const data=new FormData();data.append("audio",file);
 try{const response=await fetch("/api/audio-standalone-roundtrip",{method:"POST",body:data}),payload=await response.json();fullReport=JSON.stringify(payload,null,2);report.textContent=fullReport;const preview=document.getElementById("preview");if(payload.audio_url){preview.src=payload.audio_url+"?v="+Date.now();preview.style.display="block";}}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test 002 · Standalone Audio VAE";}
}
async function runLifecycle(){
 const file=document.getElementById("audio").files[0],button=document.getElementById("lifecycle"),report=document.getElementById("report");
 if(!file){report.textContent="Select the exact same source file used for Test 001.";return;}
 button.disabled=true;button.textContent="Running lifecycle test…";report.textContent="Running two standalone load / encode / decode / cleanup cycles…";
 const data=new FormData();data.append("audio",file);
 try{const response=await fetch("/api/audio-standalone-lifecycle",{method:"POST",body:data}),payload=await response.json();fullReport=JSON.stringify(payload,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test 003 · Load / Inference / Cleanup";}
}
async function copyAll(){
 const value=fullReport||document.getElementById("report").textContent;
 try{await navigator.clipboard.writeText(value);document.getElementById("status").textContent="Copied.";}
 catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}
}
</script></body></html>"""


def _decode_uploaded_audio(audio_bytes: bytes):
    import av
    import numpy as np
    import torch

    container = av.open(io.BytesIO(audio_bytes))
    if not container.streams.audio:
        raise ValueError("The uploaded file contains no audio stream.")
    stream = container.streams.audio[0]
    source_rate = int(stream.codec_context.sample_rate or stream.rate or 0)
    if source_rate <= 0:
        raise ValueError("Could not determine the source audio sample rate.")
    layout = stream.layout.name if stream.layout is not None else ("mono" if stream.codec_context.channels == 1 else "stereo")
    resampler = av.AudioResampler(format="fltp", layout=layout, rate=source_rate)
    chunks = []
    for frame in container.decode(stream):
        converted = resampler.resample(frame)
        if converted:
            for item in converted:
                chunks.append(item.to_ndarray())
    flushed = resampler.resample(None)
    if flushed:
        for item in flushed:
            chunks.append(item.to_ndarray())
    container.close()
    if not chunks:
        raise ValueError("No decodable audio samples were found.")
    waveform_np = np.concatenate(chunks, axis=-1).astype(np.float32, copy=False)
    if waveform_np.ndim != 2:
        raise ValueError(f"Unsupported decoded audio array shape: {waveform_np.shape}")
    duration = waveform_np.shape[-1] / source_rate
    if duration <= 0 or duration > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio duration must be between 0 and {MAX_AUDIO_SECONDS:g} seconds.")
    waveform = torch.from_numpy(np.ascontiguousarray(waveform_np)).unsqueeze(0)
    return waveform, source_rate, duration


def _wav_bytes(waveform, sample_rate: int) -> bytes:
    import numpy as np
    import torch

    audio = waveform.detach().to(device="cpu", dtype=torch.float32)
    if audio.ndim != 3 or audio.shape[0] != 1:
        raise RuntimeError(f"Expected decoded waveform [1,C,L], got {tuple(audio.shape)}")
    pcm = (np.clip(audio[0].numpy().T, -1.0, 1.0) * 32767.0).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())
    return output.getvalue()


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    settings = load_settings()
    path = Path(settings["audio_vae_path"]).expanduser()
    comfy_root = Path(settings["comfyui_root"]).expanduser()
    return jsonify({
        "app": "LTX-2 Audio VAE Debug",
        "port": 5555,
        "audio_vae_checkpoint_exists": path.is_file(),
        "comfyui_root_exists": comfy_root.is_dir(),
        "baseline_cache_entries": len(_BASELINE),
        "disk_writes": False,
    })


@app.post("/api/audio-comfy-roundtrip")
def audio_comfy_roundtrip():
    import time
    import torch

    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        return jsonify({"error": "Select an audio file."}), 400
    audio_bytes = upload.read()
    if not audio_bytes:
        return jsonify({"error": "The uploaded audio file is empty."}), 400
    fingerprint = hashlib.sha256(audio_bytes).hexdigest()
    vae = None
    waveform = latent = decoded = None
    started = time.perf_counter()
    report = None
    try:
        configure_comfy_imports()
        import comfy.audio
        import comfy.model_management
        import comfy.sd
        import comfy.utils

        checkpoint = Path(load_settings()["audio_vae_path"]).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Audio VAE checkpoint not found: {checkpoint}")
        waveform, source_rate, duration = _decode_uploaded_audio(audio_bytes)
        # Match ComfyUI's VAEEncodeAudio node: resample to the VAE wrapper's
        # audio_sample_rate (default 44100), then pass [B,L,C] into VAE.encode.
        input_rate = int(getattr(comfy.sd.VAE, "audio_sample_rate", 44100))
        if source_rate != input_rate:
            waveform = comfy.audio.resample(waveform, source_rate, input_rate)
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated() / 1024**2
        state_dict, metadata = comfy.utils.load_torch_file(str(checkpoint), return_metadata=True)
        state_dict = comfy.utils.state_dict_prefix_replace(
            state_dict,
            {"audio_vae.": "autoencoder.", "vocoder.": "vocoder."},
            filter_keys=True,
        )
        vae = comfy.sd.VAE(sd=state_dict, metadata=metadata)
        vae.throw_exception_if_invalid()
        del state_dict
        if vae.latent_channels != 8 or vae.latent_dim != 2:
            raise RuntimeError(
                f"Unexpected Audio VAE layout: channels={vae.latent_channels}, rank={vae.latent_dim}"
            )
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - started
        encode_start = time.perf_counter()
        with torch.inference_mode():
            latent = vae.encode(waveform.movedim(1, -1))
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - encode_start
        decode_start = time.perf_counter()
        with torch.inference_mode():
            decoded = vae.decode(latent).movedim(-1, 1).contiguous()
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - decode_start
        output_rate = int(getattr(vae, "audio_sample_rate_output", getattr(vae, "audio_sample_rate", 44100)))
        audio_id = uuid.uuid4().hex
        _AUDIO_PREVIEWS[audio_id] = _wav_bytes(decoded, output_rate)
        latent_cpu = latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
        decoded_cpu = decoded.detach().to(device="cpu", dtype=torch.float32).contiguous()
        _BASELINE[fingerprint] = {
            "latent": latent_cpu,
            "decoded": decoded_cpu,
            "waveform": waveform.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "sample_rate": output_rate,
        }
        report = {
            "test_id": "LTX2-AUDIO-VAE-ENCODE-DECODE-001",
            "result": "PASS",
            "backend": "ComfyUI native Audio VAE reference baseline",
            "checkpoint": str(checkpoint),
            "source_file": upload.filename,
            "source_sha256": fingerprint,
            "source_sample_rate": source_rate,
            "vae_input_sample_rate": input_rate,
            "source_channels": int(waveform.shape[1]),
            "source_duration_seconds": round(duration, 4),
            "latent_shape": list(latent.shape),
            "latent_dtype": str(latent.dtype),
            "latent_min": float(latent.min().item()),
            "latent_max": float(latent.max().item()),
            "latent_mean": float(latent.float().mean().item()),
            "latent_std": float(latent.float().std().item()),
            "decoded_shape": list(decoded.shape),
            "decoded_dtype": str(decoded.dtype),
            "decoded_min": float(decoded.min().item()),
            "decoded_max": float(decoded.max().item()),
            "decoded_mean": float(decoded.float().mean().item()),
            "decoded_std": float(decoded.float().std().item()),
            "output_sample_rate": output_rate,
            "load_seconds": round(load_seconds, 3),
            "encode_seconds": round(encode_seconds, 3),
            "decode_seconds": round(decode_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "cuda_allocated_before_mb": round(allocated_before, 1),
            "cuda_allocated_after_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "disk_writes": False,
            "audio_url": f"/api/audio/{audio_id}",
            "next_step": "Run the standalone Audio VAE with this exact same source file and compare latent and decoded waveform tensors.",
        }
        return jsonify(report)
    except Exception as exc:
        log.exception("ComfyUI Audio VAE baseline failed")
        return jsonify({
            "test_id": "LTX2-AUDIO-VAE-ENCODE-DECODE-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
        }), 500
    finally:
        vae = None
        del waveform, latent, decoded
        gc.collect()
        try:
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



@app.post("/api/audio-standalone-roundtrip")
def audio_standalone_roundtrip():
    import time
    import torch
    from standalone_audio_vae.runtime import StandaloneAudioVAE
    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        return jsonify({"test_id":"LTX2-AUDIO-VAE-STANDALONE-ENCODE-DECODE-002","result":"FAIL","error":"Select the same file used for Test 001."}),400
    fingerprint = hashlib.sha256(upload.read()).hexdigest()
    baseline = _BASELINE.get(fingerprint)
    if baseline is None:
        return jsonify({"test_id":"LTX2-AUDIO-VAE-STANDALONE-ENCODE-DECODE-002","result":"FAIL","error":"Run Test 001 first with this exact source file."}),409
    started=time.perf_counter()
    runtime=None
    try:
        checkpoint=Path(load_settings()["audio_vae_path"]).expanduser()
        torch.cuda.synchronize()
        allocated_before=torch.cuda.memory_allocated()/1024**2
        runtime=StandaloneAudioVAE(str(checkpoint),device="cuda")
        load_seconds=time.perf_counter()-started
        encode_start=time.perf_counter()
        with torch.inference_mode():
            latent=runtime.encode(baseline["waveform"].to("cuda",dtype=torch.float32),sample_rate=44100)
        torch.cuda.synchronize()
        encode_seconds=time.perf_counter()-encode_start
        decode_start=time.perf_counter()
        with torch.inference_mode():
            decoded=runtime.decode(latent)
        torch.cuda.synchronize()
        decode_seconds=time.perf_counter()-decode_start
        latent_cpu=latent.detach().float().cpu().contiguous()
        decoded_cpu=decoded.detach().float().cpu().contiguous()
        ref_latent,ref_decoded=baseline["latent"],baseline["decoded"]
        if tuple(latent_cpu.shape)!=tuple(ref_latent.shape):
            raise RuntimeError(f"Latent shape mismatch: {tuple(latent_cpu.shape)} vs {tuple(ref_latent.shape)}")
        if tuple(decoded_cpu.shape)!=tuple(ref_decoded.shape):
            raise RuntimeError(f"Decoded shape mismatch: {tuple(decoded_cpu.shape)} vs {tuple(ref_decoded.shape)}")
        ld=(latent_cpu-ref_latent).abs()
        dd=(decoded_cpu-ref_decoded).abs()
        audio_id=uuid.uuid4().hex
        _AUDIO_PREVIEWS[audio_id]=_wav_bytes(decoded_cpu,int(baseline["sample_rate"]))
        report={"test_id":"LTX2-AUDIO-VAE-STANDALONE-ENCODE-DECODE-002",
            "result":"PASS" if ld.max().item()<=1e-4 and dd.max().item()<=1e-4 else "FAIL",
            "backend":"Studio standalone Audio VAE runtime","checkpoint":str(checkpoint),"source_sha256":fingerprint,
            "comparison_to_test_001":{"reference_available_for_same_input":True,"latent_max_abs_difference":float(ld.max()),"latent_mean_abs_difference":float(ld.mean()),"decoded_max_abs_difference":float(dd.max()),"decoded_mean_abs_difference":float(dd.mean())},
            "latent_shape":list(latent_cpu.shape),"latent_dtype":str(latent.dtype),"decoded_shape":list(decoded_cpu.shape),"decoded_dtype":str(decoded.dtype),
            "load_seconds":round(load_seconds,3),"encode_seconds":round(encode_seconds,3),"decode_seconds":round(decode_seconds,3),"total_seconds":round(time.perf_counter()-started,3),
            "cuda_allocated_before_mb":round(allocated_before,1),"cuda_allocated_after_mb":round(torch.cuda.memory_allocated()/1024**2,1),
            "output_sample_rate":int(baseline["sample_rate"]),"disk_writes":False,"audio_url":"/api/audio/"+audio_id}
        return jsonify(report)
    except Exception as exc:
        log.exception("Standalone Audio VAE Test 002 failed")
        return jsonify({"test_id":"LTX2-AUDIO-VAE-STANDALONE-ENCODE-DECODE-002","result":"FAIL","error":f"{type(exc).__name__}: {exc}","total_seconds":round(time.perf_counter()-started,3),"disk_writes":False}),500
    finally:
        if runtime is not None: runtime.close()
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

@app.post("/api/audio-standalone-lifecycle")
def audio_standalone_lifecycle():
    import time
    import torch
    from standalone_audio_vae.runtime import StandaloneAudioVAE

    test_id = "LTX2-AUDIO-VAE-STANDALONE-LIFECYCLE-003"
    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        return jsonify({"test_id": test_id, "result": "FAIL", "error": "Select the same file used for Test 001."}), 400
    fingerprint = hashlib.sha256(upload.read()).hexdigest()
    baseline = _BASELINE.get(fingerprint)
    if baseline is None:
        return jsonify({"test_id": test_id, "result": "FAIL", "error": "Run Test 001 first with this exact source file."}), 409

    started = time.perf_counter()
    checkpoint = Path(load_settings()["audio_vae_path"]).expanduser()
    torch.cuda.synchronize()
    allocated_start = torch.cuda.memory_allocated()
    cycles = []
    all_passed = True
    try:
        for cycle_index in range(2):
            cycle_started = time.perf_counter()
            runtime = None
            latent_cpu = decoded_cpu = None
            try:
                runtime = StandaloneAudioVAE(str(checkpoint), device="cuda")
                with torch.inference_mode():
                    latent = runtime.encode(baseline["waveform"].to("cuda", dtype=torch.float32), sample_rate=44100)
                    decoded = runtime.decode(latent)
                torch.cuda.synchronize()
                latent_cpu = latent.detach().float().cpu().contiguous()
                decoded_cpu = decoded.detach().float().cpu().contiguous()
                latent_diff = (latent_cpu - baseline["latent"]).abs()
                decoded_diff = (decoded_cpu - baseline["decoded"]).abs()
                shape_ok = tuple(latent_cpu.shape) == tuple(baseline["latent"].shape) and tuple(decoded_cpu.shape) == tuple(baseline["decoded"].shape)
                values_ok = shape_ok and latent_diff.max().item() <= 1e-4 and decoded_diff.max().item() <= 1e-4
                del latent, decoded, latent_diff, decoded_diff
            finally:
                if runtime is not None:
                    runtime.close()
                runtime = None
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            allocated_after_close = torch.cuda.memory_allocated()
            leaked_mb = max(0.0, (allocated_after_close - allocated_start) / 1024**2)
            cycle_passed = values_ok and leaked_mb <= 32.0
            all_passed = all_passed and cycle_passed
            cycles.append({
                "cycle": cycle_index + 1,
                "result": "PASS" if cycle_passed else "FAIL",
                "latent_shape": list(latent_cpu.shape),
                "decoded_shape": list(decoded_cpu.shape),
                "latent_max_abs_difference": float((latent_cpu - baseline["latent"]).abs().max()),
                "decoded_max_abs_difference": float((decoded_cpu - baseline["decoded"]).abs().max()),
                "cuda_allocated_after_close_mb": round(allocated_after_close / 1024**2, 1),
                "cuda_allocated_delta_after_close_mb": round((allocated_after_close - allocated_start) / 1024**2, 1),
                "cycle_seconds": round(time.perf_counter() - cycle_started, 3),
            })
            del latent_cpu, decoded_cpu
        return jsonify({
            "test_id": test_id,
            "result": "PASS" if all_passed else "FAIL",
            "backend": "Studio standalone Audio VAE runtime",
            "cycles": cycles,
            "cycle_count": len(cycles),
            "cuda_allocated_before_mb": round(allocated_start / 1024**2, 1),
            "total_seconds": round(time.perf_counter() - started, 3),
            "source_sha256": fingerprint,
            "disk_writes": False,
        })
    except Exception as exc:
        log.exception("Standalone Audio VAE Test 003 failed")
        return jsonify({"test_id": test_id, "result": "FAIL", "error": f"{type(exc).__name__}: {exc}", "cycles": cycles, "total_seconds": round(time.perf_counter() - started, 3), "disk_writes": False}), 500


@app.get("/api/audio/<audio_id>")
def audio_preview(audio_id: str):
    content = _AUDIO_PREVIEWS.get(audio_id)
    if content is None:
        return jsonify({"error": "Audio preview expired; run the test again."}), 404
    return send_file(io.BytesIO(content), mimetype="audio/wav", download_name="audio_vae_preview.wav")


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Audio upload exceeds the 40 MB limit."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
