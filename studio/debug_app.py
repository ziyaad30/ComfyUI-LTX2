from __future__ import annotations

import ctypes
import gc
import json
import logging
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parent
DEFAULT_GEMMA = r"C:/Users/User/PycharmProjects/pythonProject/models/clip/gemma-3-12b-it-Q3_K_S.gguf"
DEFAULT_CONNECTOR = r"C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors"

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="[LTX23-TEXT-ENCODER] %(levelname)s: %(message)s")
log = logging.getLogger("LTX23TextEncoderDebug")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 Text Encoder Test</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:900px;margin:auto}h1{font-size:25px;margin:0 0 8px}
.sub,.note{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:20px;margin:16px 0}
label{display:block;font-size:13px;color:#bdc8d7;margin:12px 0 6px}
input,textarea{box-sizing:border-box;width:100%;background:#10151d;color:#e8edf5;border:1px solid #394657;border-radius:8px;padding:10px}
textarea{min-height:90px;resize:vertical}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:90px;color:#cbd8e8}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px}
@media(max-width:650px){.grid{grid-template-columns:1fr}}
</style></head><body><main class="wrap">
<h1>LTX-2.3 · Gemma Text Encoder</h1>
<p class="sub">Test 001 · Existing Gemma 3 12B GGUF + LTX-2.3 distilled feature-extractor weights. Uses the custom llama-cpp-python Gemma layer-capture API. No Transformers, ComfyUI, sampler, VAE, or production files are used.</p>
<section class="panel">
<label for="gemma">Gemma 3 12B GGUF</label><input id="gemma" value="C:/Users/User/PycharmProjects/pythonProject/models/clip/gemma-3-12b-it-Q3_K_S.gguf">
<label for="connector">LTX-2.3 distilled embeddings connector checkpoint</label><input id="connector" value="C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors">
<label for="wheel">Custom llama-cpp-python package folder (optional if already installed)</label><input id="wheel" placeholder="Leave blank to use llama_cpp installed in this Python environment">
<label for="prompt">Test prompt</label><textarea id="prompt">A cinematic shot of a small fishing boat moving slowly across a calm ocean at sunrise, gentle waves catching the warm golden light.</textarea>
<div class="grid">
<div><label for="gpu">GPU layers to offload</label><input id="gpu" type="number" min="1" max="99" value="20"></div>
<div><label for="ctx">Context size</label><input id="ctx" type="number" min="256" max="8192" value="2048"></div>
<div><label for="batch">Batch size</label><input id="batch" type="number" min="1" max="2048" value="256"></div>
<div><label for="chunk">Projection output-row chunk</label><input id="chunk" type="number" min="1" max="128" value="32"></div>
</div>
<p class="note">Checks the LTX-2.3 V2 feature extractor and the new checkpoint's video/audio connector inventories. Gemma must expose all 49 states (embedding output + 48 decoder layers). CUDA is required; CPU-only inference is disabled. Test tensors stay in RAM.</p>
<button id="run" onclick="runTest()">Run Test 001 · Gemma + LTX-2.3 feature extraction</button>
</section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Ready. Download the connector checkpoint, then run Test 001.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";
async function runTest(){
 const button=document.getElementById("run"),report=document.getElementById("report");
 const payload={gemma_path:document.getElementById("gemma").value,connector_path:document.getElementById("connector").value,
  llama_wheel_path:document.getElementById("wheel").value,prompt:document.getElementById("prompt").value,
  gpu_layers:Number(document.getElementById("gpu").value),context:Number(document.getElementById("ctx").value),
  batch:Number(document.getElementById("batch").value),output_chunk:Number(document.getElementById("chunk").value)};
 button.disabled=true;button.textContent="Running Gemma + feature extractor…";
 report.textContent="Inspecting checkpoint metadata, loading Gemma GGUF, capturing 49 layer states, and running the LTX-2.3 V2 video/audio projections…";
 try{const response=await fetch("/api/test/text-encoder",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
 const result=await response.json();fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Run Test 001 · Gemma + LTX-2.3 feature extraction";}
}
async function copyAll(){const value=fullReport||document.getElementById("report").textContent;
 try{await navigator.clipboard.writeText(value);document.getElementById("status").textContent="Copied.";}
 catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def _parse_checkpoint_config(metadata: dict) -> dict:
    """
    Safetensors metadata is optional. Some converted connector packs retain the
    weights but omit the original unified-checkpoint config metadata. The V2
    feature extractor is therefore identified from its dual aggregate tensors;
    any config values that are present are still validated.
    """
    raw = metadata.get("config")
    if raw is None:
        return {}
    try:
        config = raw if isinstance(raw, dict) else json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not parse connector 'config' metadata: {exc}") from exc
    transformer = config.get("transformer") if isinstance(config, dict) else None
    if transformer is None:
        return {}
    if not isinstance(transformer, dict):
        raise ValueError("Connector config.transformer must be an object.")
    expected = {
        "caption_proj_before_connector": True,
        "caption_projection_first_linear": False,
        "caption_proj_input_norm": False,
        "caption_projection_second_linear": False,
    }
    for key, expected_value in expected.items():
        if key in transformer and transformer[key] != expected_value:
            raise ValueError(
                f"Unsupported feature-extractor config: {key}={transformer[key]!r}; "
                f"expected {expected_value!r}."
            )
    return transformer

def _inspect_connector(path: Path):
    import torch
    from safetensors import safe_open
    if not path.is_file():
        raise FileNotFoundError(f"LTX-2.3 connector checkpoint not found: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        transformer = _parse_checkpoint_config(metadata)
        keys = list(sf.keys())
        # The standalone connector file may omit the original model config.
        # Dual aggregate tensors are the authoritative V2 architecture marker.
        video_key = "text_embedding_projection.video_aggregate_embed.weight"
        audio_key = "text_embedding_projection.audio_aggregate_embed.weight"
        has_video_v2 = video_key in keys
        has_audio_v2 = audio_key in keys
        if not (has_video_v2 and has_audio_v2):
            raise ValueError(
                "Checkpoint does not contain both V2 aggregate projection weights; "
                "found video=%s, audio=%s. This is not the expected LTX-2.3 AV connector pack."
                % (has_video_v2, has_audio_v2)
            )
        input_width = 3840 * 49
        required = (video_key, audio_key,
                    "text_embedding_projection.video_aggregate_embed.bias",
                    "text_embedding_projection.audio_aggregate_embed.bias")
        missing = [key for key in required if key not in keys]
        if missing:
            raise KeyError("Missing LTX-2.3 V2 feature-extractor tensors: " + ", ".join(missing))
        video_shape = tuple(sf.get_slice(video_key).get_shape())
        audio_shape = tuple(sf.get_slice(audio_key).get_shape())
        if len(video_shape) != 2 or video_shape[1] != input_width:
            raise ValueError(f"Video aggregate weight shape {video_shape}; expected [video_dim,{input_width}]")
        if len(audio_shape) != 2 or audio_shape[1] != input_width:
            raise ValueError(f"Audio aggregate weight shape {audio_shape}; expected [audio_dim,{input_width}]")
        video_prefix = "model.diffusion_model.video_embeddings_connector."
        audio_prefix = "model.diffusion_model.audio_embeddings_connector."
        video_keys = [key for key in keys if key.startswith(video_prefix)]
        audio_keys = [key for key in keys if key.startswith(audio_prefix)]
        if not video_keys or not audio_keys:
            raise ValueError(f"Checkpoint connector tensors missing: video={len(video_keys)}, audio={len(audio_keys)}")
        return {
            "metadata": {key: value for key, value in metadata.items() if key != "config"},
            "config_metadata_present": "config" in metadata,
            "feature_extractor_variant": "V2 (dual aggregate tensors)",
            "transformer_config": transformer,
            "video_projection_shape": list(video_shape),
            "audio_projection_shape": list(audio_shape),
            "video_connector_tensor_count": len(video_keys),
            "audio_connector_tensor_count": len(audio_keys),
        }


def _capture_gemma(model_path: Path, prompt: str, gpu_layers: int,
                   context: int, batch: int, wheel_path: str):
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test; CPU-only inference is disabled.")
    if not model_path.is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {model_path}")
    if not prompt.strip():
        raise ValueError("Enter a non-empty test prompt.")
    if gpu_layers < 1 or context < 256 or batch < 1:
        raise ValueError("GPU layers must be at least 1; context and batch must be positive.")
    if wheel_path.strip():
        wheel = Path(wheel_path).expanduser().resolve()
        if not wheel.is_dir():
            raise FileNotFoundError(f"llama-cpp-python package folder not found: {wheel}")
        if str(wheel) not in sys.path:
            sys.path.insert(0, str(wheel))
    from llama_cpp import Llama
    from llama_cpp import llama_cpp as binding
    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError("Loaded llama_cpp lacks llama_get_gemma3_layer_outputs; the custom Gemma layer-capture build is required.")
    llm = Llama(model_path=str(model_path), n_gpu_layers=int(gpu_layers),
                n_ctx=int(context), n_batch=int(batch), logits_all=True,
                use_mmap=True, verbose=False)
    try:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens:
            raise RuntimeError("Gemma tokenizer returned no tokens.")
        if len(tokens) >= context:
            raise ValueError(f"Prompt token count {len(tokens)} reaches context size {context}.")
        llm.reset()
        llm.eval(tokens)
        n_layers, n_tokens, n_embd = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
        ptr = binding.llama_get_gemma3_layer_outputs(
            llm._ctx.ctx, ctypes.byref(n_layers), ctypes.byref(n_tokens), ctypes.byref(n_embd))
        actual = (n_layers.value, n_tokens.value, n_embd.value)
        expected = (49, len(tokens), 3840)
        if not ptr:
            raise RuntimeError("Gemma native layer capture returned NULL.")
        if actual != expected:
            raise RuntimeError(f"Gemma capture shape {actual}; expected {expected}.")
        count = n_layers.value * n_tokens.value * n_embd.value
        captured = np.ctypeslib.as_array(ptr, shape=(count,))
        states_np = captured.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
        del captured
        if not np.isfinite(states_np).all():
            raise RuntimeError("Gemma layer capture contains NaN or Inf.")
        states = torch.from_numpy(states_np).permute(0, 2, 1).unsqueeze(0).contiguous()
        return llm, tokens, states
    except Exception:
        close = getattr(llm, "close", None)
        if callable(close):
            close()
        raise


def _run_v2_projection(connector_path: Path, states, output_chunk: int):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    if output_chunk < 1 or output_chunk > 128:
        raise ValueError("Projection chunk must be between 1 and 128.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the LTX-2.3 V2 feature projection.")
    batch, tokens, hidden, layers = states.shape
    if (batch, hidden, layers) != (1, 3840, 49):
        raise ValueError(f"Unexpected hidden-state tensor shape: {tuple(states.shape)}")
    variance = torch.mean(states.float().square(), dim=2, keepdim=True)
    normed = (states.float() * torch.rsqrt(variance + 1e-6)).reshape(
        batch, tokens, hidden * layers).to(torch.float16)
    outputs = {}
    projection_keys = {
        "video": ("text_embedding_projection.video_aggregate_embed.weight",
                  "text_embedding_projection.video_aggregate_embed.bias"),
        "audio": ("text_embedding_projection.audio_aggregate_embed.weight",
                  "text_embedding_projection.audio_aggregate_embed.bias"),
    }
    with safe_open(str(connector_path), framework="pt", device="cpu") as sf:
        for modality, (weight_key, bias_key) in projection_keys.items():
            weight_slice = sf.get_slice(weight_key)
            output_dim, input_dim = weight_slice.get_shape()
            if input_dim != hidden * layers:
                raise RuntimeError(f"{modality} projection input width {input_dim}; expected {hidden * layers}.")
            bias = sf.get_tensor(bias_key).to(device="cuda", dtype=torch.float16)
            result = torch.empty((batch, tokens, output_dim), dtype=torch.float16, device="cpu")
            x_cuda = normed.to(device="cuda")
            for start in range(0, output_dim, output_chunk):
                end = min(start + output_chunk, output_dim)
                weight = weight_slice[start:end].to(device="cuda", dtype=torch.float16)
                with torch.inference_mode():
                    projected = F.linear(x_cuda, weight, bias[start:end])
                result[:, :, start:end] = projected.to(device="cpu")
                del weight, projected
                torch.cuda.synchronize()
            if not torch.isfinite(result).all():
                raise RuntimeError(f"{modality} feature projection produced NaN or Inf.")
            outputs[modality] = result.contiguous()
            del x_cuda, bias, result
            torch.cuda.empty_cache()
    return outputs


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"app": "LTX-2.3 Gemma text encoder test", "port": 5555,
                    "test_id": "LTX23-TEXT-ENCODER-001", "disk_writes": False})


@app.post("/api/test/text-encoder")
def text_encoder_test():
    import torch
    started = time.perf_counter()
    llm = None
    states = None
    try:
        payload = request.get_json(silent=True) or {}
        gemma_path = Path(str(payload.get("gemma_path", DEFAULT_GEMMA))).expanduser()
        connector_path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        prompt = str(payload.get("prompt", ""))
        gpu_layers = int(payload.get("gpu_layers", 20))
        context = int(payload.get("context", 2048))
        batch = int(payload.get("batch", 256))
        output_chunk = int(payload.get("output_chunk", 32))
        wheel_path = str(payload.get("llama_wheel_path", ""))
        connector_info = _inspect_connector(connector_path)
        torch.cuda.synchronize()
        cuda_before = torch.cuda.memory_allocated() / 1024**2
        capture_started = time.perf_counter()
        llm, tokens, states = _capture_gemma(gemma_path, prompt, gpu_layers, context, batch, wheel_path)
        capture_seconds = time.perf_counter() - capture_started
        torch.cuda.synchronize()
        gemma_cuda = torch.cuda.memory_allocated() / 1024**2
        projection_started = time.perf_counter()
        outputs = _run_v2_projection(connector_path, states, output_chunk)
        torch.cuda.synchronize()
        projection_seconds = time.perf_counter() - projection_started
        video, audio = outputs["video"], outputs["audio"]
        checks = {
            "gemma_49_layer_capture": tuple(states.shape) == (1, len(tokens), 3840, 49),
            "v2_video_projection_finite": bool(torch.isfinite(video).all()),
            "v2_audio_projection_finite": bool(torch.isfinite(audio).all()),
            "video_connector_weights_present": connector_info["video_connector_tensor_count"] > 0,
            "audio_connector_weights_present": connector_info["audio_connector_tensor_count"] > 0,
            "cuda_used": torch.cuda.is_available(),
        }
        report = {
            "test_id": "LTX23-TEXT-ENCODER-001",
            "result": "PASS" if all(checks.values()) else "FAIL",
            "backend": "Custom llama-cpp-python Gemma 3 layer capture + LTX-2.3 V2 feature extractor",
            "gemma_gguf": str(gemma_path),
            "connector_checkpoint": str(connector_path),
            "checkpoint_metadata": connector_info["metadata"],
            "v2_transformer_config": connector_info["transformer_config"],
            "config_metadata_present": connector_info["config_metadata_present"],
            "feature_extractor_variant": connector_info["feature_extractor_variant"],
            "prompt_tokens": len(tokens),
            "gemma_hidden_states": {"shape": list(states.shape), "dtype": str(states.dtype),
                                    "layers_including_embedding": int(states.shape[-1]),
                                    "hidden_width": int(states.shape[2]), "finite": True},
            "video_features": {"shape": list(video.shape), "dtype": str(video.dtype),
                               "min": float(video.min()), "max": float(video.max()), "mean": float(video.mean())},
            "audio_features": {"shape": list(audio.shape), "dtype": str(audio.dtype),
                               "min": float(audio.min()), "max": float(audio.max()), "mean": float(audio.mean())},
            "connector_inventory": {"video_tensors": connector_info["video_connector_tensor_count"],
                                     "audio_tensors": connector_info["audio_connector_tensor_count"]},
            "checks": checks,
            "timing_seconds": {"gemma_load_and_capture": round(capture_seconds, 3),
                               "v2_feature_projection": round(projection_seconds, 3),
                               "total": round(time.perf_counter() - started, 3)},
            "cuda_memory_mb": {"before": round(cuda_before, 1),
                               "after_gemma_capture": round(gemma_cuda, 1),
                               "peak": round(torch.cuda.max_memory_allocated() / 1024**2, 1)},
            "disk_writes": False,
            "production_files_modified": False,
            "note": "This test validates Gemma layer capture, the LTX-2.3 V2 dual feature projections, and both connector tensor inventories. The 1D connector transformer forwards remain a separate next test step.",
        }
        return jsonify(report)
    except Exception as exc:
        log.exception("LTX-2.3 text encoder Test 001 failed")
        return jsonify({"test_id": "LTX23-TEXT-ENCODER-001", "result": "FAIL",
                        "error": f"{type(exc).__name__}: {exc}",
                        "total_seconds": round(time.perf_counter() - started, 3),
                        "disk_writes": False, "production_files_modified": False}), 500
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        llm = None
        states = None
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
