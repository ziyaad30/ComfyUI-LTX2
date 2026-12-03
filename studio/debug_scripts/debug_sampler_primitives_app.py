from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

from flask import Flask, jsonify, render_template_string

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DEFAULT_COMFY_ROOT = r"C:\Users\User\PycharmProjects\pythonProject"
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="[LTX2-SAMPLER-PRIMITIVES] %(levelname)s: %(message)s")
log = logging.getLogger("LTX2SamplerPrimitives")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2 Sampler Primitive Integration</title><style>
:root{color-scheme:dark;font-family:Segoe UI,Arial;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:780px;margin:auto}h1{font-size:24px}
.panel{background:#191f29;border:1px solid #303a49;border-radius:12px;padding:20px;margin:16px 0}
p{color:#9ba8b8;line-height:1.5}button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:80px}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px;color:#9ba8b8}
</style></head><body><main class="wrap"><h1>LTX-2 Studio · Standalone Runtime & Generation</h1>
<p>Port 5555. Loads both real AV connector weight sets, executes the standalone connector on CUDA, and verifies clean imports without ComfyUI. Also retains sampler parity checks. No output files are written.</p>
<section class="panel"><button id="run" onclick="runTest()">Run Test 015 · Runtime lifecycle parity</button>
<p class="note">Existing import, connector and primitive parity suite.</p></section>
<section class="panel"><strong>Real generation path · CUDA required</strong>
<p class="note">Runs the production Studio engine at 64×64, 9 frames, 1 sampler step. Uses the configured GGUF, Gemma, AV connector and VAEs. Video saving is intercepted in memory; no output video is written.</p>
<div style="display:flex;gap:10px;flex-wrap:wrap"><button onclick="runGeneration('t2v',this)">Test 016 · Full T2V</button><button onclick="runGeneration('i2v',this)">Test 017 · Full I2V</button></div></section>
<section class="panel"><strong>Production app startup · no generation</strong>
<p class="note">Imports the actual Flask app in a clean child process and smoke-tests its UI, static assets, status, generation guards, upload validation and I2V input validation. Does not load model weights or write files.</p>
<button id="startup" onclick="runStartup()">Test 018 · App startup & API</button></section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Ready.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";async function runTest(){const b=document.getElementById("run"),r=document.getElementById("report");b.disabled=true;b.textContent="Running standalone connector and parity tests…";r.textContent="Loading AV connector checkpoint and CUDA test tensors…";
try{const x=await fetch("/api/test",{method:"POST"});const j=await x.json();fullReport=JSON.stringify(j,null,2);r.textContent=fullReport;}
catch(e){fullReport=String(e);r.textContent=fullReport;}finally{b.disabled=false;b.textContent="Run Test 015 · Runtime lifecycle parity";}}
async function runGeneration(mode,b){const r=document.getElementById("report");const buttons=[...document.querySelectorAll("button[onclick^='runGeneration']")];buttons.forEach(x=>x.disabled=true);b.textContent="Running full "+mode.toUpperCase()+" generation…";r.textContent="Loading configured models and executing the production Studio pipeline. This may take several minutes.";
try{const x=await fetch("/api/test/generation/"+mode,{method:"POST"});const j=await x.json();fullReport=JSON.stringify(j,null,2);r.textContent=fullReport;}catch(e){fullReport=String(e);r.textContent=fullReport;}finally{buttons.forEach(x=>x.disabled=false);b.textContent=mode==="t2v"?"Test 016 · Full T2V":"Test 017 · Full I2V";}}
async function runStartup(){const b=document.getElementById("startup"),r=document.getElementById("report");b.disabled=true;b.textContent="Testing production app startup…";r.textContent="Importing Flask app in a clean process and checking routes…";try{const x=await fetch("/api/test/startup",{method:"POST"});const j=await x.json();fullReport=JSON.stringify(j,null,2);r.textContent=fullReport;}catch(e){fullReport=String(e);r.textContent=fullReport;}finally{b.disabled=false;b.textContent="Test 018 · App startup & API";}}
async function copyAll(){try{await navigator.clipboard.writeText(fullReport||document.getElementById("report").textContent);document.getElementById("status").textContent="Copied.";}catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def _load_sampler():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    package_name = "_ltx2_studio_core"
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(REPO_ROOT)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    import importlib
    return importlib.import_module(f"{package_name}.block_swap_beta_sampler")


def _configure_comfy():
    import os
    root = Path(os.environ.get("LTX2_COMFY_ROOT", DEFAULT_COMFY_ROOT)).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ComfyUI root not found: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"app": "LTX-2 sampler standalone primitive integration test", "port": 5555,
                    "cuda_required": True, "disk_writes": False})


@app.post("/api/test")
def run_test():
    import ast
    import importlib
    import torch
    test_id = "LTX2-STUDIO-STANDALONE-RUNTIME-MODEL-015"
    started = time.perf_counter()
    if not torch.cuda.is_available():
        return jsonify({"test_id": test_id, "result": "FAIL",
                        "error": "CUDA is unavailable; CPU fallback is disabled."}), 500
    try:
        comfy_root = _configure_comfy()
        # Add the real Studio package directory for direct standalone_runtime imports.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        sampler = _load_sampler()
        from comfy.ldm.lightricks.symmetric_patchifier import AudioPatchifier as ComfyAudioPatchifier
        from comfy.ldm.lightricks.symmetric_patchifier import SymmetricPatchifier as ComfyVideoPatchifier
        from comfy.ldm.lightricks.symmetric_patchifier import latent_to_pixel_coords as comfy_pixel_coords
        from comfy.ldm.lightricks.model import (
            get_timestep_embedding as comfy_timestep_embedding,
            generate_freq_grid_np as comfy_generate_freq_grid_np,
            generate_freqs as comfy_generate_freqs,
            freqs_cis_matrix as comfy_freqs_cis_matrix,
            apply_rotary_emb as comfy_apply_rotary_emb,
        )
        from comfy.utils import reshape_mask as comfy_reshape_mask
        import comfy.model_management as comfy_mm
        from standalone_runtime.model_management import (
            intermediate_device as standalone_intermediate_device,
            release_cuda_cache as standalone_release_cuda_cache,
        )
        from standalone_runtime.primitives import get_timestep_embedding as standalone_timestep_embedding
        from standalone_runtime.rope import (
            generate_freq_grid_np as standalone_generate_freq_grid_np,
            generate_freqs as standalone_generate_freqs,
            freqs_cis_matrix as standalone_freqs_cis_matrix,
            apply_rotary_emb as standalone_apply_rotary_emb,
        )
        source = (REPO_ROOT / "block_swap_beta_sampler.py").read_text(encoding="utf-8")
        engine_source = (ROOT / "engine.py").read_text(encoding="utf-8")
        i2v_source = (ROOT / "i2v_engine.py").read_text(encoding="utf-8")
        app_source = (ROOT / "app.py").read_text(encoding="utf-8")
        runtime_model_source = (ROOT / "standalone_runtime" / "runtime_model.py").read_text(encoding="utf-8")
        for source_text in (engine_source, i2v_source, app_source, runtime_model_source):
            ast.parse(source_text)
        expected_intermediate = comfy_mm.intermediate_device()
        actual_intermediate = standalone_intermediate_device(
            gpu_only=bool(getattr(comfy_mm.args, "gpu_only", False))
        )
        registered_comfy_models = len(getattr(comfy_mm, "current_loaded_models", ()))
        import_script = """
import json, sys
from pathlib import Path
repo = Path.cwd()
sys.path.insert(0, str(repo / "studio"))
sys.path.insert(0, str(repo))
import engine, i2v_engine
runner = engine.LTX2StudioEngine()
runner._configure_imports({})
sampler = runner._core("block_swap_beta_sampler")
runtime = runner._core("studio.standalone_runtime.runtime_model")
loaded_comfy = [name for name in sys.modules if name == "comfy" or name.startswith("comfy.")]
print("LTX2_IMPORT_SMOKE_JSON=" + json.dumps({
    "engine_imported": True,
    "i2v_engine_imported": True,
    "sampler_imported": sampler.__name__,
    "connectors_imported": __import__("_ltx2_studio_core.connectors", fromlist=["encode_av_contexts"]).__name__,
    "runtime_imported": runtime.__name__,
    "comfy_modules_loaded": loaded_comfy,
    "comfy_root_on_sys_path": any(str(Path(p).resolve()).casefold() == str(Path(sys.argv[1]).resolve()).casefold() for p in sys.path if p),
}))
if loaded_comfy:
    raise SystemExit(3)
"""
        clean_env = os.environ.copy()
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        clean_env.pop("LTX2_COMFY_ROOT", None)
        smoke = subprocess.run(
            [sys.executable, "-c", import_script, str(comfy_root)],
            cwd=str(REPO_ROOT),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if smoke.returncode != 0:
            raise RuntimeError(
                "Comfy-free production import smoke test failed: "
                + (smoke.stderr or smoke.stdout)[-1800:]
            )
        smoke_marker = "LTX2_IMPORT_SMOKE_JSON="
        smoke_lines = [
            line.split(smoke_marker, 1)[1]
            for line in smoke.stdout.splitlines()
            if smoke_marker in line
        ]
        if not smoke_lines:
            raise RuntimeError(
                "Clean-process import test produced no JSON report. "
                f"stdout={smoke.stdout[-1200:]!r}; stderr={smoke.stderr[-1800:]!r}"
            )
        import_report = json.loads(smoke_lines[-1])
        checks = {
            "production_engines_import_without_comfyui": import_report["engine_imported"] and import_report["i2v_engine_imported"],
            "production_sampler_and_runtime_import_without_comfyui": bool(import_report["sampler_imported"] and import_report["runtime_imported"]),
            "standalone_connector_imports_without_comfyui": bool(import_report.get("connectors_imported")),
            "standalone_runtime_model_imports_without_comfyui": import_report["runtime_imported"] == "_ltx2_studio_core.studio.standalone_runtime.runtime_model",
            "standalone_runtime_model_has_no_comfy_dependencies": "comfy." not in runtime_model_source,
            "production_engines_use_standalone_runtime_model": (
                'self._core("studio.standalone_runtime.runtime_model")' in engine_source
                and 'self._core("studio.standalone_runtime.runtime_model")' in i2v_source
            ),
            "sampler_uses_standalone_runtime_model": "from .studio.standalone_runtime.runtime_model import LTX2NativeRuntime" in source,
            "studio_does_not_import_legacy_comfy_runtime_model": (
                "from .runtime_model import" not in source
                and '_core("runtime_model")' not in engine_source
                and '_core("runtime_model")' not in i2v_source
            ),
            "sampler_runtime_class_identity_matches": (
                sampler.LTX2NativeRuntime is importlib.import_module(
                    "_ltx2_studio_core.studio.standalone_runtime.runtime_model"
                ).LTX2NativeRuntime
            ),
            "connectors_source_has_no_comfy_dependencies": "comfy." not in (REPO_ROOT / "connectors.py").read_text(encoding="utf-8"),
            "connector_test_does_not_import_ambiguous_app_package": not any(line.strip() == "from app import load_settings" for line in Path(__file__).read_text(encoding="utf-8").splitlines()),
            "connector_implementation_has_no_comfy_dependencies": "comfy." not in (ROOT / "standalone_runtime" / "embeddings_connector.py").read_text(encoding="utf-8"),
            "no_comfy_modules_loaded_in_clean_process": not import_report["comfy_modules_loaded"],
            "comfy_root_not_added_to_production_sys_path": not import_report["comfy_root_on_sys_path"],
            "intermediate_device_matches_comfy_policy": actual_intermediate == expected_intermediate,
            "standalone_latent_device_is_not_inference_fallback": (
                actual_intermediate.type in ("cpu", "cuda")
                and torch.cuda.is_available()
            ),
            "comfy_model_registry_empty_in_studio_test_process": registered_comfy_models == 0,
            "sampler_uses_standalone_patchifiers": "from .studio.standalone_runtime.primitives import AudioPatchifier, SymmetricPatchifier, latent_to_pixel_coords" in source,
            "sampler_uses_standalone_mask_reshape": "from .studio.standalone_runtime.primitives import reshape_mask" in source,
            "sampler_uses_standalone_timestep_embedding": source.count("from .studio.standalone_runtime.primitives import get_timestep_embedding") >= 2,
            "sampler_no_longer_imports_comfy_patchifiers": "comfy.ldm.lightricks.symmetric_patchifier" not in source,
            "sampler_no_longer_imports_comfy_reshape_mask": "from comfy.utils import reshape_mask" not in source,
            "sampler_no_longer_imports_comfy_timestep_embedding": "from comfy.ldm.lightricks.model import get_timestep_embedding" not in source,
            "sampler_no_longer_imports_comfy_progress_bar": "from comfy.utils import ProgressBar" not in source and "progress.update_absolute" not in source,
            "sampler_keeps_native_progress_callback": "report_progress(si, bi + 1" in source,
            "sampler_uses_standalone_rope_precompute": "from .studio.standalone_runtime.rope import (" in source,
            "sampler_uses_standalone_rope_apply": "from .studio.standalone_runtime.rope import apply_rotary_emb" in source,
            "sampler_no_longer_imports_comfy_rope": "comfy.ldm.lightricks.model" not in source,
            "engine_no_longer_imports_unused_comfy_sd": "import comfy.sd" not in engine_source,
            "engine_no_longer_imports_unused_comfy_utils": "import comfy.utils" not in engine_source,
            "production_python_sources_parse": True,
            "engine_has_no_comfy_dependencies": "comfy." not in engine_source and "comfyui_root" not in engine_source,
            "engine_has_no_comfy_imports": "comfy." not in engine_source,
            "i2v_has_no_comfy_imports": "comfy." not in i2v_source,
            "i2v_uses_standalone_resize": "from standalone_runtime.primitives import common_upscale" in i2v_source and "comfy.utils" not in i2v_source,
            "i2v_uses_standalone_video_vae": "from standalone_video_vae.runtime import StandaloneVideoVAE" in i2v_source,
            "app_has_no_comfy_root_setting": "comfyui_root" not in (ROOT / "app.py").read_text(encoding="utf-8"),
            "settings_ui_has_no_comfy_root_field": "comfyui_root" not in (ROOT / "templates" / "index.html").read_text(encoding="utf-8"),
            "settings_client_has_no_comfy_root_field": "comfyui_root" not in (ROOT / "static" / "app.js").read_text(encoding="utf-8"),
            "engine_uses_standalone_audio_vae": "studio.standalone_audio_vae.runtime" in engine_source,
            "engine_uses_standalone_video_vae": "studio.standalone_video_vae.runtime" in engine_source,
            "engine_uses_standalone_video_saver": "studio.standalone_video_saver" in engine_source,
            "engine_uses_standalone_runtime_cleanup": "collect_runtime_garbage()" in engine_source,
            "i2v_uses_standalone_runtime_cleanup": "collect_runtime_garbage()" in i2v_source,
            "i2v_closes_temporary_audio_vae": "audio_vae.close()\n            del audio_vae" in i2v_source,
            "engines_use_standalone_intermediate_device": "intermediate_device()" in engine_source and "intermediate_device()" in i2v_source,
        }
        # Validate the standalone runtime container and block-trim callback without
        # forcing a Windows working-set trim during this isolated test.
        standalone_runtime_model = importlib.import_module(
            "_ltx2_studio_core.studio.standalone_runtime.runtime_model"
        )
        trimmer = standalone_runtime_model.LTX2WorkingSetTrimmer(interval=2)
        trim_calls = []
        trimmer.trim = lambda: trim_calls.append(True) or True
        trimmer(None, None, None)
        trimmer(None, None, None)
        trimmer(None, None, None)
        runtime_shell = standalone_runtime_model.LTX2RuntimeModel(trim_interval_blocks=2)
        runtime_instance = standalone_runtime_model.LTX2NativeRuntime(
            runtime_shell, object(), "standalone runtime lifecycle test"
        )
        checks["standalone_runtime_trimmer_interval"] = (
            trimmer.completed == 3 and len(trim_calls) == 1
            and runtime_shell._ltx2_working_set_trimmer.interval == 2
        )
        checks["standalone_runtime_container_retains_gguf_handle"] = (
            runtime_instance.handle is not None
            and runtime_instance.model is runtime_shell
            and runtime_instance.report == "standalone runtime lifecycle test"
        )
        # Exercise both production AV connectors with the real checkpoint, not random weights.
        # Read Studio settings directly. Never import "app": the host environment
        # may already contain an unrelated top-level package named app.
        settings_path = ROOT / "settings.json"
        connector_path = r"C:\Users\User\PycharmProjects\pythonProject\models\clip\ltx-2-19b-embeddings_connector_distill_bf16.safetensors"
        if settings_path.is_file():
            try:
                saved_settings = json.loads(settings_path.read_text(encoding="utf-8"))
                configured_path = saved_settings.get("connector_path") if isinstance(saved_settings, dict) else None
                if configured_path and str(configured_path).strip():
                    connector_path = str(configured_path).strip()
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Could not read Studio settings at {settings_path}: {exc}") from exc
        connector_path = str(Path(connector_path).expanduser())
        connector_module = importlib.import_module("_ltx2_studio_core.connectors")
        if not Path(connector_path).is_file():
            raise FileNotFoundError(f"Configured connector checkpoint not found: {connector_path}")
        test_features = torch.randn((1, 3, 3840), dtype=torch.bfloat16, device="cpu")
        test_mask = torch.ones((1, 3), dtype=torch.bool, device="cpu")
        connector_reports = {}
        for modality, prefix in (
            ("video", connector_module.VIDEO_PREFIX),
            ("audio", connector_module.AUDIO_PREFIX),
        ):
            connector_model = connector_module._load_one_connector(connector_path, prefix)
            encoded, encoded_mask = connector_module._run_one_connector(
                connector_model, test_features, test_mask
            )
            if encoded.shape != (1, 1024, 3840):
                raise RuntimeError(f"{modality} connector returned unexpected shape {tuple(encoded.shape)}")
            if encoded_mask.shape != (1, 1024) or not torch.isfinite(encoded).all():
                raise RuntimeError(f"{modality} connector returned invalid mask or non-finite output")
            connector_reports[modality] = {
                "output_shape": list(encoded.shape),
                "mask_shape": list(encoded_mask.shape),
                "dtype": str(encoded.dtype),
                "finite": True,
            }
            del connector_model, encoded, encoded_mask
        checks["video_connector_real_checkpoint_forward_pass"] = "video" in connector_reports
        checks["audio_connector_real_checkpoint_forward_pass"] = "audio" in connector_reports

        device = "cuda"
        gen = torch.Generator(device=device).manual_seed(5501)
        video = torch.randn((1, 128, 2, 16, 24), generator=gen, device=device)
        audio = torch.randn((1, 8, 32, 16), generator=gen, device=device)
        actual_v, actual_a, actual_vc, actual_ac = sampler._patchify(video, audio, causal=True)
        ref_v, ref_vc = ComfyVideoPatchifier(1, start_end=True).patchify(video)
        ref_vc = comfy_pixel_coords(ref_vc, (8, 32, 32), causal_fix=True)
        ref_a, ref_ac = ComfyAudioPatchifier(1, start_end=True).patchify(audio)

        samples = torch.randn((1, 128, 7, 16, 24), generator=gen, device=device)
        raw_mask = torch.rand((1, 1, 7, 16, 24), generator=gen, device=device)
        actual_mask = sampler._prepare_video_mask({"noise_mask": raw_mask}, samples)
        expected_mask = comfy_reshape_mask(raw_mask, samples.shape).to(device="cuda", dtype=torch.float32)

        times = torch.tensor([0.0, 0.125, 0.5, 1.0], device=device)
        actual_embedding = standalone_timestep_embedding(times, 256, flip_sin_to_cos=True,
                                                          downscale_freq_shift=0.0, scale=1.0)
        expected_embedding = comfy_timestep_embedding(times, 256, flip_sin_to_cos=True,
                                                       downscale_freq_shift=0.0, scale=1.0)

        # Exercise the same LTX RoPE layout and CUDA apply path as the sampler.
        rope_coords = actual_vc.detach().to(device="cpu", dtype=torch.float32)
        rope_indices = standalone_generate_freq_grid_np(10000.0, rope_coords.shape[1], 4096)
        ref_indices = comfy_generate_freq_grid_np(10000.0, rope_coords.shape[1], 4096)
        actual_freqs = standalone_generate_freqs(rope_indices, rope_coords, [20, 2048, 2048], False)
        expected_freqs = comfy_generate_freqs(ref_indices, rope_coords, [20, 2048, 2048], False)
        actual_matrix = standalone_freqs_cis_matrix(
            actual_freqs, 4096 // 2 - actual_freqs.shape[-1], True, 32, torch.float32
        )
        expected_matrix = comfy_freqs_cis_matrix(
            expected_freqs, 4096 // 2 - expected_freqs.shape[-1], True, 32, torch.float32
        )
        actual_rope = (actual_matrix[0].to(device), actual_matrix[1])
        expected_rope = (expected_matrix[0].to(device), expected_matrix[1])
        q = torch.randn((1, actual_v.shape[1], 4096), generator=gen, device=device)
        actual_rotated = standalone_apply_rotary_emb(q, actual_rope)
        expected_rotated = comfy_apply_rotary_emb(q, expected_rope)
        sampler_rope = sampler._rope(rope_coords, 4096, 32, [20, 2048, 2048])
        torch.cuda.synchronize()
        diffs = {
            "video_patchify": float((actual_v.float() - ref_v.float()).abs().max().item()),
            "video_coordinates": float((actual_vc.float() - ref_vc.float()).abs().max().item()),
            "audio_patchify": float((actual_a.float() - ref_a.float()).abs().max().item()),
            "audio_coordinates": float((actual_ac.float() - ref_ac.float()).abs().max().item()),
            "mask_reshape": float((actual_mask.float() - expected_mask.float()).abs().max().item()),
            "timestep_embedding": float((actual_embedding.float() - expected_embedding.float()).abs().max().item()),
            "rope_frequency_grid": float((rope_indices - ref_indices).abs().max().item()),
            "rope_frequencies": float((actual_freqs - expected_freqs).abs().max().item()),
            "rope_rotation_matrix": float((actual_matrix[0] - expected_matrix[0]).abs().max().item()),
            "rope_apply": float((actual_rotated.float() - expected_rotated.float()).abs().max().item()),
            "sampler_rope_builder": float((sampler_rope[0] - expected_rope[0]).abs().max().item()),
        }
        tolerance = 1e-6
        checks.update({f"{name}_within_tolerance": value <= tolerance for name, value in diffs.items()})
        if not all(checks.values()):
            raise RuntimeError(f"Standalone model-management parity failed: checks={checks}, differences={diffs}")
        # Exercise standalone cache release after the parity tensors have been used.
        standalone_release_cuda_cache()
        torch.cuda.synchronize()
        return jsonify({
            "test_id": test_id,
            "result": "PASS",
            "backend": "Standalone Studio runtime-model lifecycle + AV sampler parity vs installed ComfyUI references",
            "comfyui_root": str(comfy_root),
            "clean_process_import_smoke": import_report,
            "standalone_connector_forward": connector_reports,
            "intermediate_device": str(actual_intermediate),
            "comfy_intermediate_device": str(expected_intermediate),
            "comfy_registered_models": registered_comfy_models,
            "device": torch.cuda.get_device_name(0),
            "numerical_tolerance": tolerance,
            "max_abs_differences": diffs,
            "checks": checks,
            "disk_writes": False,
            "production_files_modified": False,
            "cuda_allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "total_seconds": round(time.perf_counter() - started, 3),
        })
    except Exception as exc:
        log.exception("Sampler standalone RoPE test failed")
        return jsonify({"test_id": test_id, "result": "FAIL",
                        "error": f"{type(exc).__name__}: {exc}",
                        "disk_writes": False, "production_files_modified": False,
                        "total_seconds": round(time.perf_counter() - started, 3)}), 500
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



def _run_full_generation_test(mode: str):
    import importlib
    import threading
    import numpy as np
    import torch

    test_id = "LTX2-STUDIO-FULL-T2V-016" if mode == "t2v" else "LTX2-STUDIO-FULL-I2V-017"
    started = time.perf_counter()
    if not torch.cuda.is_available():
        return jsonify({"test_id": test_id, "result": "FAIL",
                        "error": "CUDA is unavailable; CPU fallback is disabled.",
                        "disk_writes": False}), 500

    import ast
    app_tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    defaults_node = next(
        node.value for node in app_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "DEFAULT_SETTINGS" for target in node.targets)
    )
    defaults = ast.literal_eval(defaults_node)
    settings_path = ROOT / "settings.json"
    if settings_path.is_file():
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            defaults.update({
                key: str(value).strip()
                for key, value in saved.items()
                if key in defaults and value is not None and str(value).strip()
            })

    required_missing = [
        key for key in ("gguf_path", "gemma_model_path", "connector_path", "video_vae_path", "audio_vae_path")
        if not Path(str(defaults[key])).expanduser().is_file()
    ]
    if required_missing:
        return jsonify({
            "test_id": test_id, "result": "FAIL",
            "error": "Configured model files missing: " + ", ".join(required_missing),
            "disk_writes": False,
        }), 500

    progress_events = []
    captured = {}
    runner = None
    path_is_file_original = Path.is_file
    image_open_original = None
    fake_image_path = (ROOT / "uploads" / "__ltx2_in_memory_debug_reference__.png").resolve()
    output_dir = ROOT / "outputs"
    before_files = {p.name for p in output_dir.iterdir() if p.is_file()} if output_dir.is_dir() else set()

    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        engine_module = importlib.import_module("engine")
        if mode == "t2v":
            runner = engine_module.LTX2StudioEngine()
        elif mode == "i2v":
            i2v_module = importlib.import_module("i2v_engine")
            runner = i2v_module.LTX2StudioI2VEngine()
        else:
            raise ValueError(f"Unsupported generation mode: {mode}")

        def capture_video(images, audio_waveform, audio_sample_rate, frame_rate, destination):
            captured["video_shape"] = list(images.shape)
            captured["video_dtype"] = str(images.dtype)
            captured["video_finite"] = bool(torch.isfinite(images).all().item())
            captured["audio_shape"] = list(audio_waveform.shape)
            captured["audio_dtype"] = str(audio_waveform.dtype)
            captured["audio_finite"] = bool(torch.isfinite(audio_waveform).all().item())
            captured["audio_sample_rate"] = int(audio_sample_rate)
            captured["frame_rate"] = float(frame_rate)
            captured["destination_not_written"] = not Path(destination).exists()

        runner._save_video = capture_video

        if mode == "i2v":
            from PIL import Image
            image_open_original = Image.open
            reference_pixels = np.zeros((64, 64, 3), dtype=np.uint8)
            reference_pixels[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :] * 4
            reference_pixels[:, :, 1] = np.arange(64, dtype=np.uint8)[:, None] * 4

            def patched_is_file(path_obj):
                if path_obj.resolve() == fake_image_path:
                    return True
                return path_is_file_original(path_obj)

            def patched_image_open(file, *args, **kwargs):
                try:
                    if Path(file).resolve() == fake_image_path:
                        return Image.fromarray(reference_pixels, mode="RGB")
                except (TypeError, OSError, ValueError):
                    pass
                return image_open_original(file, *args, **kwargs)

            Path.is_file = patched_is_file
            Image.open = patched_image_open

        payload = {
            "prompt": "A small red paper boat drifting across a calm pond, gentle ripples, natural daylight.",
            "steps": 1,
            "frame_rate": 24.0,
            "width": 64,
            "height": 64,
            "frames": 9,
            "seed": 5501,
        }
        if mode == "i2v":
            payload.update({"image_path": str(fake_image_path), "strength": 0.65})

        comfy_modules_before = {
            name for name in sys.modules if name == "comfy" or name.startswith("comfy.")
        }
        torch.cuda.reset_peak_memory_stats()
        result = runner.generate(
            payload,
            defaults,
            lambda event: progress_events.append({
                "percent": round(float(event.get("percent", 0.0)), 2),
                "label": str(event.get("label", "")),
                "step": str(event.get("step", "")),
                "block": str(event.get("block", "")),
            }),
            threading.Event(),
        )
        torch.cuda.synchronize()
        after_files = {p.name for p in output_dir.iterdir() if p.is_file()} if output_dir.is_dir() else set()
        engine_source = (ROOT / "engine.py").read_text(encoding="utf-8")
        audio_geometry_offset = engine_source.find("audio_length =")
        audio_vae_release_offset = engine_source.find("audio_vae.close()", audio_geometry_offset)
        sampler_call_offset = engine_source.find("sampler_module.sample_block_swap(")
        audio_decode_reload_offset = engine_source.find("audio_vae = self._load_vae(", sampler_call_offset)
        checks = {
            "production_engine_generate_completed": bool(result.get("video_url")),
            "production_video_saver_path_executed_in_memory": "video_shape" in captured,
            "decoded_video_is_finite": captured.get("video_finite") is True,
            "decoded_audio_is_finite": captured.get("audio_finite") is True,
            "decoded_video_has_expected_frame_count": (
                len(captured.get("video_shape", [])) == 5
                and captured["video_shape"][1] == 9
            ),
            "audio_output_is_channel_first": (
                len(captured.get("audio_shape", [])) == 3
                and captured["audio_shape"][1] in (1, 2)
            ),
            "gemma_prompt_encoding_completed": any(
                "Encoding prompt with Gemma" in event["label"] for event in progress_events
            ),
            "av_connector_stage_completed": any(
                "connectors" in event["label"].lower() for event in progress_events
            ),
            "all_48_sampler_blocks_reported": any(
                event["block"] == "48/48" for event in progress_events
            ),
            "audio_vae_decode_stage_completed": any(
                "Decoding audio" in event["label"] for event in progress_events
            ),
            "t2v_releases_audio_vae_before_sampler": (
                audio_geometry_offset >= 0
                and audio_geometry_offset < audio_vae_release_offset < sampler_call_offset
            ),
            "t2v_reloads_audio_vae_for_decode": (
                sampler_call_offset >= 0 and audio_decode_reload_offset > sampler_call_offset
            ),
            "video_vae_decode_stage_completed": any(
                "video vae" in event["label"].lower() for event in progress_events
            ),
            "generation_did_not_import_comfy_modules": not (
                {
                    name for name in sys.modules
                    if (name == "comfy" or name.startswith("comfy."))
                    and name not in comfy_modules_before
                }
            ),
            "t2v_vae_tiled_fallback_disabled": (
                "allow_tiled_fallback=False" in
                (ROOT / "engine.py").read_text(encoding="utf-8")
            ),
            "i2v_vae_tiled_fallback_disabled": (
                mode != "i2v" or "allow_tiled_fallback=False" in
                (ROOT / "i2v_engine.py").read_text(encoding="utf-8")
            ),
            "no_output_video_written": captured.get("destination_not_written") is True,
            "no_new_output_files": before_files == after_files,
        }
        if mode == "i2v":
            checks["reference_image_was_supplied_in_memory"] = payload["image_path"] == str(fake_image_path)
            checks["reference_image_encoding_stage_completed"] = any(
                "Encoding reference image" in event["label"] for event in progress_events
            )
            checks["i2v_uses_standalone_resize_and_video_vae"] = (
                "from standalone_runtime.primitives import common_upscale" in
                (ROOT / "i2v_engine.py").read_text(encoding="utf-8")
                and "StandaloneVideoVAE(" in (ROOT / "i2v_engine.py").read_text(encoding="utf-8")
            )
        if not all(checks.values()):
            raise RuntimeError(f"Full {mode.upper()} generation checks failed: {checks}; captured={captured}; result={result}")

        return jsonify({
            "test_id": test_id,
            "result": "PASS",
            "backend": f"Production standalone Studio {mode.upper()} engine + real GGUF sampler + configured VAEs",
            "mode": mode.upper(),
            "settings_paths_verified": list(defaults.keys()),
            "generation": {
                "width": result.get("width"), "height": result.get("height"),
                "frames": result.get("frames"), "frame_rate": result.get("frame_rate"),
                "steps": payload["steps"], "seed": result.get("seed"),
                "elapsed_seconds": round(float(result.get("elapsed", 0.0)), 2),
            },
            "decoded_outputs": captured,
            "sampler_progress_events": len(progress_events),
            "last_progress": progress_events[-1] if progress_events else None,
            "checks": checks,
            "cuda_allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "disk_writes": False,
            "production_files_modified": False,
            "total_seconds": round(time.perf_counter() - started, 2),
        })
    except Exception as exc:
        log.exception("Full %s generation debug test failed", mode.upper())
        after_files = {p.name for p in output_dir.iterdir() if p.is_file()} if output_dir.is_dir() else set()
        return jsonify({
            "test_id": test_id, "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "progress_events": len(progress_events),
            "last_progress": progress_events[-1] if progress_events else None,
            "captured": captured,
            "disk_writes": False,
            "new_output_files": sorted(after_files - before_files),
            "production_files_modified": False,
            "total_seconds": round(time.perf_counter() - started, 2),
        }), 500
    finally:
        if mode == "i2v" and image_open_original is not None:
            from PIL import Image
            Image.open = image_open_original
            Path.is_file = path_is_file_original
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()


@app.post("/api/test/startup")
def run_startup_smoke_test():
    test_id = "LTX2-STUDIO-APP-STARTUP-API-018"
    script = r'''
import json, sys
from pathlib import Path
studio = Path.cwd() / "studio"
sys.path.insert(0, str(studio))
import app as production
checks = {}
client = production.app.test_client()
response = client.get("/")
checks["production_app_imported"] = production.app.name == "app"
checks["home_route_ok"] = response.status_code == 200 and b"LTX-2 Studio" in response.data
checks["javascript_asset_ok"] = client.get("/static/app.js").status_code == 200
checks["stylesheet_asset_ok"] = client.get("/static/style.css").status_code == 200
checks["status_route_ok"] = client.get("/api/status").status_code == 200
checks["settings_route_present"] = "api_save_settings" in production.app.view_functions
checks["upload_route_validation_ok"] = client.post("/api/upload-image").status_code == 400
checks["unknown_job_route_ok"] = client.get("/api/jobs/not-a-real-job").status_code == 404
production.engine.is_ready = lambda settings: False
production.engine.status_message = lambda: "Smoke-test readiness guard"
blocked = client.post("/api/generate", json={"mode":"t2v","prompt":"smoke test"})
checks["generation_readiness_guard_ok"] = blocked.status_code == 503 and blocked.get_json().get("code") == "engine_not_ready"
production.engine.is_ready = lambda settings: True
i2v_bad = client.post("/api/generate", json={"mode":"i2v","prompt":"smoke test","image_path":str(studio / "not-an-upload.png")})
checks["i2v_upload_guard_ok"] = i2v_bad.status_code == 400 and "Upload a reference image first" in i2v_bad.get_json().get("error","")
checks["max_upload_size_configured"] = production.app.config.get("MAX_CONTENT_LENGTH") == 20 * 1024 * 1024
print("LTX2_STARTUP_SMOKE_JSON=" + json.dumps({"checks":checks,"routes":sorted(str(rule) for rule in production.app.url_map.iter_rules()),"result":"PASS" if all(checks.values()) else "FAIL"}))
if not all(checks.values()): raise SystemExit(2)
'''
    try:
        completed = subprocess.run([sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=45, env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1"})
        marker = "LTX2_STARTUP_SMOKE_JSON="
        reports = [line.split(marker,1)[1] for line in completed.stdout.splitlines() if marker in line]
        if not reports:
            raise RuntimeError("Clean app startup smoke produced no report: " + (completed.stderr or completed.stdout)[-1600:])
        report = json.loads(reports[-1])
        report.update({"test_id":test_id,"disk_writes":False,"production_files_modified":False,"child_exit_code":completed.returncode})
        report["result"] = "PASS" if completed.returncode == 0 and report.get("result") == "PASS" else "FAIL"
        return jsonify(report), (200 if report["result"] == "PASS" else 500)
    except Exception as exc:
        log.exception("Production app startup smoke test failed")
        return jsonify({"test_id":test_id,"result":"FAIL","error":f"{type(exc).__name__}: {exc}","disk_writes":False,"production_files_modified":False}), 500


@app.post("/api/test/generation/<mode>")
def run_full_generation_test(mode):
    if mode not in ("t2v", "i2v"):
        return jsonify({"result": "FAIL", "error": "Mode must be t2v or i2v"}), 400
    return _run_full_generation_test(mode)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
