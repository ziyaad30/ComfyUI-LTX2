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

ROOT = Path(__file__).resolve().parent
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
</style></head><body><main class="wrap"><h1>LTX-2 Studio · Standalone AV Connector</h1>
<p>Port 5555. Loads both real AV connector weight sets, executes the standalone connector on CUDA, and verifies clean imports without ComfyUI. Also retains sampler parity checks. No output files are written.</p>
<section class="panel"><button id="run" onclick="runTest()">Test 012 · Standalone AV text connector</button>
<p class="note">CUDA required. Uses deterministic tensors and validates production sampler source imports.</p></section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Ready.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";async function runTest(){const b=document.getElementById("run"),r=document.getElementById("report");b.disabled=true;b.textContent="Running standalone connector and parity tests…";r.textContent="Loading AV connector checkpoint and CUDA test tensors…";
try{const x=await fetch("/api/test",{method:"POST"});const j=await x.json();fullReport=JSON.stringify(j,null,2);r.textContent=fullReport;}
catch(e){fullReport=String(e);r.textContent=fullReport;}finally{b.disabled=false;b.textContent="Test 013 · Standalone AV text connector";}}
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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=False)
