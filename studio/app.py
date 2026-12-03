from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from engine import LTX2StudioEngine
from i2v_engine import LTX2StudioI2VEngine

ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = ROOT / "settings.json"
OUTPUT_DIR = ROOT / "outputs"
UPLOAD_DIR = ROOT / "uploads"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

app = Flask(__name__, template_folder="templates", static_folder="static")
engine = LTX2StudioEngine()
i2v_engine = LTX2StudioI2VEngine()
jobs: dict[str, dict[str, Any]] = {}
job_events: dict[str, Queue] = {}
job_cancel: dict[str, threading.Event] = {}
jobs_lock = threading.Lock()
system_monitor_lock = threading.Lock()
nvml_handle = None
nvml_error = None


DEFAULT_SETTINGS = {
    "comfyui_root": r"C:\Users\User\PycharmProjects\pythonProject",
    "gguf_path": r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\ltx-2-19b-distilled-Q3_K_S.gguf",
    "gemma_model_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\gemma-3-12b-it-Q3_K_S.gguf",
    "connector_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\ltx-2-19b-embeddings_connector_distill_bf16.safetensors",
    "video_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_video_vae_bf16.safetensors",
    "audio_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\LTX2_audio_vae_bf16.safetensors",
}


def load_settings() -> dict[str, Any]:
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_PATH.is_file():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                saved = {
                    key: str(value).strip()
                    for key, value in data.items()
                    if key in DEFAULT_SETTINGS and value is not None and str(value).strip()
                }
                previous_default_paths = {
                    "gemma_model_path": str(
                        Path(DEFAULT_SETTINGS["comfyui_root"])
                        / "models" / "text_encoders" / "gemma-3-12b-it-Q3_K_S.gguf"
                    ),
                    "connector_path": str(
                        Path(DEFAULT_SETTINGS["comfyui_root"])
                        / "models" / "text_encoders"
                        / "ltx-2-19b-embeddings_connector_distill_bf16.safetensors"
                    ),
                }
                for key, old_path in previous_default_paths.items():
                    if saved.get(key, "").casefold() == old_path.casefold():
                        saved[key] = DEFAULT_SETTINGS[key]
                settings.update(saved)
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def save_settings(data: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def publish(job_id: str, event: dict[str, Any]) -> None:
    with jobs_lock:
        queue = job_events.get(job_id)
    if queue is not None:
        queue.put(event)


def run_job(job_id: str, payload: dict[str, Any]) -> None:
    try:
        with jobs_lock:
            jobs[job_id]["status"] = "running"
        publish(job_id, {"type": "status", "status": "running"})
        def report_progress(data):
            with jobs_lock:
                jobs[job_id]["progress"] = data
            publish(job_id, {"type": "progress", **data})

        selected_engine = i2v_engine if payload.get("mode") == "i2v" else engine
        result = selected_engine.generate(
            payload,
            load_settings(),
            report_progress,
            job_cancel[job_id],
        )
        with jobs_lock:
            jobs[job_id].update(status="completed", result=result)
        publish(job_id, {"type": "complete", "result": result})
    except Exception as exc:
        if type(exc).__name__ == "LTX2GenerationCancelled":
            with jobs_lock:
                jobs[job_id].update(status="cancelled")
            publish(job_id, {"type": "cancelled"})
            return
        app.logger.exception("Generation job %s failed", job_id)
        message = f"{type(exc).__name__}: {exc}"
        with jobs_lock:
            jobs[job_id].update(status="failed", error=message)
        publish(job_id, {"type": "error", "error": message})
    finally:
        if payload.get("mode") == "i2v":
            image_path = Path(str(payload.get("image_path", "")).strip())
            try:
                if image_path.resolve().parent == UPLOAD_DIR.resolve():
                    image_path.unlink(missing_ok=True)
            except OSError:
                app.logger.warning("Could not remove temporary I2V upload: %s", image_path)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/system")
def api_system():
    try:
        import psutil
        memory = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=None)
    except ImportError:
        return jsonify({"error": "System monitor dependency missing. Install requirements.txt."}), 503

    gpu = {"available": False, "error": "NVIDIA telemetry unavailable"}
    global nvml_handle, nvml_error
    with system_monitor_lock:
        if nvml_handle is None and nvml_error is None:
            try:
                import pynvml
                pynvml.nvmlInit()
                nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as exc:
                nvml_error = f"{type(exc).__name__}: {exc}"

        if nvml_handle is not None:
            try:
                import pynvml
                gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle)
                gpu = {
                    "available": True,
                    "used_mb": round(gpu_memory.used / (1024 * 1024)),
                    "total_mb": round(gpu_memory.total / (1024 * 1024)),
                    "percent": round((gpu_memory.used / gpu_memory.total) * 100, 1),
                }
            except Exception as exc:
                gpu = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        elif nvml_error:
            gpu = {"available": False, "error": nvml_error}

        if not gpu["available"]:
            try:
                import torch
                if torch.cuda.is_available():
                    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                    used_bytes = total_bytes - free_bytes
                    gpu = {
                        "available": True,
                        "used_mb": round(used_bytes / (1024 * 1024)),
                        "total_mb": round(total_bytes / (1024 * 1024)),
                        "percent": round((used_bytes / total_bytes) * 100, 1),
                        "source": "CUDA",
                    }
            except Exception as exc:
                gpu = {
                    "available": False,
                    "error": f"NVML: {nvml_error}; CUDA: {type(exc).__name__}: {exc}",
                }

    return jsonify({
        "gpu": gpu,
        "ram": {
            "used_mb": round(memory.used / (1024 * 1024)),
            "total_mb": round(memory.total / (1024 * 1024)),
            "percent": round(memory.percent, 1),
        },
        "cpu_percent": round(cpu_percent, 1),
    })


@app.get("/api/status")
def api_status():
    with jobs_lock:
        active_job = next(
            (
                {
                    "id": job["id"],
                    "status": job["status"],
                    "progress": job.get("progress"),
                }
                for job in reversed(list(jobs.values()))
                if job["status"] in {"queued", "running", "cancelling"}
            ),
            None,
        )
    engine_ready = engine._ready if active_job else engine.is_ready(load_settings())
    return jsonify({
        "application": "LTX-2 Studio",
        "engine_ready": engine_ready,
        "engine_message": engine.status_message(),
        "settings": load_settings(),
        "active_job": active_job,
    })


@app.post("/api/settings")
def api_save_settings():
    payload = request.get_json(silent=True) or {}
    allowed = {
        "comfyui_root",
        "gguf_path",
        "gemma_model_path",
        "connector_path",
        "video_vae_path",
        "audio_vae_path",
    }
    settings = {key: str(payload.get(key, "")).strip() for key in allowed}
    save_settings(settings)
    return jsonify({"saved": True, "settings": settings})


@app.get("/outputs/<path:filename>")
def api_output_file(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, conditional=True)


@app.post("/api/upload-image")
def api_upload_image():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose an image to upload."}), 400
    try:
        from PIL import Image
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        image_id = uuid.uuid4().hex
        image_path = UPLOAD_DIR / (image_id + ".png")
        with Image.open(uploaded.stream) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                return jsonify({"error": "Use a PNG, JPG, or WebP image."}), 400
            source.convert("RGB").save(image_path, format="PNG", optimize=True)
        return jsonify({"image_path": str(image_path), "filename": uploaded.filename})
    except Exception as exc:
        return jsonify({"error": "Could not read image: " + type(exc).__name__ + ": " + str(exc)}), 400


@app.post("/api/generate")
def api_generate():
    with jobs_lock:
        active_job = next(
            (
                job for job in jobs.values()
                if job["status"] in {"queued", "running", "cancelling"}
            ),
            None,
        )
    if active_job is not None:
        return jsonify({
            "error": "A generation is already in progress. Wait for it to finish or stop it before starting another.",
            "code": "generation_busy",
            "active_job_id": active_job["id"],
            "status": active_job["status"],
        }), 409

    if not engine.is_ready(load_settings()):
        return jsonify({
            "error": engine.status_message(),
            "code": "engine_not_ready",
        }), 503

    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode", "t2v")).lower()
    if mode not in {"t2v", "i2v"}:
        return jsonify({"error": "Unknown generation mode."}), 400
    if mode == "i2v":
        image_path = Path(str(payload.get("image_path", "")).strip()).resolve()
        if image_path.parent != UPLOAD_DIR.resolve() or not image_path.is_file():
            return jsonify({"error": "Upload a reference image first."}), 400
    payload["mode"] = mode
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Enter a prompt first."}), 400

    job_id = uuid.uuid4().hex
    with jobs_lock:
        active_job = next(
            (
                job for job in jobs.values()
                if job["status"] in {"queued", "running", "cancelling"}
            ),
            None,
        )
        if active_job is not None:
            return jsonify({
                "error": "A generation is already in progress. Wait for it to finish or stop it before starting another.",
                "code": "generation_busy",
                "active_job_id": active_job["id"],
                "status": active_job["status"],
            }), 409

        jobs[job_id] = {"id": job_id, "status": "queued", "progress": None}
        job_events[job_id] = Queue()
        job_cancel[job_id] = threading.Event()

    worker = threading.Thread(
        target=run_job,
        args=(job_id, payload),
        daemon=True,
        name=f"ltx2-job-{job_id[:8]}",
    )
    worker.start()
    return jsonify({"job_id": job_id, "status": "queued"})


@app.post("/api/jobs/<job_id>/cancel")
def api_cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        cancel_event = job_cancel.get(job_id)
        if job is None or cancel_event is None:
            return jsonify({"error": "Unknown generation job."}), 404
        if job["status"] in {"completed", "failed", "cancelled"}:
            return jsonify({"status": job["status"], "cancelled": False})
        cancel_event.set()
        job["status"] = "cancelling"
    publish(job_id, {"type": "status", "status": "cancelling"})
    return jsonify({"status": "cancelling", "cancelled": True})


@app.get("/api/jobs/<job_id>")
def api_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Unknown generation job."}), 404
    return jsonify(job)


@app.get("/api/jobs/<job_id>/events")
def api_job_events(job_id: str):
    with jobs_lock:
        queue = job_events.get(job_id)
    if queue is None:
        return jsonify({"error": "Unknown generation job."}), 404

    def stream():
        while True:
            try:
                event = queue.get(timeout=20)
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in {"complete", "error", "cancelled"}:
                    break
            except Empty:
                yield ": keep-alive\n\n"

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, threaded=True, debug=False)
