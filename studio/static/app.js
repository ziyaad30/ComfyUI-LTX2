const byId = (id) => document.getElementById(id);

const INPUT_STORAGE_KEY = "ltx2-studio:last-inputs:v1";
const PERSISTED_INPUTS = [
  "prompt", "steps", "duration", "fps", "frames", "width", "height", "seed",
  "comfyui_root", "gguf_path", "gemma_model_path", "connector_path",
  "video_vae_path", "audio_vae_path",
  "i2v-prompt", "i2v-strength", "i2v-steps", "i2v-duration", "i2v-fps",
  "i2v-frames", "i2v-width", "i2v-height", "i2v-seed",
];

function saveLastInputs() {
  try {
    const values = {};
    for (const id of PERSISTED_INPUTS) {
      const element = byId(id);
      if (element) values[id] = element.value;
    }
    localStorage.setItem(INPUT_STORAGE_KEY, JSON.stringify(values));
  } catch (error) {
    // Storage may be disabled or full; generation should still work.
  }
}

function restoreLastInputs() {
  try {
    const saved = JSON.parse(localStorage.getItem(INPUT_STORAGE_KEY) || "{}");
    for (const id of PERSISTED_INPUTS) {
      const element = byId(id);
      if (element && Object.prototype.hasOwnProperty.call(saved, id)) {
        element.value = saved[id];
      }
    }
    updateFrameEstimate();
    updateFrameEstimate("i2v-");
  } catch (error) {
    // Ignore invalid or unavailable browser storage.
  }
}

function updateFrameEstimate(prefix = "") {
  const duration = Number(byId(prefix + "duration").value);
  const fps = Number(byId(prefix + "fps").value);
  if (!Number.isFinite(duration) || duration <= 0 || !Number.isFinite(fps) || fps <= 0) return;
  const intervals = Math.max(1, Math.floor((duration * fps / 8) + 0.5));
  const frames = intervals * 8 + 1;
  const actualDuration = (frames - 1) / fps;
  byId(prefix + "frames").value = frames;
  byId(prefix + "duration-estimate").textContent = "Actual duration: " + actualDuration.toFixed(2) + " s · " + frames + " frames";
}

async function updateSystemMonitor() {
  try {
    const response = await fetch("/api/system", {cache: "no-store"});
    if (!response.ok) throw new Error("Telemetry unavailable");
    const data = await response.json();
    const gpu = data.gpu;
    byId("gpu-usage").textContent = gpu && gpu.available
      ? `${(gpu.used_mb / 1024).toFixed(1)} / ${(gpu.total_mb / 1024).toFixed(1)} GB`
      : "Unavailable";
    byId("ram-usage").textContent =
      `${(data.ram.used_mb / 1024).toFixed(1)} / ${(data.ram.total_mb / 1024).toFixed(1)} GB`;
    byId("cpu-usage").textContent = `${Math.round(data.cpu_percent)}%`;
    byId("gpu-usage").title = gpu && gpu.error ? gpu.error : "NVIDIA GPU memory usage";
  } catch (error) {
    byId("gpu-usage").textContent = "—";
    byId("ram-usage").textContent = "—";
    byId("cpu-usage").textContent = "—";
  }
}

function addLog(message, kind = "") {
  const entry = document.createElement("div");
  entry.className = `log-entry ${kind}`.trim();
  entry.textContent = message;
  byId("activity-log").prepend(entry);
}

function setProgress(percent, label) {
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  byId("progress-bar").style.width = `${value}%`;
  byId("progress-value").textContent = `${Math.round(value)}%`;
  if (label) byId("progress-label").textContent = label;
}

function showJobResult(result) {
  if (result && result.video_url) {
    byId("result-video").src = result.video_url;
    byId("result-video").hidden = false;
    byId("video-empty").hidden = true;
  }
}

function applyJobProgress(progress) {
  if (!progress) return;
  setProgress(progress.percent, progress.label);
  if (progress.step) byId("metric-step").textContent = progress.step;
  if (progress.block) byId("metric-block").textContent = progress.block;
  if (progress.elapsed) byId("metric-time").textContent = progress.elapsed;
}

function watchExistingJob(jobId) {
  window.activeJobId = jobId;
  byId("generate").disabled = true;
  byId("cancel").disabled = false;
  byId("job-state").textContent = "RUNNING";
  addLog("Connected to a generation already running in another browser session.");

  const poll = async () => {
    try {
      const response = await fetch(`/api/jobs/${jobId}`, {cache: "no-store"});
      if (!response.ok) throw new Error("Active generation is no longer available.");
      const job = await response.json();
      byId("job-state").textContent = job.status.toUpperCase();
      applyJobProgress(job.progress);
      if (job.status === "completed") {
        setProgress(100, "Generation complete");
        showJobResult(job.result);
        addLog("Generation completed.", "success");
        byId("generate").disabled = false;
        byId("cancel").disabled = true;
        window.clearInterval(window.activeJobPoll);
        window.activeJobPoll = null;
      } else if (job.status === "failed" || job.status === "cancelled") {
        addLog(job.error || (job.status === "cancelled" ? "Generation cancelled." : "Generation failed."), job.status === "failed" ? "error" : "muted");
        byId("generate").disabled = false;
        byId("cancel").disabled = true;
        window.clearInterval(window.activeJobPoll);
        window.activeJobPoll = null;
      }
    } catch (error) {
      addLog(error.message, "error");
      byId("generate").disabled = false;
      byId("cancel").disabled = true;
      window.clearInterval(window.activeJobPoll);
      window.activeJobPoll = null;
    }
  };

  if (window.activeJobPoll) window.clearInterval(window.activeJobPoll);
  poll();
  window.activeJobPoll = window.setInterval(poll, 1000);
}

async function loadStatus() {
  const response = await fetch("/api/status");
  const data = await response.json();
  const pill = byId("engine-status");
  pill.textContent = data.engine_ready ? "Engine ready" : "UI ready · engine pending";
  pill.className = `status-pill ${data.engine_ready ? "status-ready" : "status-idle"}`;
  byId("engine-message").textContent = data.engine_message;
  byId("generate").disabled = !data.engine_ready || Boolean(data.active_job);
  Object.entries(data.settings || {}).forEach(([key, value]) => {
    if (byId(key)) byId(key).value = value;
  });
  if (data.active_job) {
    watchExistingJob(data.active_job.id);
    byId("job-state").textContent = data.active_job.status.toUpperCase();
    applyJobProgress(data.active_job.progress);
  }
}

async function saveSettings() {
  const keys = [
    "comfyui_root", "gguf_path", "gemma_model_path",
    "connector_path", "video_vae_path", "audio_vae_path",
  ];
  const settings = Object.fromEntries(keys.map((key) => [key, byId(key).value.trim()]));
  const response = await fetch("/api/settings", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(settings),
  });
  const data = await response.json();
  byId("settings-message").textContent = data.saved ? "Paths saved locally." : "Could not save paths.";
}

async function startGeneration() {
  const payload = {
    prompt: byId("prompt").value.trim(),
    steps: Number(byId("steps").value),
    frame_rate: Number(byId("fps").value),
    duration_seconds: Number(byId("duration").value),
    width: Number(byId("width").value),
    height: Number(byId("height").value),
    frames: Number(byId("frames").value),
    seed: Number(byId("seed").value),
  };
  const response = await fetch("/api/generate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    addLog(data.error || "Generation could not start.", "error");
    return;
  }

  window.activeJobId = data.job_id;
  byId("generate").disabled = true;
  byId("cancel").disabled = false;
  byId("job-state").textContent = "QUEUED";
  setProgress(0, "Starting generation");
  addLog(`Generation queued · ${data.job_id.slice(0, 8)}`);

  const events = new EventSource(`/api/jobs/${data.job_id}/events`);
  events.onmessage = (message) => {
    const event = JSON.parse(message.data);
    if (event.type === "status") {
      byId("job-state").textContent = event.status.toUpperCase();
      addLog(`Job ${event.status}`);
    } else if (event.type === "progress") {
      setProgress(event.percent, event.label);
      if (event.step) byId("metric-step").textContent = event.step;
      if (event.block) byId("metric-block").textContent = event.block;
      if (event.elapsed) byId("metric-time").textContent = event.elapsed;
      if (event.message) addLog(event.message);
    } else if (event.type === "complete") {
      byId("job-state").textContent = "COMPLETE";
      setProgress(100, "Generation complete");
      if (event.result.video_url) {
        byId("result-video").src = event.result.video_url;
        byId("result-video").hidden = false;
        byId("video-empty").hidden = true;
      }
      if (event.result.audio_url) {
        byId("result-audio").src = event.result.audio_url;
        byId("result-audio").hidden = false;
      }
      addLog("Generation completed.", "success");
      events.close();
      byId("generate").disabled = false;
      byId("cancel").disabled = true;
    } else if (event.type === "cancelled") {
      byId("job-state").textContent = "CANCELLED";
      addLog("Generation interrupted. GPU staging memory released.", "muted");
      events.close();
      byId("generate").disabled = false;
      byId("cancel").disabled = true;
    } else if (event.type === "error") {
      byId("job-state").textContent = "FAILED";
      addLog(event.error, "error");
      events.close();
      byId("generate").disabled = false;
      byId("cancel").disabled = true;
    }
  };
  events.onerror = () => {
    events.close();
    byId("generate").disabled = false;
    byId("cancel").disabled = true;
  };
}

async function cancelGeneration() {
  const jobId = window.activeJobId;
  if (!jobId) return;
  byId("cancel").disabled = true;
  addLog("Stop requested. Waiting for the current transformer block to finish...");
  await fetch(`/api/jobs/${jobId}/cancel`, {method: "POST"});
}

byId("cancel").addEventListener("click", cancelGeneration);
byId("generate").addEventListener("click", startGeneration);
byId("save-settings").addEventListener("click", saveSettings);
byId("duration").addEventListener("input", () => {
  updateFrameEstimate();
  saveLastInputs();
});
byId("fps").addEventListener("input", () => {
  updateFrameEstimate();
  saveLastInputs();
});
for (const id of PERSISTED_INPUTS) {
  const element = byId(id);
  if (element && id !== "duration" && id !== "fps") {
    element.addEventListener("input", saveLastInputs);
    element.addEventListener("change", saveLastInputs);
  }
}
updateFrameEstimate();
loadStatus()
  .then(restoreLastInputs)
  .catch((error) => {
    restoreLastInputs();
    addLog(error.message, "error");
  });
updateSystemMonitor();
window.setInterval(updateSystemMonitor, 1000);
