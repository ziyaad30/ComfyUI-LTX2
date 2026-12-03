const byId = (id) => document.getElementById(id);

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

async function loadStatus() {
  const response = await fetch("/api/status");
  const data = await response.json();
  const pill = byId("engine-status");
  pill.textContent = data.engine_ready ? "Engine ready" : "UI ready · engine pending";
  pill.className = `status-pill ${data.engine_ready ? "status-ready" : "status-idle"}`;
  byId("engine-message").textContent = data.engine_message;
  byId("generate").disabled = !data.engine_ready;
  Object.entries(data.settings || {}).forEach(([key, value]) => {
    if (byId(key)) byId(key).value = value;
  });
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
loadStatus().catch((error) => addLog(error.message, "error"));
