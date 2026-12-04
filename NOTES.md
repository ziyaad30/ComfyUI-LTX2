# Working Notes — LTX-2 Studio

These notes are persistent operating instructions for every future ChatGPT session working in this repository. Read this file at the start of each session before making changes.

## Communication and test-output rules

- **Keep all outputs short and pasteable.** The user cannot reliably paste long outputs into chat and cannot upload files as a workaround.
- Never ask the user to paste full logs, full tracebacks, complete tensor inventories, model metadata dumps, or large JSON documents.
- Ask for only the compact test report or the specific few lines needed to diagnose a failure.
- Debug reports should be concise JSON with a stable `test_id`, `result`, key checks, `total_seconds`, `disk_writes`, and `production_files_modified`.
- Include a **Copy all** control in the debug UI so the user can copy the complete compact report with one click.
- Catch/report errors compactly. Do not flood the console or browser with tracebacks unless the user explicitly requests them.
- Do not create extra debug scripts or ask the user to upload files. Extend the existing debug harness unless there is a clear technical reason not to.
- Do not save intermediate latent/tensor artifacts to disk unless explicitly requested. Prefer in-memory tests.

## Git workflow — mandatory

- **Push every completed change to the active GitHub working branch. Do not wait for the user to confirm.**
- **AI assistant responsibility:** the AI assistant must implement, commit, push, and verify every requested completed fix/change automatically. Never pause for confirmation or ask the user whether to push.
- Do not stop after proposing a change, showing a diff, or giving instructions. Implement it, commit/push it, and verify the pushed file/commit in GitHub.
- Never ask "Should I push?" or wait for permission to push routine requested project changes.
- Before editing, fetch the current branch file and use its current blob SHA. Preserve unrelated user changes.
- After each logical change: commit to the active branch, fetch the file again (or otherwise verify the exact committed content), and report the commit SHA.
- If a tool/API failure prevents a push, state plainly that it was not pushed and what blocked it. Never claim a push succeeded without verification.
- Give the user only the concise pull command and the exact test to run when they need to validate locally.
- Do not batch unrelated changes or leave completed safe changes uncommitted.

## Scope and production safety

- Current working repository: `ziyaad30/ComfyUI-LTX2`.
- Current working branch: `standalone/ltx2-studio`.
- Keep diagnostic and experimental work isolated to `studio/debug_app.py` and dedicated debug modules unless the user explicitly authorizes production changes.
- Do not modify production `app.py`, the production engine, Gemma encoder, connectors, sampler, VAE, model management, or Save Video path as part of diagnostics.
- Preserve the working production pipeline. Make the smallest change that proves the next technical point.
- Inspect the actual current repository source before making claims or edits; do not guess from filenames, prior assumptions, or partial snippets.
- Do not replace a working model/checkpoint or existing implementation unless the user explicitly asks.

## LTX-2.3 technical context

- The working Gemma path already produces 49 hidden-layer outputs. Its concatenated width is `49 × 3840 = 188160`.
- The LTX-2.3 V2 aggregate projection checkpoint inspected by the debug app reports `model_version=2.3.0` and exactly four BF16 tensors:
  - `text_embedding_projection.video_aggregate_embed.weight`: `[4096, 188160]`
  - `text_embedding_projection.video_aggregate_embed.bias`: `[4096]`
  - `text_embedding_projection.audio_aggregate_embed.weight`: `[2048, 188160]`
  - `text_embedding_projection.audio_aggregate_embed.bias`: `[2048]`
- This four-tensor file is the V2 aggregate-projection checkpoint. It is **not** the separate video/audio 1D embedding-connector weights.
- Official LTX implementation separates V2 feature extraction from the video/audio embedding connectors. V2 feature extraction performs per-token RMS normalization across the hidden dimension, concatenates the 49 layers, rescales separately for output widths 4096 and 2048, then applies independent video/audio linear projections.
- The separate connectors are transformer-based 1D modules. Their weights/configuration must be identified from the actual relevant checkpoint before implementing or loading them. Do not infer their dimensions or pretend the four projection tensors are sufficient for the full conditioning pipeline.
- Preserve the existing V1 path and production behavior. Do not reuse the old V1 connector implementation for V2 without source/state-dict parity evidence.
- Do not require a `config` metadata field merely to recognize the V2 projection file; its observed metadata includes `model_version=2.3.0` and `license`.

## Confirmed LTX-2.3 Beta T2V / I2V sampler formulas

These are user-confirmed working behavior and must be preserved across repository sessions. Both T2V and I2V have been confirmed generating video and audio at 4 sampling steps. Do not hard-code or cap the step count.

The transformer predicts velocity, not X0.

### T2V (no reference mask)

The model input is the current noisy video latent `vs`:

```python
video_x0 = (vs.float() - vv.float() * float(sigma)).to(vs.dtype).float()
audio_x0 = (as_.float() - av.float() * float(sigma)).to(as_.dtype).float()
```

### I2V (reference-image mask active)

Preserved reference tokens stay clean at timestep zero. `video_mask == 1` means denoise the token; `video_mask == 0` means preserve the reference token. Build the actual model input by blending the noisy latent with the clean reference latent. Calculate video X0 from that exact blended model input, then blend the clean reference back into X0 before the Euler update. Audio uses the same conversion as T2V:

```python
preserve = 1.0 - video_mask
model_vs = vs.float() * video_mask + image_latent.float() * preserve

video_x0 = (model_vs.float() - vv.float() * float(sigma)).to(vs.dtype).float()
video_x0 = video_x0 * video_mask + image_latent.float() * (1.0 - video_mask)

audio_x0 = (as_.float() - av.float() * float(sigma)).to(as_.dtype).float()
```

Do not substitute raw `vs` for `model_vs` in the I2V video X0 conversion. Do not noise preserved reference tokens while their model timestep is zero. Do not remove the post-X0 reference blend. Do not assign model velocity outputs directly to X0. Keep I2V reference-mask handling isolated from the T2V no-mask path.

## Current debug status

- Existing debug UI: `studio/debug_app.py`, served locally at `127.0.0.1:5555`.
- Default projection checkpoint path in the UI:
  `C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors`.
- The V2 projection-schema test passed:
  - `test_id`: `LTX23-CONNECTOR-INVENTORY-001`
  - `model_version`: `2.3.0`
  - `tensor_count`: 4
  - all four expected shapes and BF16 dtypes validated
  - `connector_related_tensor_count`: 0
  - no disk writes and no production files modified
- Next technical investigation: inspect the actual LTX-2.3 distilled GGUF header/checkpoint for separate video/audio connector weights and determine their exact tensor names/shapes. Keep the report compact; do not print full key lists.
- The previous route mismatch (browser requested `/api/test/projection-schema` while Flask exposed another route) was fixed. Keep frontend and backend route names synchronized and handle non-JSON HTTP responses without dumping HTML pages.

## Session handoff checklist

1. Read this file first.
2. Confirm the active branch and fetch the current target file before editing.
3. Keep the user's existing working pipeline untouched unless explicitly asked.
4. Make the smallest useful change and add/maintain a compact test with a Copy all button.
5. Push the completed change immediately—no confirmation pause.
6. Verify the pushed commit and file content.
7. Reply with a short summary, commit SHA, and concise local pull/test instructions if needed.
