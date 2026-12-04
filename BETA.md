# LTX-2.3 Beta — Known-Good Handoff

This document records only the current implementation and behavior that have been confirmed to work. It is the handoff reference for future Beta development.

> # IMPORTANT — Mandatory model-loading order for refinement/upscaler work
>
> This is an explicit user requirement. **Do not change the order or load these heavyweight stages concurrently.**
>
> 1. **Gemma first:** load Gemma, encode the prompt, complete conditioning/projection work, then release Gemma and its model resources. Keep only the resulting conditioning tensors (move them to CPU while the VAE stage runs).
> 2. **VAE second:** load the video VAE, encode the pre-generated video, perform the spatial latent upscaler operation, then release the VAE and its GPU resources. Load/use the audio VAE only for the required audio-latent preparation, without keeping the video VAE resident.
> 3. **Sampler third and last:** only after Gemma and VAE processing/resources have been released, load the distilled GGUF/runtime and run sampler refinement. Move the saved conditioning to CUDA when needed by the sampler.
> 4. **Final decode:** after sampling is complete and the sampler resources have been released, reload the video VAE to decode the refined latent and write the output video.
>
> **Resource rule:** do not keep Gemma, video VAE, and sampler resident together. Avoid overlapping heavyweight model loads that cause Windows RAM pressure and SSD paging/thrashing. Do not assume that memory-mapping alone makes concurrent residency acceptable.
>
> **Architecture rule:** use the existing standalone debug_app.py loading/runtime pattern and the repository's standalone Beta runtime components. Do not route this work through ComfyUI, import ComfyUI node registration/root __init__.py, or introduce a parallel ad-hoc model loader. Keep the working Beta T2V/I2V generation paths unchanged.
>
> This sequence is mandatory for any future refinement implementation or Beta refinement tab unless the user explicitly changes the requirement.
>
## Confirmed working generation

### Text-to-video (T2V)

<badge>USER-CONFIRMED WORKING</badge>

- A real T2V generation completed successfully at **256×256, 4 sampling steps**.
- The prompt used for the recovery test was: "A woman with blonde hair tied in a bun looks at the camera".
- The working result was restored after correcting the sampler's velocity-to-X0 handling.
- The transformer predicts velocity, not X0. Preserve the following sampler math in `beta_sampler_v23.py`.

**T2V — no reference-image mask:** the model input is the current noisy video latent `vs`, so convert predicted video/audio velocities to X0 as follows:

```python
video_x0 = (vs.float() - vv.float() * float(sigma)).to(vs.dtype).float()
audio_x0 = (as_.float() - av.float() * float(sigma)).to(as_.dtype).float()
```

**I2V — reference-image mask active:** preserved reference tokens stay clean at timestep zero. First blend the clean reference latent into the current noisy video latent to form the actual model input. Convert the predicted video velocity to X0 using that blended model input, then restore the clean reference tokens in X0 before the Euler update. Audio uses the same velocity-to-X0 conversion as T2V:

```python
preserve = 1.0 - video_mask
model_vs = vs.float() * video_mask + image_latent.float() * preserve

video_x0 = (model_vs.float() - vv.float() * float(sigma)).to(vs.dtype).float()
video_x0 = video_x0 * video_mask + image_latent.float() * (1.0 - video_mask)

audio_x0 = (as_.float() - av.float() * float(sigma)).to(as_.dtype).float()
```

Here, `video_mask == 1` denotes tokens being denoised and `video_mask == 0` denotes preserved reference tokens. Do not noise the preserved reference tokens while their model timestep is zero. The I2V video X0 formula deliberately uses `model_vs` (the exact blended input passed to the model), not raw `vs`; the second blend guarantees the preserved region remains the original clean reference latent.

- Never replace velocity-to-X0 conversion with direct assignment from model velocity outputs. That earlier regression produced noisy video and audio.
- Keep the I2V clean-reference blending and audio conversion exactly as documented; do not collapse the I2V path into the T2V video formula.
- The T2V engine uses `causal_temporal_positioning = False`.

### Image-to-video (I2V)

<badge>USER-CONFIRMED WORKING</badge>

- A real I2V generation has now been confirmed by the user to produce **working video and audio**.
- The confirming test used **1.00 second / 25 frames** at **256×256 and 4 sampling steps**.
- A preceding 9-frame test looked better than the earlier broken output, but its audio sounded poor. The subsequent 25-frame test is the one confirmed as working for both video and audio.
- I2V is routed through its own engine, `studio/beta_i2v_engine_v23.py`, which subclasses the shared Beta engine and sets `causal_temporal_positioning = True`.
- The I2V engine rejects non-I2V jobs. The Beta app routes T2V jobs to `LTX23BetaEngine` and I2V jobs to `LTX23BetaI2VEngine`.
- The I2V path encodes the uploaded reference image with the video VAE and supplies a video noise mask to the sampler.
- For preserved reference tokens, keep the reference latent clean at timestep zero. The sampler blends the clean reference into the model input, converts the model velocity to X0 using that model input, and blends the clean reference back into X0 before the Euler update.
- The dedicated I2V engine enables the causal first-frame temporal RoPE positioning correction. T2V remains on its separate, previously confirmed setting.

## Shared Beta generation implementation

- Entry point: `studio/beta_app.py`.
- T2V engine: `studio/beta_engine_v23.py`.
- I2V engine: `studio/beta_i2v_engine_v23.py`.
- Sampler: `beta_sampler_v23.py`.
- Beta-only conditioning/runtime modules are under `studio/beta_runtime` and the standalone runtime/VAE folders.
- The Beta uses LTX-2.3 V2 prompt conditioning: Gemma 49-layer features, separate video/audio aggregate projections and embedding connectors, and a combined AV context with video width 4096 and audio width 2048.
- The streamed transformer executes 48 blocks per denoising step.
- Video and audio are sampled together and decoded with their separate VAEs. The output writer combines the generated video and audio into the MP4.
- The current Beta checkpoint validation accepts the LTX-2.3 **Distilled GGUF** only. Do not use the Dev GGUF with this sampler; Dev requires a different sampling schedule.
- Both user-confirmed T2V and I2V runs used **4 sampling steps**. Sampling steps must remain user-configurable: do not hard-code a fixed step count or impose an arbitrary upper limit. The UI default is 8, but the user can choose the count. The sampler interpolates the distilled checkpoint sigma curve to the requested positive integer step count; its native schedule contains 8 intervals.
- CUDA is required. CPU inference fallback is disabled.

## Keep these working paths stable

- Do not hard-code or cap the sampling-step count. Both confirmed T2V and I2V generations completed at 4 steps. Keep the count user-configurable and interpolate the checkpoint sigma curve for the selected positive integer.
- Do not change the T2V velocity-to-X0 formulas or T2V temporal-positioning setting without a reproducible failure and source-level evidence.
- Do not change I2V reference-mask semantics, clean-reference handling, or I2V causal temporal positioning without a reproducible failure and source-level evidence.
- Make future I2V changes in the I2V-specific path wherever possible. Avoid changing shared behavior that could affect T2V.
- Treat the confirmed T2V and I2V implementations as frozen baselines while developing other features.
- Future spatial-upscaler work must be isolated from both generation engines and must use pre-generated video as its test input. Do not use T2V or I2V generation as an upscaler test.
- Never claim a real generation test passed unless it was actually run and confirmed. Clearly distinguish user-confirmed generation from synthetic diagnostics or static code inspection.

## Repository and runtime boundaries

- Active branch: `standalone/ltx2-studio`.
- Run Beta from the `studio` directory with `python beta_app.py`.
- Beta UI: `http://127.0.0.1:7861`.
- Keep all Beta development isolated from production.
- **Do not modify production `studio/app.py`, its imports, or production generation/runtime behavior.**
- Read root `NOTES.md` at the start of every repository session. Do not edit it unless explicitly requested.
- Do not save intermediate latent/tensor files unless explicitly requested.
- Keep debug output compact. Debug UI reports should include a Copy all control.

## Current known-good source revisions

These are the source revisions inspected when this handoff was written:

| File | Blob SHA |
|---|---|
| `studio/beta_app.py` | `8cf29f773b18b07897866ef438c4650967459b0f` |
| `studio/beta_engine_v23.py` | `c38d5147fe51c35a59cf4f31291235ad505c4e2e` |
| `studio/beta_i2v_engine_v23.py` | `0c5e4e86ec3c718bfa3c1db6b087be6cda41069f` |
| `beta_sampler_v23.py` | `28910300e6918d36622685486ea3f2332701682e` |

These hashes identify the inspected files, not a claim that every possible resolution, duration, prompt, or step count has been tested.


## Isolated Gemma conditioning cache test

- Experimental branch: `experiment/gemma-conditioning-cache`.
- The copied app uses a bounded, process-local cache of completed LTX-2.3 AV prompt conditioning.
- Cache identity includes the exact prompt, Gemma GGUF, aggregate-projection checkpoint, LTX-2.3 GGUF (resolved path, file size, and modification timestamp), and Gemma GPU-layer setting.
- A cache hit reuses the completed video/audio connector output. It skips Gemma feature capture, aggregate projection, and both connector passes.
- Cached tensors are retained in CPU RAM and transferred to CUDA when reused. The cache is limited to four entries and 256 MiB; least-recently-used entries are evicted.
- T2V and I2V share the same cache because prompt conditioning is independent of generation mode, image, seed, dimensions, and sampling steps.
- Cache contents are never written to disk. Restarting `gemma_cache_app.py` clears the cache; the first use of a prompt after restart recomputes conditioning.
- `/api/status` reports entry count, RAM use, hits, misses, and the restart behavior. Generation progress explicitly reports when cached conditioning is reused.
- This cache is isolated to the copied app/runtime. It does not modify the working Beta app or production files.
