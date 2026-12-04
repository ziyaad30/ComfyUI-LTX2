# LTX-2.3 Beta — Development Handoff

This file records the working T2V implementation and the evidence gathered so future sessions can continue without re-investigating or changing working sampler behavior.

## Scope and isolation

- Active branch: `standalone/ltx2-studio`.
- Beta entry point: `studio/beta_app.py`.
- Beta engine: `studio/beta_engine_v23.py`.
- Beta sampler: `beta_sampler_v23.py`.
- Beta-only conditioning/runtime modules live under `studio/beta_runtime` and the standalone runtime/VAE folders.
- Production `studio/app.py` and its production generation path must remain untouched.
- The beta supports the LTX-2.3 Distilled GGUF. Do not send the Dev GGUF through this sampler; Dev uses a separate 20+ step schedule.
- Read root `NOTES.md` at the start of every repository session. Do not edit it unless explicitly requested.

## T2V: working state

**User-confirmed:** T2V is restored and working after reverting the incorrect X0 update. A real 4-step, 256×256 T2V run completed successfully after the restoration.

The critical sampler contract is that the transformer returns velocity, not X0. Keep these conversions in `beta_sampler_v23.py`:

```python
video_x0 = (model_vs.float() - vv.float() * float(sigma)).to(vs.dtype).float()
audio_x0 = (as_.float() - av.float() * float(sigma)).to(as_.dtype).float()
```

Do not replace them with direct assignments such as `video_x0 = vv.float()` or `audio_x0 = av.float()`. That regression produced noise video/audio. The working formulas were restored in commit `ee306be71c1c55d28b6f1a8d25837e7796a1ebe6`; sampler blob SHA at that point was `61f0129eb69bbe718516d130c04e6bea82846adc`.

## T2V pipeline work completed

1. **Prompt conditioning**
   - Actual Gemma 49-layer hidden capture.
   - LTX-2.3 V2 feature layout is `[B,T,3840,49]`; preserve the hidden-dimension/layer ordering.
   - Separate video (4096) and audio (2048) aggregate projections.
   - Separate actual 8-layer video/audio embedding connectors and learned registers.
   - 128 learned registers per modality are expanded to 1024 tokens.
   - Combined AV context handed to the sampler is `[1,1024,6144]`, with boolean attention mask `[1,1024]`.

2. **Transformer and sampler**
   - Actual 48-block LTX-2.3 AV transformer is streamed from GGUF with CUDA block swapping.
   - Video/audio contexts are already V2-projected and connector-processed; do not add the old V1 caption projection.
   - Distilled sigma curve is defined in `beta_sampler_v23.py`.
   - The beta UI/backend currently accepts 1–50 steps. The default distilled schedule has 8 intervals. Do not casually change the sigma curve or velocity-to-X0 conversion.
   - Working-set trimming and reusable CUDA staging pool are in place for constrained Windows RAM/VRAM.

3. **VAEs and output**
   - Standalone video and audio VAE implementations are used by beta.
   - Video and audio decode sequentially on CUDA; CPU inference fallback is disabled.
   - Beta output is written under `studio/beta_outputs`.

## Diagnostic evidence (synthetic latent geometry)

These diagnostics passed with actual model components, but tiny synthetic latent shapes. They validate execution and finite outputs, not visual/audio quality:

- `LTX23-BETA-REAL-CONDITIONING-REGISTERS-001`: actual Gemma capture, V2 projections/connectors, learned registers.
- `LTX23-BETA-CUDA-CONDITIONING-HANDOFF-001`: exact beta conditioning function returns finite CUDA AV context and attention mask.
- `LTX23-BETA-CUDA-48BLOCK-SAMPLER-SMOKE-001`: all 48 transformer blocks execute.
- `LTX23-BETA-CUDA-8STEP-SAMPLER-001`: 8 distilled steps, 384 transformer block executions, 8 AV latent updates.
- `LTX23-BETA-VAE-ROUNDTRIP-001`: actual video/audio VAE encode/decode roundtrips.
- `LTX23-BETA-CUDA-8STEP-VAE-DECODE-001`: actual prompt conditioning, all 384 block executions, and both VAE decoders complete; peak CUDA allocation about 2.04 GB, runtime 376.51 seconds.

The synthetic end-to-end decode used a 64×64 single video frame and a short audio latent. These diagnostics do **not** prove normal-resolution quality, prompt adherence, temporal coherence, or AV sync.

## Dedicated I2V engine split

- Added `studio/beta_i2v_engine_v23.py` with `LTX23BetaI2VEngine`, separate from the user-confirmed T2V engine.
- `studio/beta_app.py` now routes T2V jobs to `LTX23BetaEngine` and I2V jobs to `LTX23BetaI2VEngine`.
- The shared engine exposes an engine-specific `causal_temporal_positioning` setting. T2V remains `False`; the dedicated I2V engine sets it to `True`.
- This enables the official causal first-frame RoPE coordinate correction: the causal VAE's first latent frame represents one pixel-time frame, while later latent positions use the normal temporal stride. The official LTX core describes this as compensating for the first frame's unit temporal scale (see Lightricks/LTX-2 `patchifiers.py`, `get_pixel_coords(..., causal_fix=True)`).
- The I2V noise-mask path and X0/Euler math are unchanged by this split. The T2V engine and its setting are not changed.
- This is a source-level correction, not an end-to-end I2V quality pass. User must run a real I2V generation to validate output.

## I2V status — not yet validated

I2V is still under investigation. Do not describe it as working until the user completes a real image-to-video generation and confirms the result.

The intended path is:
- Upload image through beta UI.
- EXIF-correct, RGB-convert, center-crop and bilinear-resize to requested dimensions.
- Encode the reference image with the standalone video VAE into one latent frame.
- Create a video latent with the reference latent in temporal position zero and a noise mask where the first latent frame is `1 - strength`; later latent frames are fully denoised from noise.
- In the sampler, blend the clean reference latent into the transformer input at every sigma wherever the denoise mask is zero. These reference tokens are assigned timestep zero; they must not be re-noised while remaining at timestep zero.
- Convert the model velocity to X0 using that model input, then blend the clean reference latent back into X0 before the Euler update.
- This matches the known-working LTX-2 I2V sampler behavior. The previous beta-only change incorrectly fed a noised reference latent at timestep zero and is reverted.

Important recent I2V loader correction:
- A prior patch made `_load_video_vae` static while its body still used `self._core`, causing `NameError: self is not defined`.
- Corrected by making both `_load_video_vae` and `_prepare_i2v_video_latent` instance methods and calling `self._load_video_vae(...)`.
- Commit: `853f5340e1a1bd25942d9552332a141b7ab5d091`.
- This fixes the loader binding error only; it is not proof of I2V correctness or quality.
- The earlier attempt to re-noise the preserved reference at each sigma was incorrect for this sampler: those tokens are assigned timestep zero. It has been reverted to the clean-reference input behavior used by the working LTX-2 I2V engine.
- This I2V-only branch runs only when `noise_mask` is present; the confirmed T2V path (no mask) is unchanged.
- Clean-reference sampler correction commit: `034c8bc7d8756d4576d13619f584f7bc102fc3a8` (follow-up cleanup: `e18bf152942f56b542b9d3fe3372e8acfe5b6dab`).

## Rules for future changes

- Keep T2V sampler math unchanged unless a reproducible T2V failure and source-level evidence justify a correction.
- Test I2V independently; do not regress the user-confirmed T2V path.
- Compare I2V preprocessing, latent/mask semantics, per-token timestep handling, and final reference-frame preservation against the official LTX implementation before changing sampler behavior.
- Never claim an end-to-end test passed unless it was actually run. Clearly distinguish static inspection, synthetic diagnostics, and user-confirmed generation.
- No intermediate latent/tensor files on disk unless explicitly requested.
- Keep diagnostics compact and include a Copy all control where a UI report is involved.
- After every code change, commit/push and verify the exact remote content.
