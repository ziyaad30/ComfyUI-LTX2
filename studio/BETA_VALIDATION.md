# LTX-2.3 Studio Beta — validation handoff

## Scope

This is the isolated LTX-2.3 beta application. Production `studio/app.py`, production runtime imports, and production generation paths are not modified.

The beta engine connects:
1. Actual Gemma 49-layer capture and LTX-2.3 V2 feature ordering `[B,T,3840,49]`.
2. Separate video/audio aggregate projections on CUDA.
3. The two actual 8-layer AV embedding connectors and their learned registers from the LTX-2.3 GGUF.
4. The actual 48-block LTX-2.3 AV transformer with CUDA block swapping.
5. The separate video and audio VAE decoders, followed by the beta MP4 output path.

## Completed local diagnostics

| Test ID | Result | What it established |
|---|---|---|
| `LTX23-BETA-REAL-CONDITIONING-REGISTERS-001` | PASS | Actual Gemma capture, V2 feature layout, separate projections/connectors, 128 learned registers per modality expanded to 1024 tokens. |
| `LTX23-BETA-CUDA-CONDITIONING-HANDOFF-001` | PASS | Exact beta conditioning function returns finite CUDA AV context `[1,1024,6144]` and CUDA attention mask; no CPU inference fallback. |
| `LTX23-BETA-CUDA-48BLOCK-SAMPLER-SMOKE-001` | PASS | All 48 actual transformer blocks execute and validate in the CUDA sampler. |
| `LTX23-BETA-CUDA-8STEP-SAMPLER-001` | PASS | Complete 8-step distilled schedule; 384 transformer block executions and eight AV latent updates. |
| `LTX23-BETA-VAE-ROUNDTRIP-001` | PASS | Actual video and audio VAE encode/decode paths return finite outputs with expected shapes. |
| `LTX23-BETA-CUDA-8STEP-VAE-DECODE-001` | PASS | Real prompt conditioning, all 384 block executions, and both actual VAE decoders complete in one end-to-end diagnostic. |

The final end-to-end diagnostic used tiny synthetic latents: video latent `[1,128,1,2,2]` decoded to one 64x64 frame; audio latent `[1,8,1,16]` decoded to 480 samples at 48 kHz. Peak CUDA allocation was about 2.04 GB and runtime was 376.51 seconds.

## What these tests do not establish

- They do not establish visual or audio quality, prompt adherence, temporal coherence, or AV synchronization.
- They do not constitute a normal-duration, normal-resolution video generation.
- They do not validate the LTX-2.3 Dev GGUF schedule.

## Model variant and step policy

This beta sampler uses the distilled-1.1 sigma curve. The beta UI and backend therefore accept **4–8 steps only** and are intended for the **LTX-2.3 Distilled GGUF**. The Dev GGUF requires its separate 20+ step schedule and must not be run through this distilled sampler.

## Run the beta application

From the `studio` directory, run:

```bash
python beta_app.py
```

Open `http://127.0.0.1:7861`, verify the five model paths under Configuration, enter a prompt, keep the initial run conservative (for example 64x64 or 256x256, 9 frames, exactly 8 steps), then click Generate. The actual generation writes its MP4 under `studio/beta_outputs`; the earlier diagnostics did not write files.

The first beta_app generation is the first real prompt-to-video quality test. Start small; only increase resolution, frame count, and steps after observing VRAM use and output quality.
