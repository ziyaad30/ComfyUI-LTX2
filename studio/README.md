# LTX-2 Studio

A standalone local web application using the existing Beta-parity LTX-2 AV block-swap sampler.

## Start

Use the same Python environment as ComfyUI.

From the repository root:

    python -m pip install -r requirements-studio.txt
    python studio/app.py

Open http://127.0.0.1:7860.

## Generation pipeline

Studio validates the configured files and CUDA environment before enabling Generate. On the first generation it:

1. Memory-maps and validates the LTX-2 GGUF checkpoint.
2. Loads the installed custom llama-cpp-python Gemma capture binding.
3. Runs Gemma feature extraction and the separate video/audio AV connectors.
4. Builds the existing Beta AV conditioning format.
5. Creates separate video and audio latent templates using the LTX-2 geometry.
6. Runs the existing 48-block Beta-parity block-swap sampler, with cooperative Stop checks and live block progress.
7. Decodes audio and video separately through their configured VAE checkpoints.
8. Saves an MP4 preview and a WAV audio track in \`studio/outputs\`.

The sampler's AV math and the existing ComfyUI nodes are not modified by the Studio engine. It uses the same existing GGUF streaming and CUDA-only execution path. No CPU inference fallback or pinned-memory staging is added.

## Notes

- Video dimensions must be divisible by 32.
- Frame count must follow the LTX-2 temporal pattern: 1, 9, 17, 25, 33, 41, 49, etc.
- The first generation loads model components and may take longer than subsequent generations.
- Stop is cooperative at transformer-block boundaries. A VAE decode already in progress must finish before cancellation can complete.


## Experimental Video VAE debug bench

The production app remains untouched. To run the isolated debug bench on port 5555:

    python studio/debug_app.py

Open http://127.0.0.1:5555. Test 006 independently inspects the configured VAE checkpoint's safetensors metadata without importing ComfyUI or loading its weights. Test 007 maps the architecture from the embedded VAE config and tensor shapes. Test 008 inventories every tensor name, shape, dtype and inferred layer kind. Both remain metadata-only: no weight loading and no ComfyUI imports. Test 005 remains the temporary ComfyUI reference encode and MP4 round-trip. No intermediate files are written.


### Test 009 — ComfyUI LTX-2 VAE config parity

Checks the checkpoint's embedded VAE config. ComfyUI's loader passes this metadata config into VideoVAE(version=2, config=vae_config), overriding defaults; the upstream v2 default for timestep_conditioning is True, while this checkpoint explicitly sets it to False. The audit reports that distinction.

Reference implementation: [ComfyUI causal_video_autoencoder.py](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/lightricks/vae/causal_video_autoencoder.py). The architecture and configuration are being independently implemented in Studio; ComfyUI is credited as the reference.

### Test 010 — Standalone video VAE model parity

The standalone PyTorch VAE implementation is ported into studio/standalone_video_vae/ with no ComfyUI runtime imports. It retains the LTX-2 module graph and uses the checkpoint's embedded config. Test 010 constructs the real model on PyTorch's meta device and compares every state-dict key and shape against the checkpoint without loading weights or allocating the 1.22B parameters. This is the first executable architecture parity check before implementing streamed CUDA weight loading and encode/decode.

The port is derived from ComfyUI and carries its GPL-3.0 license and attribution in the package directory. ComfyUI runtime memory-management calls have been replaced with PyTorch/CUDA equivalents. The production app remains untouched.

Test 010 explicitly recognizes three legacy checkpoint-only statistics buffers (`per_channel_statistics.channel`, `mean-of-stds`, and `mean-of-stds_over_std-of-means`). They are not used by the current VAE normalize/un-normalize path and are not registered by the current ComfyUI processor. The test verifies each present legacy buffer has shape `[128]`, then compares all active model tensors strictly. These are reported as ignored legacy statistics, not silently treated as model parameters.

### Test 011 — Standalone CUDA VAE weight load and decode

Loads all active checkpoint tensors directly into the standalone PyTorch VAE on CUDA and runs a minimal 1×128×1×2×2 latent decode. The GTX 1650 uses FP16 compute because Turing does not provide native BF16 arithmetic; source checkpoint tensors remain BF16 and are converted during transfer. A 512 MiB free-VRAM reserve is required before allocation. The test has no CPU fallback, writes no intermediate files, and reports tensor reads, output shape/finite status, and CUDA memory use. If the VRAM preflight fails, it exits before allocating the model.

## Standalone video VAE in the production app

The production T2V video decode and I2V reference-image encode/final decode now
use `studio/standalone_video_vae/runtime.py`, not `comfy.sd.VAE`. It reads the
same checkpoint config and active weights, loads them onto CUDA as FP16 for
GTX 1650 compatibility, and returns Comfy-compatible video tensor layouts and
[0,1] pixels. CUDA inference is mandatory; there is no CPU fallback. Weighted
spatiotemporal overlap tiling keeps large video frames from requiring one
untiled activation allocation. The ComfyUI-derived VAE architecture and tiling
routine are credited in `standalone_video_vae/NOTICE.md` and distributed under
GPL-3.0-or-later.

Audio VAE loading/decoding, the sampler, image resizing, and the existing video
writer are unchanged in this step. The production Flask routes in `app.py`
remain unchanged; its existing engine calls now route video VAE work through
the standalone implementation.
