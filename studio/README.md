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

Compares the checkpoint's embedded VAE config against ComfyUI's LTX-2 VAE v2 definition (VideoVAE.get_default_config(version=2)) without importing ComfyUI or reading tensor weights. This is the source-of-truth config audit before implementing the standalone VAE.

Reference implementation: [ComfyUI causal_video_autoencoder.py](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/lightricks/vae/causal_video_autoencoder.py). The architecture and configuration are being independently implemented in Studio; ComfyUI is credited as the reference.
