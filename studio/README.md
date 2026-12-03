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

The production app remains untouched. To run the isolated reference encoder on port 5555:

    python studio/debug_app.py

Open http://127.0.0.1:5555. See [DEBUG_VIDEO_VAE.md](DEBUG_VIDEO_VAE.md) for the reference capture and attribution details. This first step records ComfyUI's current latent output so a Studio-owned encoder can be compared against it.
