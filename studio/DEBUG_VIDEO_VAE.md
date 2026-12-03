# Video VAE Debug Bench

Run from the repository root, using the same Python environment as the Studio app:

    python studio/debug_app.py

Open http://127.0.0.1:5555.

## Isolation

- Does not import \`studio/app.py\`, \`engine.py\`, or \`i2v_engine.py\`.
- Uses its own Flask app and listens only on 127.0.0.1:5555.
- Does not change production routes, imports, settings, sampler, or generation code.
- Reads the existing \`studio/settings.json\` when present, so the configured ComfyUI root and LTX-2 video VAE checkpoint are reused.

## Test 002: Video VAE encode + decode

The current \`debug_video_vae.py\` is deliberately a **reference adapter**, not yet the independent replacement. It calls ComfyUI's VAE loader, image upscaler and VAE encode to capture a measured baseline:

- source and resized pixel dimensions;
- VAE implementation class and dtype;
- latent shape, dtype, min/max/mean/std;
- downscale formula and scale/shift metadata;
- encode and decode times, decoded video tensor shape/dtype/range, and CUDA allocation before/after;
- a downloadable CPU latent tensor under \`studio/debug_outputs\`.

This baseline validates the complete video VAE round-trip. The next component after this is the video output writer. Do not remove or modify the production ComfyUI path until that comparison passes.

## Attribution

The temporary reference path uses ComfyUI's VAE loading, image-upscaling and model-management APIs. Credit: [ComfyUI](https://github.com/comfyanonymous/ComfyUI), licensed under GPL-3.0. No ComfyUI source implementation has been copied into this debug bench; the code calls the installed APIs for reference measurements.
