# LTX-2 Studio

A standalone local web application for the LTX-2 inference work in this repository.

## Start

Use the same Python environment as ComfyUI.

From the repository root:

    python -m pip install -r requirements-studio.txt
    python studio/app.py

Open http://127.0.0.1:7860.

## Current milestone

This branch introduces the Flask application shell:
- local browser UI for prompt and generation settings;
- model/environment path configuration saved to `studio/settings.json`;
- background job handling and server-sent event progress transport;
- activity log and video/audio result components;
- a separate inference-engine adapter boundary.

**Generation is not wired yet.** The engine intentionally reports that it is pending rather than presenting simulated progress or pretending a video was generated. The next milestone connects the existing LTX-2 Gemma, connector, GGUF runtime and Beta-parity block-swap sampler to this application, then adds the matching VAE decode path.

The existing ComfyUI nodes and samplers are not modified by this app.
