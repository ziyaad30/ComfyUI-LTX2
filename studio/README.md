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

The block-swap sampler now supports cooperative cancellation at transformer-block boundaries, and the web UI has a Stop button and real sampler progress transport. The full standalone generation pipeline and VAE decode are still being integrated; the UI does not simulate a successful generation.

The existing ComfyUI nodes and samplers are not modified by this app.
