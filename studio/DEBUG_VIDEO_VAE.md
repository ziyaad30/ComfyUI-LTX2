# LTX-2 Video VAE Debug

A minimal VAE-only test bench on port 5555. No sampler, audio, MP4 or unrelated diagnostics.

## Test 001 — ComfyUI reference

Runs the original ComfyUI VAE wrapper for image preprocessing, encode and decode. It retains the reference latent and decoded tensor in server memory only.

## Test 002 — Standalone VAE

Uses the same uploaded image and the same ComfyUI image-resize operation, but loads and runs Studio's `StandaloneVideoVAE` for both encode and decode. VAE weights stay in system RAM; only the active encoder or decoder is staged on CUDA. This avoids requiring the full VAE checkpoint to fit in the 4 GB GPU at once. When the image and dimensions match Test 001, it calculates actual elementwise latent and decoded-output differences against the retained reference tensors. Tiled fallback is disabled for this test.

Both tests report tensor shapes, dtypes, value ranges and timings, and show the decoded image. No image, latent, report or preview is written to disk. The preview and reference tensors exist only in process memory.

## Run

```bash
git pull origin standalone/ltx2-studio
python studio/debug_app.py
```

Open http://127.0.0.1:5555/. Run Test 001 first, then Test 002 with the same image and dimensions.


Test 002 selects the same LTX VAE working dtypes as ComfyUI: BF16 when CUDA supports it, otherwise FP32. It does not use FP16. Its result is marked PASS only when both latent and decoded tensor comparisons meet strict parity tolerances; otherwise it reports FAIL.
