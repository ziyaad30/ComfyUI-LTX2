# LTX-2 Video VAE Debug Bench

The isolated debug app runs on port 5555 and does not modify the production Studio app.

## Test 003: in-memory MP4 video writer

The bench uses the verified ComfyUI reference VAE path to encode the uploaded image and decode its latent to RGB frames. It then tests a Studio-owned PyAV/libx264 MP4 writer.

- H.264 video at 24 fps in an MP4 container.
- Decoded frames are encoded directly from memory.
- The MP4 is returned to the browser for preview.
- The report includes frame count, dimensions, byte count, SHA-256 and mux time.
- No latent, uploaded image, JSON report or MP4 file is written to disk. The preview exists only in server memory and is replaced by the next test.
- **Copy all** copies the complete JSON report.

## Run

```bash
git pull origin standalone/ltx2-studio
python studio/debug_app.py
```

Open http://127.0.0.1:5555/.

## Attribution

The VAE loader, image preprocessing and encode/decode remain a temporary ComfyUI reference adapter. Test 003 replaces only video muxing with a Studio-owned PyAV/libx264 in-memory writer. ComfyUI is credited for the reference VAE path.