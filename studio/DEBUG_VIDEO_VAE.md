# LTX-2 Video VAE Debug Bench

The isolated debug app runs on port 5555 and does not modify the production Studio app.

## Test 004: in-memory multi-frame video + audio mux

The bench uses the verified ComfyUI reference VAE path to encode the uploaded image and decode its latent. It then validates a Studio-owned PyAV mux path:

- Repeats the decoded still frame into a 1-second, 24 fps H.264 video stream.
- Generates a synthetic 440 Hz stereo test tone and encodes it as AAC at 48 kHz.
- Muxes both streams into one MP4 entirely in memory.
- Returns the MP4 to the browser for playback; the preview should contain both video and an audible test tone.
- Reports video frame count, audio sample count/duration, codecs, dimensions, byte count, SHA-256 and mux time.
- No latent, uploaded image, JSON report or MP4 file is written to disk. The preview exists only in server memory and is replaced by the next test.
- **Copy all** copies the complete JSON report.

This is a muxing test with synthetic audio, not yet the production audio-generation pipeline.

## Run

```bash
git pull origin standalone/ltx2-studio
python studio/debug_app.py
```

Open http://127.0.0.1:5555/.

## Attribution

The VAE loader, image preprocessing and encode/decode remain a temporary ComfyUI reference adapter. Test 004 uses a Studio-owned PyAV/libx264 + AAC in-memory mux path. ComfyUI is credited for the reference VAE path.
