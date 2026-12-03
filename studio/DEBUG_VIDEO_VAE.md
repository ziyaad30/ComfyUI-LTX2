# LTX-2 Video VAE Debug Bench

The isolated debug app runs on port 5555 and does not modify the production Studio app.

## Test 005: in-memory MP4 round-trip verification

The bench uses the temporary ComfyUI reference VAE path to encode the uploaded image and decode its latent. It then:

- Repeats the decoded still frame into a 1-second, 24 fps H.264 video stream.
- Generates a synthetic 440 Hz stereo tone and encodes it as AAC at 48 kHz.
- Muxes both streams into MP4 entirely in memory.
- Reopens that MP4 from memory and independently decodes both streams.
- Verifies exactly one H.264 video stream, one AAC audio stream, all 24 video frames, and non-empty decoded audio.
- Reports the actual decoded video-frame and audio-sample counts plus probe time.
- Returns the original MP4 to the browser for playback.
- Saves no latent, uploaded image, JSON report or MP4 file. Preview bytes remain in server memory only.
- **Copy all** copies the complete JSON report.

This validates MP4 writing and decoding, but still uses synthetic audio rather than the LTX-2 audio-generation pipeline.

## Run

```bash
git pull origin standalone/ltx2-studio
python studio/debug_app.py
```

Open http://127.0.0.1:5555/ and run **MP4 round-trip test**.

## Attribution

The VAE loader, image preprocessing and encode/decode remain a temporary ComfyUI reference adapter. MP4 muxing and round-trip validation use Studio-owned PyAV/libx264 + AAC operations. ComfyUI is credited for the reference VAE path.
