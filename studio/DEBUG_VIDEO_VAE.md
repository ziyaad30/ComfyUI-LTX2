# LTX-2 Video VAE Debug

A deliberately minimal, isolated VAE test bench on port 5555.

## Test 001 — VAE encode and decode

- Upload one reference image.
- Apply the same ComfyUI image resize path used by the original working I2V implementation.
- Encode through ComfyUI's native VAE wrapper.
- Decode that latent through the same VAE.
- Show the decoded first frame and compact tensor/timing metrics.
- Keep image, latent and preview in memory only. No latent files, JSON reports, MP4 files or image files are written.

This is the known-good reference baseline. The next stage is to replace this reference backend with the standalone implementation and compare the latent and decoded image against this exact baseline. No sampler, audio, MP4, metadata audit or unrelated debug tests belong in this bench.

## Run

```bash
git pull origin standalone/ltx2-studio
python studio/debug_app.py
```

Open http://127.0.0.1:5555/.
