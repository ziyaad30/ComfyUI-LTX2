# LTX-2 Native Sampler / GGUF Architecture Research

Branch: `LTX-2-native-sampler-prototype`
Base: `LTX-2-19b-performance`

## Objective

Replace the isolated B8 denoising loop with ComfyUI's native LTXAV model and sampling infrastructure, while keeping the 19B Q3_K/Q5_K GGUF checkpoint memory-mapped and executing quantised linear layers with the already validated fused kernels.

Architecture research plus staged implementation. GPU validation completed through INIT-07 on the target GTX 1650: all 3,510 runtime weights bind from the GGUF mmap; Q3_K, Q5_K, and BF16 bound Linear probes pass with zero maximum absolute difference against independent references; and the real ComfyUI `BasicAVTransformerBlock` forward executes with finite video/audio outputs. The isolated block probe omits RoPE and uses synthetic zero timestep modulation; full model-level forward and sampler are not yet validated.

## Findings from the current LTX-2 branch

- B8 implements its own Euler loop and its own distilled sigma schedule in `sampler_probe.py`.
- B8 I2V has a separate loop in `sampler_i2v_probe.py`; it accepts separate video/audio LATENTs and separate video/audio contexts.
- B8 bypasses `comfy.sample.sample`, `comfy.samplers.KSampler`, CFGGuider and ComfyUI's normal model preparation/cleanup path.
- B5.1 streams one transformer block at a time, but each linear currently reopens the GGUF file, reads the tensor payload, copies it through NumPy, and transfers the packed tensor to CUDA. The reader is also reconstructed for each denoising pass.
- The current B5/B7 execution directly assembles the transformer path. The native ComfyUI LTXAV implementation should be checked for complete parity, including token-refiner and conditioning paths, before replacing B8.

## Native ComfyUI capabilities confirmed

The inspected ComfyUI source already provides:

- `comfy.ldm.lightricks.av_model.LTXAVModel`, the joint audio/video transformer.
- `comfy.model_base.LTXAV`, which handles the combined AV latent, context, attention mask, frame rate and separate video/audio denoise masks.
- `LTXVConcatAVLatent` and `LTXVSeparateAVLatent`, which package the separate video/audio LATENT dictionaries into a native nested AV latent and split it again after sampling.
- `comfy.sample.sample`, which constructs ComfyUI's `comfy.samplers.KSampler` and forwards noise, conditioning, mask, callback and optional explicit sigmas.
- `comfy.sampler_helpers.prepare_sampling`, which enters ComfyUI model management through `load_models_gpu`.

The standard sampling engine is therefore reusable without copying its implementation. A small LTX-2 sampler node can call the same `comfy.sample.sample` path while supplying the distilled sigma list when required.

## GGUF loading findings

The inspected city96 ComfyUI-GGUF implementation uses `gguf.GGUFReader` and `torch.from_numpy(tensor.data)` over the GGUF reader's mmap-backed tensor data. It passes a GGUF-aware `custom_operations` implementation into `comfy.sd.load_diffusion_model_state_dict`, allowing ComfyUI to construct its native model.

Its stock GGUF Linear path calls `cast_bias_weight`, which dequantises a complete weight matrix before `torch.nn.functional.linear`. That is not the desired execution path for this 19B checkpoint.

The prototype should instead:

1. Keep tensor payloads backed by a read-only mmap for the lifetime of the model.
2. Register the real native LTXAV model through ComfyUI's model detection/loading path.
3. Implement a GGUF-aware Linear custom operation that recognises Q3_K/Q5_K tensors and sends their packed bytes directly to the existing fused Triton linear kernel.
4. Handle dense F32/BF16 matrices without creating a full-model dequantised copy.
5. Keep all actual inference on CUDA. There is no CPU inference fallback.
6. Avoid pinned-memory staging. Use a non-dynamic ModelPatcher path initially and explicitly control/disable pinning for mapped weights, then validate memory accounting and lifecycle.

The loader must retain a strong reference to the mmap/reader for as long as model parameters reference its pages. Windows-specific mmap lifetime and unload behaviour require explicit tests.

## Proposed node/workflow shape

1. Existing Gemma + connector path produces standard `CONDITIONING`.
2. New native GGUF loader returns a ComfyUI `MODEL` backed by native `LTXAVModel`.
3. Core `LTXVConcatAVLatent` combines video and audio LATENT inputs, preserving nested noise masks.
4. A small `LTX2NativeKSampler` wrapper exposes KSampler-style controls and calls `comfy.sample.sample`; it supports the official distilled sigma schedule as an explicit option.
5. Core `LTXVSeparateAVLatent` splits the sampled result for the existing VAE decode path.

The node should accept standard positive/negative `CONDITIONING` and one combined `LATENT`, rather than private LTX2 context socket types.

## Validation gates

- Loader smoke test: model detection, tensor count, quant inventory, mmap lifetime; no inference.
- [x] INIT-06C runtime binding and bound Linear tests: Q3_K, Q5_K, and BF16 against independent references; CUDA-only selected-matrix execution.
- [x] INIT-07 native transformer-block forward: PASS on the target GTX 1650. `LTX-2 Native GGUF Transformer Block Probe` executed the real first ComfyUI `BasicAVTransformerBlock`; video `(1, 2, 4096)` and audio `(1, 2, 2048)` outputs were finite; CUDA peak allocated 110.1 MiB. Synthetic zero timestep modulation and omitted RoPE are explicit limitations of this isolated probe.
- [ ] INIT-08 full native 48-block stack forward: runnable node `LTX-2 Native GGUF 48-Block Stack Probe` executes all 48 actual ComfyUI transformer blocks sequentially with tiny synthetic CUDA inputs. User GPU execution required. This stress test still omits RoPE and uses synthetic zero timestep modulation; model-level production conditioning is a later gate.
- Native sampler: 1-step, then full distilled schedule; verify masks, audio/video alignment, progress and output metadata.
- Memory/performance: peak VRAM, process RAM, file I/O, per-step timing and full generation timing on the GTX 1650.

Do not change the beta or performance branches. Do not remove B8; keep it as the known-good fallback until native-path generation is user-validated.
