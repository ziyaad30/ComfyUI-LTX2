# ComfyUI-LTX2-Native

## Standalone LTX-2 Studio

Run the Flask Studio from the repository root using the same Python environment as ComfyUI:

```powershell
python studio/app.py
```

Open http://127.0.0.1:7860/. The interface has two separate generation tabs:

- **Text to Video (T2V):** the existing Beta-parity AV block-swap generation path.
- **Image to Video (I2V):** uploads a PNG/JPG/WebP reference image, encodes it with the LTX-2 video VAE, and applies the reference latent with a strength-controlled noise mask before using the same AV block-swap sampler.

Both modes share the same model paths, progress display, output player, hardware monitor, cancellation handling, and server-side single-generation lock. The T2V engine remains separate and unchanged by the I2V implementation. I2V still requires a real generation test in the local ComfyUI Python/CUDA environment.

---

## INIT-11 — block memory trimming and standalone native KSampler

The native runtime now registers a post-forward hook on each of the 48 LTXAV
transformer blocks. Every 15 completed blocks it runs Python garbage collection
and, on Windows, calls the current process's `EmptyWorkingSet` API. This asks
Windows to trim pageable CPU working-set pages, including resident GGUF mmap
pages, rather than merely clearing the CUDA allocator cache. It does not copy
or close the GGUF mapping. The first target is bounded resident RAM; page faults
and speed must be measured on the user's machine.

New node: **LTX-2 Native GGUF KSampler**.

This node owns the Euler denoising loop and uses ComfyUI's conditioning
preparation and model wrapper, but it does **not** require ComfyUI's KSampler
node or the ModelPatcher Adapter node in the workflow. The adapter is created
internally around the already-bound native LTXAV model.

For the **LTX-2 distilled checkpoint**, select scheduler **distilled**. This
uses Lightricks' fixed eight-step stage-1 sigma schedule, plain Euler, and
positive-only inference (CFG is forced to 1.0; the negative input is ignored).
The visible steps widget is ignored for this schedule. The progress bar counts
the actual 8 × 48 = 384 transformer-block executions. The generic simple,
normal, Karras, and exponential schedules remain available for non-distilled
experiments, but are not the correct default for this distilled checkpoint.

### Test workflow

1. **LTX-2 Native GGUF Loader (Init)** → `gguf_handle`.
2. **LTX-2 Native GGUF Runtime Binder**: connect `gguf_handle` and the actual
   processed 7680-wide `CONDITIONING`; use its `native_model` output.
3. Prepare **separate video and audio LATENT dictionaries**, matching the BETA
   sampler's two-input contract. The video latent must be rank 5 with 128
   channels; the audio latent must be rank 4 with 8 channels.
4. **LTX-2 Native GGUF KSampler**: connect `native_model`, positive
   `CONDITIONING`, `video_latent`, and `audio_latent`. Set the desired
   distilled step count and frame rate. The node returns separate
   `video_latent` and `audio_latent` outputs for the existing video/audio
   VAE decode workflow.
5. Do not connect **LTX-2 Native GGUF ModelPatcher Adapter** or ComfyUI's
   standard **KSampler** for this test.

The sampler now mirrors BETA's explicit stream separation at its interface:
video noise is generated first, audio noise second, from one seeded CUDA
generator. It no longer relies on packing both input templates into a
`NestedTensor` before sampling. This is an implementation correction, not
yet a user-verified quality or audio-generation PASS.

---

## Current milestone: INIT-10 — ComfyUI MODEL / ModelPatcher integration

**INIT-09 is PASS on the target GTX 1650.** `LTX-2 Native GGUF Full Model Forward Probe` called ComfyUI's actual `LTXAVModel.forward()` and executed video/audio patchification, timestep/AdaLN preparation, AV context split/projection, RoPE, all 48 transformer blocks, and output projection/unpatchification. Video and audio output shapes matched their inputs and were finite. CUDA allocation was 9.2 MiB before and 617.4 MiB peak. GGUF weights remained CPU mmap-backed; no full checkpoint copy/dequantization or CPU inference fallback occurred.

**INIT-10 adds the standard ComfyUI MODEL socket.** `LTX-2 Native GGUF ModelPatcher Adapter` wraps the existing mmap-bound native model in ComfyUI's LTXAV BaseModel and ModelPatcher interfaces. It is an integration implementation and still requires the user's one-step KSampler validation; it is not yet a generation PASS.

## Completed foundation: INIT-04B — GGUF/native state mapping diagnostics

The package currently registers the loader and diagnostic nodes:

- **LTX-2 Native GGUF Loader (Init)** — opens the GGUF with the gguf reader,
  retains its mmap-backed tensor directory, and validates the known LTX-2
  48-block AV tensor signature.
- **LTX-2 Native GGUF Inspector** — displays the compact header and quantization
  inventory.
- **LTX-2 Native GGUF Tensor Probe** — selects one real Q3_K, Q5_K, BF16, or
  F32 tensor and validates its mmap-backed storage size without converting or
  copying the payload.
- **LTX-2 Native GGUF Mapping Audit** — checks whether the checkpoint exposes
  the expected per-block tensor names used by ComfyUI's native `LTXAVModel`.
  It verifies eight major module families across all 48 blocks and selected
  global tensors; it does not instantiate the model or load weights.
- **LTX-2 Native GGUF Meta Shape Audit** — builds the native ComfyUI LTXAV
  module skeleton on the meta device and compares expected state-dict names
  and shapes against the GGUF directory. It separately reports exact matches,
  2D shapes that appear transposed in GGUF, true shape incompatibilities,
  missing native entries, and unmatched GGUF entries by prefix. No parameter
  storage is allocated and no tensor payloads are read.
- The `LTX2_GGUF` handle now exposes `tensor_data(name)` and
  `iter_tensor_data(names=None)`. These return the reader's original tensor
  storage arrays directly, with no `tobytes()`, NumPy copy, dtype conversion,
  or Torch materialisation.

This section documents the original metadata-only loader foundation. The later INIT-06 milestones have since added mmap-backed runtime binding and CUDA Linear execution. A ComfyUI MODEL output, complete native AV forward, and sampler are still pending. Keep the existing B8 node pack as the known-good fallback until native generation is validated.

## Native distilled AV sampler (BETA execution path)

The node **LTX-2 Native GGUF KSampler** uses the explicit BETA-style generation path in `beta_sampler.py`, rather than ComfyUI's `LTXAVModel._forward()` for transformer execution.

It accepts separate video and audio LATENT templates and returns separate video/audio LATENT outputs. The implementation ports BETA's:
- seeded CUDA noise generation (video first, then audio using the same generator);
- latent patchification and latent-derived positional coordinates;
- checkpoint timestep/AdaLN projections and AV cross-attention gates;
- video/audio caption projections from the two halves of the processed 7680-wide conditioning;
- split RoPE and explicit streamed execution of all 48 AV transformer blocks;
- independent video/audio output heads and latent unpatchification;
- raw velocity -> X0 -> Euler update with the distilled sigma curve.

For memory efficiency, the GGUF remains mmap-backed. Only the currently used linear matrix is staged to CUDA; transformer blocks are executed sequentially, and temporary block objects are released between blocks. Context projections and latent-derived RoPE are cached across denoising steps because they do not change with sigma. No CPU inference fallback or full-checkpoint staging is used.

Workflow: connect the video and audio latent templates directly to the sampler. Do not concatenate them before sampling. Decode the two returned latent outputs through their respective video and audio VAE paths. Set `causal_temporal_positioning` to match the BETA workflow (default: false).

## Native key-layout audit

Connect the loader's `gguf_handle` output to **LTX-2 Native GGUF Mapping Audit**
and run it. Each of the eight transformer module families should report `48/48`
and every listed global tensor should report `PASS`. This is a name-layout
compatibility check against ComfyUI's LTXAV module structure, not proof of
complete state-dict compatibility or a successful model forward.



## INIT-04B — GGUF/native state mapping diagnostics

After INIT-03A and INIT-03B pass, connect the loader to **LTX-2 Native GGUF
Meta Shape Audit**. This diagnostic constructs ComfyUI's actual
`LTXAVModel` module tree on PyTorch's `meta` device, then compares every
state-dict name and shape against the GGUF tensor directory. It reports missing
entries, unexpected GGUF entries, and shape mismatches with limited examples.

The model skeleton contains metadata-only tensors: no parameter storage is
allocated in system RAM or VRAM, no GGUF payload is read, and no CUDA allocation
or CPU inference fallback is attempted. This is the first complete
state-dictionary comparison, but it is still not a weight load or model forward.
GGUF stores matrix dimensions in its own orientation, so the audit now
recognizes reversed 2D shapes as a likely layout transpose without modifying
any data. Those are reported separately from genuine shape incompatibilities.
Unmatched names remain visible and must be reconciled before any weight loader
is implemented. This diagnostic does not yet validate quantized execution or
sampling.

## INIT-03B — transformer block shape consistency

After INIT-03A passes, connect the loader's `gguf_handle` output to
**LTX-2 Native GGUF Block Shape Audit**. This diagnostic groups every tensor
under `transformer_blocks.N` by its parameter-name suffix, then compares the
recorded GGUF shapes for the same parameter across all 48 blocks. It reports
complete coverage, shape mismatches, and partial coverage (with compact,
limited examples). It reads only tensor-directory metadata: no tensor payload
is accessed, no Torch tensors are created, and no model or CUDA memory is
allocated. This is an internal consistency check, not yet a comparison against
the installed ComfyUI model's complete state dictionary.

## Runtime probe

Connect the loader's `gguf_handle` output to **LTX-2 Native GGUF Tensor Probe**.
Run it once with `Q3_K` and once with `Q5_K`. Each run should report the real
selected tensor name, shape, mapped byte count, and `Probe: PASS`. This touches
only the selected mapped storage; it does not create a Torch tensor or allocate
CUDA memory. The OS may page file-backed data into its filesystem cache.

## Developer tests

Run the zero-copy accessor regression tests from the repository root:

    python -m unittest discover -s tests -v

These tests use small fake tensor-storage objects. They verify that the accessors
return the exact original storage objects, preserve iteration order, reject
missing names, and detect unexpected storage-size changes. They do not load a
checkpoint or claim CUDA/model-forward validation.

## Install

1. Copy this folder into ComfyUI/custom_nodes/ComfyUI-LTX2-Native.
2. Install the dependency in the same Python environment used by ComfyUI:

   python -m pip install -r requirements.txt

3. Restart ComfyUI.
4. Put the LTX-2 GGUF in ComfyUI/models/diffusion_models.

## Initial workflow

LTX-2 Native GGUF Loader (Init) → LTX-2 Native GGUF Inspector

The loader returns a custom LTX2_GGUF handle and a text report. The handle
keeps the reader/mmap alive. No model weights are moved to CPU or GPU.

## Memory safeguards

- Read-only mmap; no full tensor payload copy.
- No CPU inference fallback.
- No pinned-memory staging.
- No eager model construction.
- The native MODEL loader will use a separate, explicit memory-management
  implementation once the custom Linear path is ready.

## Compatibility

This package targets the pruned LTX-2 19B AV GGUF geometry validated by the
current B5/B6 diagnostics: 48 transformer blocks, 4096 video width, 2048 audio
width, 32 attention heads, and 128/64 head dimensions. It intentionally rejects
other LTX model families rather than guessing their architecture.


### INIT-04C — native/GGUF block structure diagnostics

The Meta Model State-Dict Audit additionally reports the instantiated native model's
configured layer count, actual transformer block module count, state-entry count
for block 0, GGUF tensor count for block 0, and representative native/unmatched
GGUF block-0 names. This distinguishes an incomplete or differently configured
native model skeleton from a GGUF key-alias problem. The audit remains meta-only:
it does not read tensor payloads, transpose tensors, allocate model weights, or
allocate CUDA memory.


### INIT-04D — AIMDO-safe meta Linear registration

The meta state-dict audit uses a dedicated Linear implementation that registers
weight and bias Parameters on the meta device. This avoids ComfyUI's AIMDO
lazy-loading optimization, which may intentionally leave Linear weight/bias
unset during model construction and therefore omit them from `state_dict()`.
The audit still allocates no parameter storage and reads no GGUF payloads.

### INIT-04D — complete GGUF-to-native parameter coverage

Validated on the user's `ltx-2-19b-distilled-Q3_K_S.gguf` checkpoint
against the installed ComfyUI `LTXAVModel`:

- GGUF tensors: 3,510
- Native state entries: 3,568
- Exact-name GGUF matches: 3,510
- Unmatched GGUF entries: 0
- Native-only entries: 58, all under
  `audio_embeddings_connector` and `video_embeddings_connector`
- Exact tensor shapes: 2,916
- Reversed 2D GGUF/native matrix shapes: 594
- Genuine matched shape incompatibilities: 0
- Native transformer blocks: 48; block 0 contains 72 entries on both sides

This establishes complete name coverage for the checkpoint against the
instantiated native LTXAV state dictionary. It does **not** mean the 58
native-only connector parameters can be omitted from every workflow: the
connectors are used when native LTXAV preprocesses unprocessed text
embeddings. The conditioning path must be audited to determine whether the
workflow supplies already-processed context and bypasses those connectors.

The 594 reversed 2D shapes are recognized layout differences only. No
transposition, tensor payload read, weight conversion, or allocation occurred.
A runtime loader must implement the correct GGUF-to-native matrix orientation
without materializing full dequantized copies. This audit is metadata-only and
does not yet validate weight loading, quantized Linear execution, or inference.



## INIT-05A — Conditioning path audit

New node: **LTX-2 Native GGUF Conditioning Path Audit**.

Connect **LTX-2 Native GGUF Loader (Init)** output `gguf_handle` and the workflow's actual text `CONDITIONING` output to this audit. It inspects the supplied conditioning tensor's final feature dimension against the installed native LTXAV model's bypass dimensions used by `preprocess_text_embeds()`. A bypass means the native video/audio embedding connectors are not called for that conditioning tensor; otherwise those connector modules are required.

This is a shape/path audit only. It does not execute the model, read GGUF tensor payloads, allocate model weights, or use CUDA. It audits the first conditioning entry's tensor (`conditioning[0][0]`); run it on the actual positive conditioning that will feed the sampler.


## Native text-conditioning workflow (migrated from LTX-2 Beta)

The complete previously validated Gemma-to-ComfyUI-conditioning path now lives in this repository. Use these exact node names, in order:

1. **LTX-2 Beta: Gemma GGUF Loader** — loads the Gemma3 GGUF, validates the distilled aggregate projection and AV connector checkpoint, and initializes the custom `llama_cpp` Gemma layer-capture API.
2. **LTX-2 Beta: Gemma Prompt Features** — captures all 49 Gemma layers and applies the aggregate projection in CUDA row chunks.
3. **LTX-2 Beta: AV Text Connectors** — runs the official ComfyUI video and audio embedding connectors sequentially, with FP16 execution for sm75 and BF16 checkpoint/output storage.
4. **LTX-2 Beta: Build CONDITIONING** — concatenates the video/audio contexts and emits standard ComfyUI `CONDITIONING` with the boolean attention mask in metadata.

### Conditioning audit connection

Connect **LTX-2 Beta: Build CONDITIONING** output `conditioning` directly to **LTX-2 Native GGUF Conditioning Path Audit** input `conditioning`. Connect **LTX-2 Native GGUF Loader (Init)** output `gguf_handle` to the audit's `gguf_handle` input.

### Text workflow wiring

- **LTX-2 Beta: Gemma GGUF Loader** `gemma_encoder` → **LTX-2 Beta: Gemma Prompt Features** `gemma_encoder`.
- **LTX-2 Beta: Gemma Prompt Features** `projected_features` and `attention_mask`, plus the loader's `gemma_encoder` → **LTX-2 Beta: AV Text Connectors**.
- **LTX-2 Beta: AV Text Connectors** `video_context`, `audio_context`, and `attention_mask` → **LTX-2 Beta: Build CONDITIONING**.
- **LTX-2 Beta: Build CONDITIONING** `conditioning` → **LTX-2 Native GGUF Conditioning Path Audit** `conditioning`.

### Required files and runtime

- Gemma3 GGUF: `gemma-3-12b-it-Q3_K_S.gguf`.
- Distilled connector checkpoint: `ltx-2-19b-embeddings_connector_distill_bf16.safetensors`.
- ComfyUI Python environment with CUDA PyTorch, safetensors, and the official `comfy.ldm.lightricks.embeddings_connector.Embeddings1DConnector`.
- Custom `llama_cpp` build exposing `llama_get_gemma3_layer_outputs`. The loader's `llama_wheel_path` can point to the isolated package directory when required. Do not replace the user's existing custom wheel.

The connector path requires CUDA; CPU inference fallback is disabled. The conditioning audit inspects the actual tensor produced by **LTX-2 Beta: Build CONDITIONING** and does not execute the diffusion model.


## INIT-06A — mmap-backed packed GGUF Linear integration

The repository now includes the validated Q3_K/Q5_K Triton packed matrix kernels and dense F32/BF16 Linear loader, adapted to consume the existing read-only LTX2GGUFHandle mmap arrays. A selected packed matrix is copied to CUDA as packed uint8; the full checkpoint is never copied and no full dequantized GPU matrix is created. Dense tensors are materialized one matrix at a time. BF16 dense weights are converted to FP16 for execution on Turing/sm75.

New node: **LTX-2 Native GGUF Packed Linear Probe**.

### Run INIT-06A

1. Connect **LTX-2 Native GGUF Loader (Init)** output 'gguf_handle' to **LTX-2 Native GGUF Packed Linear Probe** input 'gguf_handle'.
2. First select **Q3_K | first rectangular matrix (auto)**. This selects the first rectangular Q3_K transformer weight in the checkpoint and exercises GGUF [in,out] to native Linear [out,in] orientation without building a transposed dense matrix.
3. Then run **Q3_K | transformer_blocks.10.attn1.to_q.weight**.
4. Then run **Q5_K | transformer_blocks.0.attn1.to_q.weight**.

The probe compares four deterministic CUDA input vectors against an independent CPU reference decoded in bounded chunks with gguf.quants. Tolerance is rtol=1e-4, atol=1e-4. It reports the selected tensor, GGUF dimensions, logical native Linear dimensions, packed bytes, and maximum absolute difference.

**Status:** implementation committed; target-GPU validation is pending. A PASS from this probe validates these individual mmap-backed Linear paths only. It does not yet mean all 3,510 weights are loaded, a complete AV block is running, or video generation works. The user must run the node in ComfyUI on the target GTX 1650 before this milestone can be marked PASS.


## INIT-06B — native LTXAV model assembly audit

New node: **LTX-2 Native GGUF Model Assembly Audit**.

Connect **LTX-2 Native GGUF Loader (Init)** output `gguf_handle` to this node. Also connect the `CONDITIONING` output from **LTX-2 Beta: Build CONDITIONING** to the audit's `conditioning` input. The audit uses the actual conditioning feature dimension to determine whether the native embedding connector path is bypassed. For the INIT-05A feature dimension of 7680, the missing video and audio embedding connector parameters are classified as bypassed rather than required checkpoint weights. Both connectors are skipped by the native preprocessing bypass for this already-processed conditioning. Core transformer mappings, biases, shape compatibility, and full GGUF tensor coverage remain strict pass conditions.

The audit constructs the installed ComfyUI `LTXAVModel` with metadata-only Linear parameters on PyTorch's `meta` device. It does not read tensor payloads, copy weights, allocate RAM/VRAM parameter storage, or run inference. **INIT-06B is not yet a MODEL loader or sampler.** Its purpose is to establish the exact module-to-GGUF mapping required by the next runtime assembly stage.


## INIT-06C — mmap-backed native runtime binding

New nodes:

- **LTX-2 Native GGUF Runtime Binder** — constructs the installed ComfyUI
  `LTXAVModel` using a custom ComfyUI manual-cast Linear operation, then
  binds the checkpoint's 3,510 tensors as read-only CPU mmap-backed parameters.
  Q3_K/Q5_K Linear weights remain packed uint8; dense F32/BF16 parameters are
  exposed as zero-copy typed views. The already-processed 7,680-feature
  CONDITIONING path bypasses both native embedding connector modules, which
  are replaced with Identity modules so no missing meta parameters remain.
- **LTX-2 Native GGUF Bound Linear Probe** — exercises one selected bound
  Linear module on CUDA and compares it with the existing independent packed
  or dense loader. Choices cover Q3_K, Q5_K, and BF16.

### Run INIT-06C

1. Connect **LTX-2 Native GGUF Loader (Init)** output `gguf_handle` to
   **LTX-2 Native GGUF Runtime Binder** input `gguf_handle`.
2. Connect **LTX-2 Beta: Build CONDITIONING** output `conditioning` to
   **LTX-2 Native GGUF Runtime Binder** input `conditioning`.
3. Run the binder. It should report 3,510/3,510 bound tensors, 1,344 packed
   K-quant Linear weights, zero unbound tensors, zero remaining meta parameters,
   and no checkpoint payload copy or CUDA weight allocation.
4. Connect the binder's `native_model` output to
   **LTX-2 Native GGUF Bound Linear Probe**.
5. Run the probe for Q3_K, Q5_K, and BF16 in separate executions. Each selected
   matrix is staged to CUDA only for its forward; the rest of the checkpoint
   remains mmap-backed on CPU.

This stage validates parameter binding and individual bound Linear execution.
It does not yet return a ComfyUI `MODEL`, execute a complete transformer
block, or run the KSampler/scheduler. The next gate is a native AV transformer
block forward with ComfyUI's model-loading/offload lifecycle.


## INIT-10 — ComfyUI MODEL / ModelPatcher integration

**New node: LTX-2 Native GGUF ModelPatcher Adapter**

This node wraps the already-bound native `LTXAVModel` in ComfyUI's real
`comfy.model_base.LTXAV` and `comfy.model_patcher.ModelPatcher` interfaces.
It returns a standard `MODEL` socket, so subsequent sampling uses ComfyUI's
own model-management, CFG, sampler and scheduler infrastructure rather than a
custom denoising loop.

The adapter deliberately disables duplicate diffusion-model construction and
reuses the existing mmap-bound 48-block model. It uses ComfyUI's native LTXAV
model configuration and its default FLUX-style model-sampling setup. The
ModelPatcher receives the GGUF file size for memory accounting; individual
Linear weights continue to be staged by the custom manual-cast operations.

### INIT-10 wiring

1. Keep the existing **LTX-2 Native GGUF Runtime Binder** connected to the
   GGUF loader and the already-processed **LTX-2 Beta: Build CONDITIONING**.
2. Connect Runtime Binder output `native_model` to
   **LTX-2 Native GGUF ModelPatcher Adapter** input `native_model`.
3. Connect the adapter's standard `model` output to ComfyUI's standard
   **KSampler** `model` input.
4. Use ComfyUI's native LTXAV AV-latent concat node to prepare the combined
   video/audio latent and pass its latent output to **KSampler**. Connect the
   positive and negative standard `CONDITIONING` sockets as usual.
5. After KSampler, use ComfyUI's native LTXAV AV-latent split node before the
   existing video/audio VAE decode workflow.

ComfyUI's KSampler owns the sampling progress display; the adapter itself is a
short setup node and does not run inference.

**Important validation boundary:** INIT-10 is an integration milestone, not a
generation PASS. The first user test should be a minimal one-step KSampler
run with tiny valid AV latents. Verify the adapter loads without trying to
materialize the full GGUF, then check the first denoising step, output latent
shapes, CUDA peak and system RAM. Do not begin with a full-length video.


### INIT-10.1 — mmap-aware sampling memory fix

The first KSampler attempt exposed two incorrect assumptions in the initial
adapter: it reported the full 8.6 GiB GGUF file as resident model memory, and
ComfyUI's normal ModelPatcher attempted to pin read-only mmap parameter storage.
The LTXAV BaseModel also cast the processed 7680-wide conditioning to FP32 on
CUDA.

The adapter now uses a dedicated mmap-aware ModelPatcher:
- No normal checkpoint weight pinning or whole-model transfer.
- No standard partial-load/unload of mmap-backed parameters.
- A 1-byte persistent model footprint; ComfyUI still accounts for sampling
  inference memory separately.
- FP16 conditioning and activation casting.
- Per-forward matrix staging remains in the native Linear implementation.

**This is a corrective implementation, not yet a verified KSampler PASS.**
The next test is the same tiny one-step AV KSampler run. Expected changes are
that the repeated `Pin error` warnings disappear and the conditioning stage
does not allocate an FP32 copy on CUDA. If sampling reaches the first native
model forward, report the next traceback or the completed step.
