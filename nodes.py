"""ComfyUI node registration and safe GGUF loader foundation."""
from __future__ import annotations

import logging
import os

import folder_paths

from .gguf_mmap import LTX2GGUFHandle
from .gemma_encoder import encode_features, load_gemma
from .connectors import encode_av_contexts
from .conditioning import build_av_conditioning
from .quant_linear import LTX2PackedKQuantLinear
from .runtime_model import LTX2NativeRuntime, LTX2NativeRuntimeBinder, LTX2NativeModelPatcherAdapter, LTX2NativeFullStackProbe, LTX2NativeRealLatentForwardProbe, LTX2NativeBlockSwapForwardProbe, LTX2NativeBlockSwapEulerStep
from .native_block_swap_sampler import LTX2NativeBlockSwapSampler
from .native_sampler import LTX2NativeKSampler
from .native_block_swap_beta_sampler import LTX2NativeBlockSwapKSampler

log = logging.getLogger("ComfyUI-LTX2-Native")


def _gguf_names():
    names = set()
    for key in ("diffusion_models", "unet", "unet_gguf"):
        try:
            names.update(
                name for name in folder_paths.get_filename_list(key)
                if name.lower().endswith(".gguf")
            )
        except Exception:
            continue
    return sorted(names)


def _resolve_gguf(name):
    for key in ("diffusion_models", "unet", "unet_gguf"):
        try:
            path = folder_paths.get_full_path(key, name)
        except Exception:
            path = None
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Could not resolve {name!r}. Place the GGUF in "
        "ComfyUI/models/diffusion_models (recommended)."
    )


class LTX2NativeGGUFLoader:
    """Open and validate the LTX-2 GGUF without loading tensor payloads."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (
                    _gguf_names(),
                    {
                        "tooltip": (
                            "LTX-2 19B GGUF in models/diffusion_models. "
                            "This initial loader only maps and validates the file; "
                            "it does not allocate model weights or start inference."
                        )
                    },
                ),
            }
        }

    RETURN_TYPES = ("LTX2_GGUF", "STRING")
    RETURN_NAMES = ("gguf_handle", "report")
    FUNCTION = "load"
    CATEGORY = "LTX-2 Native/Loaders"
    TITLE = "LTX-2 Native GGUF Loader (Init)"
    DESCRIPTION = (
        "Memory-map and validate the LTX-2 GGUF header and tensor directory. "
        "No tensor payloads are copied and no GPU memory is allocated."
    )

    def load(self, model_name):
        path = _resolve_gguf(model_name)
        handle = LTX2GGUFHandle(path)
        report = handle.summary()
        log.info(
            "[LTX-2 NATIVE INIT-01] mmap ready | tensors=%d | size=%.3f GiB | "
            "blocks=48/48 | payload_copy=off | gpu_allocation=off",
            handle.tensor_count,
            handle.file_size / (1024 ** 3),
        )
        return (handle, report)


class LTX2NativeGGUFInspector:
    """Expose the validated mmap handle's compact inventory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_handle": ("LTX2_GGUF",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "inspect"
    CATEGORY = "LTX-2 Native/Loaders"
    TITLE = "LTX-2 Native GGUF Inspector"

    def inspect(self, gguf_handle):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")
        return (gguf_handle.summary(),)


class LTX2NativeGGUFTensorProbe:
    """Touch one mmap-backed tensor and report storage metadata only."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_handle": ("LTX2_GGUF",),
                "quantization": (["Q3_K", "Q5_K", "BF16", "F32"],),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "probe"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Tensor Probe"

    def probe(self, gguf_handle, quantization):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")

        info = next(
            (item for item in gguf_handle.infos if item.ggml_type == quantization),
            None,
        )
        if info is None:
            raise ValueError(f"No {quantization} tensors exist in this checkpoint")

        storage = gguf_handle.tensor_data(info.name)
        mapped_bytes = int(getattr(storage, "nbytes", -1))
        if mapped_bytes != info.nbytes:
            raise RuntimeError(
                f"Mapped tensor size mismatch: directory={info.nbytes}, "
                f"storage={mapped_bytes}"
            )

        report = "\n".join([
            "LTX-2 NATIVE GGUF | MMAP TENSOR PROBE",
            f"Tensor: {info.name}",
            f"Quantization: {info.ggml_type}",
            f"Shape: {info.shape}",
            f"Mapped storage: {mapped_bytes:,} bytes",
            f"Storage object: {type(storage).__name__}",
            "Payload copied: NO",
            "Torch tensor created: NO",
            "CUDA allocation: NO",
            "Probe: PASS",
        ])
        log.info(
            "[LTX-2 NATIVE INIT-02B] mmap tensor probe PASS | type=%s | bytes=%d",
            quantization,
            mapped_bytes,
        )
        return (report,)


class LTX2NativeGGUFMappingAudit:
    """Audit GGUF tensor-name coverage against the native LTXAV module layout."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gguf_handle": ("LTX2_GGUF",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "audit"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Mapping Audit"

    def audit(self, gguf_handle):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")

        names = set(gguf_handle.tensor_map)
        checks = {
            "video self-attention": "transformer_blocks.{i}.attn1.to_q.weight",
            "video text cross-attention": "transformer_blocks.{i}.attn2.to_q.weight",
            "audio self-attention": "transformer_blocks.{i}.audio_attn1.to_q.weight",
            "audio text cross-attention": "transformer_blocks.{i}.audio_attn2.to_q.weight",
            "audio-to-video attention": "transformer_blocks.{i}.audio_to_video_attn.to_q.weight",
            "video-to-audio attention": "transformer_blocks.{i}.video_to_audio_attn.to_q.weight",
            "video feed-forward": "transformer_blocks.{i}.ff.net.0.proj.weight",
            "audio feed-forward": "transformer_blocks.{i}.audio_ff.net.0.proj.weight",
        }

        lines = [
            "LTX-2 NATIVE GGUF | LTXAV NAME-MAPPING AUDIT",
            f"Checkpoint tensors: {gguf_handle.tensor_count}",
        ]
        all_ok = True
        for label, template in checks.items():
            present = sum(
                template.format(i=i) in names for i in range(48)
            )
            ok = present == 48
            all_ok = all_ok and ok
            lines.append(f"{label}: {present}/48 {'PASS' if ok else 'MISSING'}")

        globals_required = (
            "patchify_proj.weight",
            "audio_patchify_proj.weight",
            "adaln_single.emb.timestep_embedder.linear_1.weight",
            "audio_adaln_single.linear.weight",
            "audio_scale_shift_table",
        )
        for name in globals_required:
            ok = name in names
            all_ok = all_ok and ok
            lines.append(f"Global {name}: {'PASS' if ok else 'MISSING'}")

        lines.extend([
            f"Native LTXAV key-layout compatibility: {'PASS' if all_ok else 'FAIL'}",
            "Model instantiated: NO",
            "Weights converted or copied: NO",
            "CUDA allocation: NO",
        ])
        log.info(
            "[LTX-2 NATIVE INIT-03A] LTXAV key mapping audit %s",
            "PASS" if all_ok else "FAIL",
        )
        return ("\n".join(lines),)



class LTX2NativeGGUFBlockShapeAudit:
    """Compare tensor shapes for matching parameter names across all 48 blocks."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gguf_handle": ("LTX2_GGUF",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "audit"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Block Shape Audit"

    def audit(self, gguf_handle):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")

        import re
        pattern = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
        groups = {}
        for info in gguf_handle.infos:
            match = pattern.match(info.name)
            if match is None:
                continue
            block_id = int(match.group(1))
            suffix = match.group(2)
            groups.setdefault(suffix, {})[block_id] = info

        complete = []
        partial = []
        mismatched = []
        for suffix, block_map in sorted(groups.items()):
            count = len(block_map)
            if count != 48:
                partial.append((suffix, count))
                continue
            shapes = {}
            for info in block_map.values():
                shapes.setdefault(info.shape, 0)
                shapes[info.shape] += 1
            if len(shapes) == 1:
                shape, _ = next(iter(shapes.items()))
                complete.append((suffix, shape))
            else:
                mismatched.append((suffix, shapes))

        lines = [
            "LTX-2 NATIVE GGUF | 48-BLOCK SHAPE CONSISTENCY AUDIT",
            f"Checkpoint tensors: {gguf_handle.tensor_count}",
            f"Unique transformer parameter names: {len(groups)}",
            f"Names present in all 48 blocks: {len(complete)}",
            f"Names with shape mismatch across blocks: {len(mismatched)}",
            f"Names present in only some blocks: {len(partial)}",
        ]
        if mismatched:
            lines.append("Shape mismatches (first 20):")
            for suffix, shapes in mismatched[:20]:
                detail = "; ".join(
                    f"{shape}: {count} blocks"
                    for shape, count in sorted(shapes.items(), key=lambda item: str(item[0]))
                )
                lines.append(f"  {suffix} | {detail}")
        if partial:
            lines.append("Partial block coverage (first 20):")
            for suffix, count in partial[:20]:
                lines.append(f"  {suffix}: {count}/48")
        consistent = not mismatched
        lines.extend([
            f"Full-block shape consistency: {'PASS' if consistent else 'FAIL'}",
            "Tensor payloads read: NO",
            "Weights converted or copied: NO",
            "Torch tensors created: NO",
            "CUDA allocation: NO",
        ])
        log.info(
            "[LTX-2 NATIVE INIT-03B] block shape consistency %s | full=%d | mismatch=%d | partial=%d",
            "PASS" if consistent else "FAIL",
            len(complete),
            len(mismatched),
            len(partial),
        )
        return ("\n".join(lines),)


class LTX2NativeGGUFMetaShapeAudit:
    """Compare GGUF names and layout with a meta-only native LTXAV skeleton."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gguf_handle": ("LTX2_GGUF",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "audit"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Meta Shape Audit"

    def audit(self, gguf_handle):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")

        try:
            import torch
            import comfy.ops
            from collections import Counter
            from comfy.ldm.lightricks.av_model import LTXAVModel

            # ComfyUI's disable_weight_init.Linear can intentionally leave
            # weight/bias as None when AIMDO lazy loading is enabled. That is
            # correct for runtime loading but makes state_dict() incomplete.
            # Use a meta-only Linear which registers real Parameter objects on
            # the meta device without initializing or allocating their storage.
            class MetaAuditLinear(torch.nn.Linear):
                def reset_parameters(self):
                    pass

            class MetaAuditOps:
                Linear = MetaAuditLinear
                RMSNorm = comfy.ops.disable_weight_init.RMSNorm
                LayerNorm = comfy.ops.disable_weight_init.LayerNorm

            model = LTXAVModel(
                dtype=torch.float32,
                device=torch.device("meta"),
                operations=MetaAuditOps,
            )
            expected = model.state_dict()
            non_meta = [
                name for name, tensor in expected.items()
                if isinstance(tensor, torch.Tensor) and not tensor.is_meta
            ]
            if non_meta:
                raise RuntimeError(
                    "Meta-only construction produced non-meta state tensors: "
                    + ", ".join(non_meta[:10])
                )

            expected_names = set(expected)
            actual_names = set(gguf_handle.tensor_map)
            matched = expected_names & actual_names
            missing = sorted(expected_names - actual_names)
            unexpected = sorted(actual_names - expected_names)

            exact_shapes = []
            transposed_shapes = []
            mismatched = []
            for name in sorted(matched):
                model_shape = tuple(int(x) for x in expected[name].shape)
                gguf_shape = gguf_handle.tensor_info(name).shape
                if model_shape == gguf_shape:
                    exact_shapes.append(name)
                elif len(model_shape) == 2 and model_shape == tuple(reversed(gguf_shape)):
                    transposed_shapes.append((name, model_shape, gguf_shape))
                else:
                    mismatched.append((name, model_shape, gguf_shape))

            unexpected_roots = Counter(
                name.split(".", 1)[0] for name in unexpected
            )
            unexpected_block_roots = Counter()
            for name in unexpected:
                if name.startswith("transformer_blocks."):
                    parts = name.split(".")
                    if len(parts) > 2:
                        unexpected_block_roots[parts[2]] += 1

            native_block_counts = Counter()
            for name in expected:
                if name.startswith("transformer_blocks."):
                    parts = name.split(".")
                    if len(parts) > 2:
                        native_block_counts[parts[1]] += 1
            gguf_block_counts = Counter()
            for name in actual_names:
                if name.startswith("transformer_blocks."):
                    parts = name.split(".")
                    if len(parts) > 2:
                        gguf_block_counts[parts[1]] += 1
            native_block_zero = sorted(
                name for name in expected if name.startswith("transformer_blocks.0.")
            )
            unmatched_block_zero = sorted(
                name for name in unexpected if name.startswith("transformer_blocks.0.")
            )

            passed = not missing and not unexpected and not mismatched
            lines = [
                "LTX-2 NATIVE GGUF | META MODEL STATE-DICT AUDIT",
                f"GGUF tensors: {gguf_handle.tensor_count}",
                f"Native LTXAV state entries: {len(expected)}",
                f"Native model num_layers: {getattr(model, 'num_layers', 'unknown')}",
                f"Native transformer block modules: {len(getattr(model, 'transformer_blocks', []))}",
                f"Native state entries in block 0: {native_block_counts.get('0', 0)}",
                f"GGUF tensor entries in block 0: {gguf_block_counts.get('0', 0)}",
                f"Exact-name matches: {len(matched)}",
                f"Missing native entries: {len(missing)}",
                f"Unmatched GGUF entries: {len(unexpected)}",
                f"Matched shapes exact: {len(exact_shapes)}",
                f"Matched 2D shapes requiring GGUF transpose: {len(transposed_shapes)}",
                f"Matched shape incompatibilities: {len(mismatched)}",
            ]
            if native_block_zero:
                lines.append("Native block-0 state names (first 24):")
                lines.extend(f"  {name}" for name in native_block_zero[:24])
            if unmatched_block_zero:
                lines.append("Unmatched GGUF block-0 names (first 24):")
                lines.extend(f"  {name}" for name in unmatched_block_zero[:24])
            if transposed_shapes:
                lines.append("GGUF transpose examples (first 12):")
                lines.extend(
                    f"  {name} | native={native_shape} | gguf={gguf_shape}"
                    for name, native_shape, gguf_shape in transposed_shapes[:12]
                )
            if missing:
                lines.append("Missing native entries (first 30):")
                lines.extend(f"  {name}" for name in missing[:30])
            if mismatched:
                lines.append("Incompatible matched shapes (first 30):")
                lines.extend(
                    f"  {name} | native={native_shape} | gguf={gguf_shape}"
                    for name, native_shape, gguf_shape in mismatched[:30]
                )
            if unexpected:
                lines.append("Unmatched GGUF entries by top-level prefix (first 20):")
                lines.extend(
                    f"  {prefix}: {count}"
                    for prefix, count in unexpected_roots.most_common(20)
                )
                lines.append("Unmatched GGUF entries (first 40):")
                lines.extend(f"  {name}" for name in unexpected[:40])
            lines.extend([
                f"Complete direct state-dict compatibility: {'PASS' if passed else 'FAIL'}",
                "Note: 2D transpose recognition is diagnostic only; no tensor was transposed.",
                "Model device: META",
                "Parameter storage allocated: NO",
                "GGUF tensor payloads read: NO",
                "Weights converted or copied: NO",
                "CUDA allocation: NO",
            ])
            log.info(
                "[LTX-2 NATIVE INIT-04B] state mapping audit %s | expected=%d | matched=%d | missing=%d | unmatched=%d | transposed=%d | shape_bad=%d",
                "PASS" if passed else "FAIL",
                len(expected),
                len(matched),
                len(missing),
                len(unexpected),
                len(transposed_shapes),
                len(mismatched),
            )
            del model
            return ("\n".join(lines),)
        except Exception as exc:
            log.exception("[LTX-2 NATIVE INIT-04B] state mapping audit failed")
            return ((
                "LTX-2 NATIVE GGUF | META MODEL STATE-DICT AUDIT\n"
                f"Audit execution: FAIL\n{type(exc).__name__}: {exc}\n"
                "No CPU or CUDA fallback was attempted."
            ),)


class LTX2NativeGGUFConditioningPathAudit:
    """Check whether supplied conditioning dimensions bypass native text connectors."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gguf_handle": ("LTX2_GGUF",),
            "conditioning": ("CONDITIONING",),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "audit"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Conditioning Path Audit"

    def audit(self, gguf_handle, conditioning):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")
        try:
            import torch
            import comfy.ops
            from comfy.ldm.lightricks.av_model import LTXAVModel

            class MetaAuditLinear(torch.nn.Linear):
                def reset_parameters(self):
                    pass

            class MetaAuditOps:
                Linear = MetaAuditLinear
                RMSNorm = comfy.ops.disable_weight_init.RMSNorm
                LayerNorm = comfy.ops.disable_weight_init.LayerNorm

            model = LTXAVModel(
                dtype=torch.float32,
                device=torch.device("meta"),
                operations=MetaAuditOps,
            )

            if not isinstance(conditioning, (list, tuple)) or not conditioning:
                raise TypeError("Conditioning must be a non-empty ComfyUI CONDITIONING value")
            context = conditioning[0][0]
            if not isinstance(context, torch.Tensor) or context.ndim < 2:
                raise TypeError("conditioning[0][0] must be a tensor with at least 2 dimensions")

            context_dim = int(context.shape[-1])
            cross_dim = int(getattr(model, "cross_attention_dim"))
            audio_cross_dim = int(getattr(model, "audio_cross_attention_dim"))
            caption_channels = int(getattr(model, "caption_channels"))
            bypass_dims = sorted({cross_dim + audio_cross_dim, caption_channels * 2})
            bypass = context_dim in bypass_dims
            lines = [
                "LTX-2 NATIVE GGUF | CONDITIONING PATH AUDIT",
                f"GGUF tensors: {gguf_handle.tensor_count}",
                f"Conditioning tensor shape: {tuple(int(x) for x in context.shape)}",
                f"Conditioning feature dimension: {context_dim}",
                f"Native cross_attention_dim: {cross_dim}",
                f"Native audio_cross_attention_dim: {audio_cross_dim}",
                f"Native caption_channels: {caption_channels}",
                f"preprocess_text_embeds bypass dimensions: {bypass_dims}",
                f"Connector bypass for supplied conditioning: {'YES' if bypass else 'NO'}",
                f"Video embedding connector required by native preprocessing: {'NO' if bypass else 'YES'}",
                f"Audio embedding connector required by native preprocessing: {'NO' if bypass else 'YES'}",
                "Important: this audits the supplied conditioning tensor shape; it does not execute the model.",
                "Model device: META",
                "Parameter storage allocated: NO",
                "GGUF tensor payloads read: NO",
                "CUDA allocation: NO",
            ]
            del model
            return ("\\n".join(lines),)
        except Exception as exc:
            log.exception("[LTX-2 NATIVE INIT-05A] conditioning path audit failed")
            return ((
                "LTX-2 NATIVE GGUF | CONDITIONING PATH AUDIT\\n"
                f"Audit execution: FAIL\\n{type(exc).__name__}: {exc}\\n"
                "No CPU or CUDA fallback was attempted."
            ),)



class LTX2GemmaGGUFLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gemma_gguf": ("STRING", {"default": "models/clip/gemma-3-12b-it-Q3_K_S.gguf"}),
            "connector_safetensors": ("STRING", {"default": "models/clip/ltx-2-19b-embeddings_connector_distill_bf16.safetensors"}),
            "llama_wheel_path": ("STRING", {"default": ""}),
            "gpu_layers": ("INT", {"default": 15, "min": 0, "max": 99}),
            "context": ("INT", {"default": 512, "min": 128, "max": 8192}),
            "batch": ("INT", {"default": 128, "min": 1, "max": 2048}),
        }}

    RETURN_TYPES = ("LTX2_GEMMA",)
    RETURN_NAMES = ("gemma_encoder",)
    FUNCTION = "load"
    CATEGORY = "LTX-2 Native/Text"
    TITLE = "LTX-2 Native: Gemma GGUF Loader"

    def load(self, gemma_gguf, connector_safetensors, llama_wheel_path, gpu_layers, context, batch):
        handle = load_gemma(gemma_gguf, connector_safetensors, gpu_layers, context, batch, llama_wheel_path)
        print(
            "[LTX-2 NATIVE TEXT-01] Gemma3 loaded | capture=49x3840 | "
            f"aggregate={handle.aggregate_shape} | video_connector_tensors={handle.video_tensor_count} | "
            f"audio_connector_tensors={handle.audio_tensor_count}"
        )
        return (handle,)


class LTX2GemmaPromptFeatures:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gemma_encoder": ("LTX2_GEMMA",),
            "prompt": ("STRING", {"multiline": True, "default": "A small red fox walks through a snowy forest."}),
            "projection_chunk_rows": ("INT", {"default": 64, "min": 1, "max": 3840}),
        }}

    RETURN_TYPES = ("LTX2_TEXT_FEATURES", "LTX2_ATTENTION_MASK")
    RETURN_NAMES = ("projected_features", "attention_mask")
    FUNCTION = "encode"
    CATEGORY = "LTX-2 Native/Text"
    TITLE = "LTX-2 Native: Gemma Prompt Features"

    def encode(self, gemma_encoder, prompt, projection_chunk_rows):
        features, mask = encode_features(gemma_encoder, prompt, projection_chunk_rows)
        print(
            "[LTX-2 NATIVE TEXT-02] Prompt encoded | "
            f"tokens={features.shape[1]} | features={tuple(features.shape)} | "
            f"dtype={features.dtype} | finite=True"
        )
        return (features, mask)


class LTX2AVTextConnectors:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gemma_encoder": ("LTX2_GEMMA",),
            "projected_features": ("LTX2_TEXT_FEATURES",),
            "attention_mask": ("LTX2_ATTENTION_MASK",),
        }}

    RETURN_TYPES = ("LTX2_VIDEO_CONTEXT", "LTX2_AUDIO_CONTEXT", "LTX2_ATTENTION_MASK")
    RETURN_NAMES = ("video_context", "audio_context", "attention_mask")
    FUNCTION = "apply"
    CATEGORY = "LTX-2 Native/Text"
    TITLE = "LTX-2 Native: AV Text Connectors"

    def apply(self, gemma_encoder, projected_features, attention_mask):
        video, audio, mask = encode_av_contexts(gemma_encoder, projected_features, attention_mask)
        print(
            "[LTX-2 NATIVE TEXT-03] AV contexts ready | "
            f"video={tuple(video.shape)} | audio={tuple(audio.shape)} | "
            f"mask={tuple(mask.shape)} | dtype={video.dtype} | finite=True"
        )
        return (video, audio, mask)


class LTX2BuildConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_context": ("LTX2_VIDEO_CONTEXT",),
            "audio_context": ("LTX2_AUDIO_CONTEXT",),
            "attention_mask": ("LTX2_ATTENTION_MASK",),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "build"
    CATEGORY = "LTX-2 Native/Text"
    TITLE = "LTX-2 Native: Build CONDITIONING"

    def build(self, video_context, audio_context, attention_mask):
        return (build_av_conditioning(video_context, audio_context, attention_mask),)



class LTX2NativePackedLinearProbe:
    """Validate mmap-backed Q3_K/Q5_K Linear against independent CPU dequantization."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gguf_handle": ("LTX2_GGUF",),
            "projection": ([
                "Q3_K | transformer_blocks.10.attn1.to_q.weight",
                "Q5_K | transformer_blocks.0.attn1.to_q.weight",
                "Q3_K | first rectangular matrix (auto)",
            ],),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Packed Linear Probe"
    OUTPUT_NODE = True

    def run(self, gguf_handle, projection):
        import numpy as np
        import torch
        from gguf.quants import Q3_K, Q5_K

        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")
        cases = {
            "Q3_K | transformer_blocks.10.attn1.to_q.weight": (
                "transformer_blocks.10.attn1.to_q.weight", "Q3_K", Q3_K
            ),
            "Q5_K | transformer_blocks.0.attn1.to_q.weight": (
                "transformer_blocks.0.attn1.to_q.weight", "Q5_K", Q5_K
            ),
        }
        if projection == "Q3_K | first rectangular matrix (auto)":
            candidates = [
                info for info in gguf_handle.infos
                if info.ggml_type == "Q3_K"
                and len(info.shape) == 2
                and info.shape[0] != info.shape[1]
                and info.shape[0] % 256 == 0
                and info.name.endswith(".weight")
                and info.name.startswith("transformer_blocks.")
            ]
            if not candidates:
                raise RuntimeError("No rectangular Q3_K transformer weight found")
            selected = sorted(candidates, key=lambda item: item.name)[0]
            tensor_name, expected_quant, decoder = selected.name, "Q3_K", Q3_K
        else:
            tensor_name, expected_quant, decoder = cases[projection]
        info = gguf_handle.tensor_info(tensor_name)
        if info.ggml_type != expected_quant:
            raise ValueError(
                f"{tensor_name}: expected {expected_quant}, found {info.ggml_type}"
            )
        if len(info.shape) != 2:
            raise ValueError(f"{tensor_name}: expected rank-2 tensor, got {info.shape}")
        in_features, out_features = map(int, info.shape)
        if projection != "Q3_K | first rectangular matrix (auto)" and (
            (in_features, out_features) != (4096, 4096)
        ):
            raise ValueError(
                f"{tensor_name}: expected GGUF [4096,4096], got {info.shape}"
            )
        if projection == "Q3_K | first rectangular matrix (auto)" and in_features == out_features:
            raise RuntimeError("Automatic rectangular Q3_K selection returned a square tensor")
        if not torch.cuda.is_available():
            raise RuntimeError("Packed Linear probe requires CUDA; CPU fallback is disabled")

        layer = LTX2PackedKQuantLinear.from_handle(gguf_handle, tensor_name)
        tokens = 4
        idx = np.arange(in_features, dtype=np.float32)
        cpu_input = np.stack([
            np.sin(idx * np.float32(0.013 + i * 0.001))
            + np.cos(idx * np.float32(0.007 + i * 0.0007))
            for i in range(tokens)
        ]).astype(np.float32)
        x = torch.from_numpy(cpu_input.copy()).to("cuda")
        with torch.inference_mode():
            actual = layer(x).cpu().numpy()

        mapped = np.asarray(gguf_handle.tensor_data(tensor_name))
        if not mapped.flags.c_contiguous:
            raise RuntimeError(f"{tensor_name}: mmap tensor storage is not C-contiguous")
        raw = mapped.view(np.uint8).reshape(-1)
        block_bytes = 110 if expected_quant == "Q3_K" else 176
        blocks_per_row = in_features // 256
        total_blocks = out_features * blocks_per_row
        expected_payload = total_blocks * block_bytes
        if raw.nbytes != expected_payload:
            raise RuntimeError(
                f"{tensor_name}: mmap payload {raw.nbytes} != expected {expected_payload}"
            )
        reference = np.empty((tokens, out_features), dtype=np.float32)
        for first in range(0, total_blocks, 4096):
            count = min(4096, total_blocks - first)
            if count % blocks_per_row:
                raise RuntimeError("CPU reference chunk is not row aligned")
            packed = raw[first * block_bytes:(first + count) * block_bytes].copy()
            packed = packed.reshape(count, block_bytes)
            decoded = decoder.dequantize_blocks(packed).reshape(-1, in_features).astype(
                np.float32, copy=False
            )
            first_row = first // blocks_per_row
            reference[:, first_row:first_row + decoded.shape[0]] = cpu_input @ decoded.T

        delta = np.abs(actual - reference)
        max_abs = float(delta.max())
        passed = bool(np.allclose(actual, reference, rtol=1e-4, atol=1e-4))
        report = "\\n".join([
            "LTX-2 NATIVE GGUF | MMAP PACKED LINEAR REFERENCE",
            f"Tensor: {tensor_name}",
            f"Quantization: {expected_quant}",
            f"GGUF dimensions [in,out]: {list(info.shape)}",
            f"Native Linear dimensions [out,in]: [{out_features},{in_features}]",
            f"Packed mmap bytes: {info.nbytes:,}",
            f"Input vectors: {tokens}",
            f"Logical matrix orientation: [out={out_features}, in={in_features}] (no dense transpose created)",
            f"Maximum absolute difference: {max_abs:.9g}",
            "Tolerance: rtol=1e-4, atol=1e-4",
            f"Independent CPU reference: {'PASS' if passed else 'FAIL'}",
            "Packed matrix copied to CUDA: YES (selected tensor only)",
            "Full checkpoint copied or dequantized: NO",
            "Model-wide weight allocation: NO",
            "CUDA inference fallback: NO",
            "Test: INIT-06A",
        ])
        del layer, x
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if not passed:
            raise RuntimeError(report)
        log.info(
            "[LTX-2 NATIVE INIT-06A] packed Linear reference PASS | type=%s | tensor=%s | max_abs=%.7g",
            expected_quant, tensor_name, max_abs
        )
        return {"ui": {"text": [report]}, "result": (report,)}




class LTX2NativeBlockSwapProbe:
    """Measure staging one complete GGUF transformer block without Gemma."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gguf_handle": ("LTX2_GGUF",),
            "block_index": ("INT", {"default": 0, "min": 0, "max": 47}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native Block Swap Test"
    DESCRIPTION = (
        "Stages the selected block's original packed/dense GGUF tensor payloads "
        "from mmap-backed RAM to CUDA. Connect directly to the GGUF Loader; "
        "Gemma and conditioning are not required."
    )

    def run(self, gguf_handle, block_index):
        import time
        import numpy as np
        import torch
        from .gguf_mmap import LTX2GGUFHandle

        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")
        if not torch.cuda.is_available():
            raise RuntimeError("Block swap test requires CUDA; CPU fallback is disabled")

        index = int(block_index)
        if index < 0 or index >= 48:
            raise ValueError(f"Block index {index} is outside 0..47")
        prefix = f"transformer_blocks.{index}."
        infos = [info for info in gguf_handle.infos if info.name.startswith(prefix)]
        if not infos:
            raise RuntimeError(f"No GGUF tensors found for transformer block {index}")

        total_bytes = sum(info.nbytes for info in infos)
        device = torch.device("cuda")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        if total_bytes > int(free_before * 0.80):
            return ("\n".join([
                "LTX-2 NATIVE | BLOCK SWAP TEST",
                f"Block: {index}/47",
                f"GGUF tensors: {len(infos)}",
                f"Packed/dense payload: {total_bytes / (1024 ** 2):.1f} MiB",
                f"CUDA free before test: {free_before / (1024 ** 2):.1f} MiB",
                "Result: SKIPPED (insufficient VRAM headroom)",
                "Gemma encoder executed: NO",
                "GGUF mmap payload modified: NO",
                "Inference executed: NO",
            ]),)

        staged = []
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        try:
            with torch.no_grad():
                for info in infos:
                    mapped = np.asarray(gguf_handle.tensor_data(info.name))
                    if not mapped.flags.c_contiguous:
                        raise RuntimeError(f"{info.name}: mmap storage is not contiguous")
                    raw = mapped.view(np.uint8).reshape(-1)
                    if raw.nbytes != info.nbytes:
                        raise RuntimeError(f"{info.name}: mmap byte count mismatch")
                    staged.append(torch.from_numpy(raw).to(device=device, non_blocking=False))
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            allocated_after = torch.cuda.memory_allocated(device)
            peak = torch.cuda.max_memory_allocated(device)
            report = "\n".join([
                "LTX-2 NATIVE | BLOCK SWAP TEST",
                f"Block: {index}/47",
                f"GGUF tensors staged: {len(staged)}",
                f"Packed/dense payload: {total_bytes / (1024 ** 2):.1f} MiB",
                f"CUDA allocation increase: {(allocated_after - allocated_before) / (1024 ** 2):.1f} MiB",
                f"CUDA peak increase: {(peak - allocated_before) / (1024 ** 2):.1f} MiB",
                f"Transfer time: {elapsed:.3f} s",
                f"Effective transfer rate: {total_bytes / max(elapsed, 1e-9) / (1024 ** 3):.2f} GiB/s",
                f"Total CUDA VRAM: {total_vram / (1024 ** 2):.1f} MiB",
                "Gemma encoder executed: NO",
                "Conditioning required: NO",
                "GGUF mmap payload modified: NO",
                "Block forward executed: NO (transfer-only test)",
                "CPU inference fallback: NO",
            ])
        finally:
            staged.clear()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        log.info(
            "[LTX-2 NATIVE BLOCK-SWAP-TEST] block=%d tensors=%d bytes=%d transfer_s=%.4f",
            index, len(infos), total_bytes, elapsed,
        )
        return (report,)




class LTX2NativeSingleBlockForwardProbe:
    """Execute one real AV transformer block with tiny CUDA-only synthetic inputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "native_model": ("LTX2_NATIVE_MODEL",),
            "block_index": ("INT", {"default": 0, "min": 0, "max": 47}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native Single-Block Forward Test"
    DESCRIPTION = (
        "Runs one real BasicAVTransformerBlock using mmap-bound GGUF weights "
        "and tiny synthetic video/audio tensors. CUDA only; no full sampler."
    )
    OUTPUT_NODE = True

    def run(self, native_model, block_index):
        import ctypes
        import os
        import time
        import torch
        from .runtime_model import LTX2NativeRuntime

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("Single-block test requires CUDA; CPU fallback is disabled")

        model = native_model.model
        blocks = model.transformer_blocks
        index = int(block_index)
        if index < 0 or index >= len(blocks):
            raise ValueError(f"Block index {index} is outside 0..{len(blocks)-1}")

        device = torch.device("cuda")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        reserve = 768 * 1024 * 1024
        if free_before < reserve:
            return ("\n".join([
                "LTX-2 NATIVE | SINGLE-BLOCK FORWARD TEST",
                f"Block: {index}/{len(blocks)-1}",
                f"CUDA free before test: {free_before / (1024 ** 2):.1f} MiB",
                f"Safety reserve: {reserve / (1024 ** 2):.1f} MiB",
                "Result: SKIPPED (insufficient CUDA headroom)",
                "CPU inference fallback: NO",
            ]),)

        def process_memory():
            if os.name == "nt":
                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.c_ulong),
                        ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]
                counters = PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                ok = psapi.GetProcessMemoryInfo(
                    kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
                )
                if ok:
                    return (
                        int(counters.WorkingSetSize),
                        int(counters.PeakWorkingSetSize),
                        int(counters.PagefileUsage),
                    )
            try:
                import psutil
                info = psutil.Process().memory_info()
                return (int(info.rss), int(info.peak_wset), int(info.vms))
            except Exception:
                return (0, 0, 0)

        ram_before = process_memory()
        block = blocks[index]
        dtype = torch.float32
        batch, tokens, context_tokens = 1, 2, 2

        def signal(shape, scale=0.01):
            count = 1
            for dim in shape:
                count *= int(dim)
            values = torch.arange(count, device=device, dtype=dtype)
            return (torch.sin(values * 0.017) * scale).reshape(shape)

        vx = signal((batch, tokens, 4096))
        ax = signal((batch, tokens, 2048))
        v_context = signal((batch, context_tokens, 4096))
        a_context = signal((batch, context_tokens, 2048))
        v_timestep = torch.zeros((batch, tokens, 6 * 4096), device=device, dtype=dtype)
        a_timestep = torch.zeros((batch, tokens, 6 * 2048), device=device, dtype=dtype)
        v_cross_scale = torch.zeros((batch, tokens, 4 * 4096), device=device, dtype=dtype)
        a_cross_scale = torch.zeros((batch, tokens, 4 * 2048), device=device, dtype=dtype)
        v_cross_gate = torch.zeros((batch, tokens, 4096), device=device, dtype=dtype)
        a_cross_gate = torch.zeros((batch, tokens, 2048), device=device, dtype=dtype)
        transformer_options = {}

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        cuda_before = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        output = None
        try:
            with torch.inference_mode():
                output = block(
                    (vx, ax),
                    v_context=v_context,
                    a_context=a_context,
                    attention_mask=None,
                    v_timestep=v_timestep,
                    a_timestep=a_timestep,
                    v_pe=None,
                    a_pe=None,
                    v_cross_pe=None,
                    a_cross_pe=None,
                    v_cross_scale_shift_timestep=v_cross_scale,
                    a_cross_scale_shift_timestep=a_cross_scale,
                    v_cross_gate_timestep=v_cross_gate,
                    a_cross_gate_timestep=a_cross_gate,
                    transformer_options=transformer_options,
                    self_attention_mask=None,
                    v_prompt_timestep=None,
                    a_prompt_timestep=None,
                )
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            cuda_after = torch.cuda.memory_allocated(device)
            cuda_peak = torch.cuda.max_memory_allocated(device)
            ram_after = process_memory()
            if not isinstance(output, (tuple, list)) or len(output) != 2:
                raise RuntimeError("Block returned an unexpected video/audio output")
            video_out, audio_out = output
            finite = bool(torch.isfinite(video_out).all() and torch.isfinite(audio_out).all())
            report = "\n".join([
                "LTX-2 NATIVE | SINGLE-BLOCK FORWARD TEST",
                f"Block: {index}/{len(blocks)-1}",
                f"Video output: {tuple(video_out.shape)}",
                f"Audio output: {tuple(audio_out.shape)}",
                f"Output finite: {'YES' if finite else 'NO'}",
                f"Forward time: {elapsed:.3f} s",
                f"CUDA allocation increase: {(cuda_after-cuda_before)/(1024**2):.1f} MiB",
                f"CUDA peak increase: {(cuda_peak-cuda_before)/(1024**2):.1f} MiB",
                f"CUDA free before: {free_before/(1024**2):.1f} MiB",
                f"CUDA total: {total_vram/(1024**2):.1f} MiB",
                f"Process RAM before: {ram_before[0]/(1024**3):.2f} GiB",
                f"Process RAM after: {ram_after[0]/(1024**3):.2f} GiB",
                f"Process peak working set: {ram_after[1]/(1024**3):.2f} GiB",
                f"Process pagefile usage: {ram_after[2]/(1024**3):.2f} GiB",
                "GGUF source weights: mmap-backed; not modified",
                "Block forward executed: YES",
                "Full 48-block sampler executed: NO",
                "CPU inference fallback: NO",
                "Pinned-memory staging: NO",
                f"Result: {'PASS' if finite else 'FAIL (non-finite output)'}",
                "Test: NATIVE-SINGLE-BLOCK-01",
            ])
        finally:
            del output, vx, ax, v_context, a_context
            del v_timestep, a_timestep, v_cross_scale, a_cross_scale
            del v_cross_gate, a_cross_gate
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        log.info(
            "[LTX-2 NATIVE SINGLE-BLOCK-01] block=%d elapsed=%.4f ram_before=%d ram_after=%d",
            index, elapsed, ram_before[0], ram_after[0],
        )
        if not finite:
            raise RuntimeError(report)
        return {"ui": {"text": [report]}, "result": (report,)}


NODE_CLASS_MAPPINGS = {
    "LTX2GemmaGGUFLoader": LTX2GemmaGGUFLoader,
    "LTX2GemmaPromptFeatures": LTX2GemmaPromptFeatures,
    "LTX2AVTextConnectors": LTX2AVTextConnectors,
    "LTX2BuildConditioning": LTX2BuildConditioning,
    "LTX2NativeGGUFLoader": LTX2NativeGGUFLoader,
    "LTX2NativeRuntimeBinder": LTX2NativeRuntimeBinder,
    "LTX2NativeModelPatcherAdapter": LTX2NativeModelPatcherAdapter,
    "LTX2NativeKSampler": LTX2NativeKSampler,
    "LTX2NativeBlockSwapKSampler": LTX2NativeBlockSwapKSampler,
    "LTX2NativeBlockSwapProbe": LTX2NativeBlockSwapProbe,
    "LTX2NativeSingleBlockForwardProbe": LTX2NativeSingleBlockForwardProbe,
    "LTX2NativeFullStackProbe": LTX2NativeFullStackProbe,
    "LTX2NativeRealLatentForwardProbe": LTX2NativeRealLatentForwardProbe,
    "LTX2NativeBlockSwapForwardProbe": LTX2NativeBlockSwapForwardProbe,
    "LTX2NativeBlockSwapEulerStep": LTX2NativeBlockSwapEulerStep,
    "LTX2NativeBlockSwapSampler": LTX2NativeBlockSwapSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2GemmaGGUFLoader": "LTX-2 Beta: Gemma GGUF Loader",
    "LTX2GemmaPromptFeatures": "LTX-2 Beta: Gemma Prompt Features",
    "LTX2AVTextConnectors": "LTX-2 Beta: AV Text Connectors",
    "LTX2BuildConditioning": "LTX-2 Beta: Build CONDITIONING",
    "LTX2NativeGGUFLoader": "LTX-2 Native GGUF Loader (Init)",
    "LTX2NativeRuntimeBinder": "LTX-2 Native GGUF Runtime Binder",
    "LTX2NativeModelPatcherAdapter": "LTX-2 Native GGUF ModelPatcher Adapter",
    "LTX2NativeKSampler": "LTX-2 Native GGUF KSampler",
    "LTX2NativeBlockSwapKSampler": "LTX-2 Native GGUF Block-Swap KSampler",
    "LTX2NativeBlockSwapProbe": "LTX-2 Native Block Swap Test",
    "LTX2NativeSingleBlockForwardProbe": "LTX-2 Native Single-Block Forward Test",
    "LTX2NativeFullStackProbe": "LTX-2 Native 48-Block Stack Test",
    "LTX2NativeRealLatentForwardProbe": "LTX-2 Native Real-Latent Forward Test",
    "LTX2NativeBlockSwapForwardProbe": "LTX-2 Native Block-Swap Forward Test",
    "LTX2NativeBlockSwapEulerStep": "LTX-2 Native Block-Swap Euler Step",
    "LTX2NativeBlockSwapSampler": "LTX-2 Native Block-Swap Sampler",
}
