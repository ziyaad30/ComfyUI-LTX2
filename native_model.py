"""Native LTXAV model assembly compatibility audit.

This stage constructs ComfyUI's real LTXAV module tree on the meta device,
then proves that each Linear weight has a compatible GGUF tensor descriptor.
It deliberately does not read payloads or allocate model weights.
"""
from __future__ import annotations


class LTX2NativeModelAssemblyAudit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gguf_handle": ("LTX2_GGUF",), "conditioning": ("CONDITIONING",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "audit"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Model Assembly Audit"
    DESCRIPTION = (
        "Builds the installed native LTXAV module tree on meta and checks "
        "every Linear weight against the GGUF tensor directory. No payloads "
        "or model weights are loaded."
    )

    def audit(self, gguf_handle, conditioning):
        from .gguf_mmap import LTX2GGUFHandle

        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")

        import torch
        import comfy.ops
        from collections import Counter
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

        try:
            conditioning_dim = int(conditioning[0][0].shape[-1])
        except Exception as exc:
            del model
            raise ValueError("Expected ComfyUI CONDITIONING with tensor at conditioning[0][0]") from exc

        caption_channels = int(getattr(model, "caption_channels", 3840))
        connector_bypass_dims = {caption_channels * 2, 6144}
        connector_bypassed = conditioning_dim in connector_bypass_dims

        infos = gguf_handle.tensor_map
        state = model.state_dict()
        linear_modules = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        ]

        linear_ok = []
        linear_bad = []
        linear_bypassed = []
        linear_types = Counter()
        linear_bias_missing = []
        for module_name, module in linear_modules:
            weight_name = f"{module_name}.weight" if module_name else "weight"
            entry = infos.get(weight_name)
            if entry is None:
                if connector_bypassed and (module_name.startswith("audio_embeddings_connector.") or module_name.startswith("video_embeddings_connector.")):
                    linear_bypassed.append(weight_name)
                    continue
                linear_bad.append((weight_name, "missing"))
                continue
            info = entry[1]
            expected = tuple(int(v) for v in module.weight.shape)
            gguf_shape = tuple(int(v) for v in info.shape)
            if len(expected) != 2 or gguf_shape != tuple(reversed(expected)):
                linear_bad.append((weight_name, f"shape {gguf_shape} != GGUF [in,out] for native {expected}"))
                continue
            if info.ggml_type not in ("Q3_K", "Q5_K", "F32", "BF16"):
                linear_bad.append((weight_name, f"unsupported type {info.ggml_type}"))
                continue
            linear_ok.append(weight_name)
            linear_types[info.ggml_type] += 1
            if module.bias is not None:
                bias_name = f"{module_name}.bias" if module_name else "bias"
                if bias_name not in infos:
                    linear_bias_missing.append(bias_name)

        state_matched = 0
        state_native_only = []
        state_bypassed = []
        state_shape_bad = []
        for name, tensor in state.items():
            entry = infos.get(name)
            if entry is None:
                if connector_bypassed and (name.startswith("audio_embeddings_connector.") or name.startswith("video_embeddings_connector.")):
                    state_bypassed.append(name)
                else:
                    state_native_only.append(name)
                continue
            info = entry[1]
            expected = tuple(int(v) for v in tensor.shape)
            actual = tuple(int(v) for v in info.shape)
            if actual != expected and not (
                len(expected) == 2 and actual == tuple(reversed(expected))
            ):
                state_shape_bad.append((name, actual, expected))
            else:
                state_matched += 1

        blocks = len(getattr(model, "transformer_blocks", []))
        passed = (
            len(linear_ok) + len(linear_bypassed) == len(linear_modules)
            and not linear_bad
            and not linear_bias_missing
            and not state_shape_bad
            and not state_native_only
            and state_matched == len(infos)
        )

        lines = [
            "LTX-2 NATIVE GGUF | MODEL ASSEMBLY AUDIT",
            f"GGUF tensors: {gguf_handle.tensor_count}",
            f"Native LTXAV transformer blocks: {blocks}",
            f"Native Linear modules: {len(linear_modules)}",
            f"Conditioning feature dimension: {conditioning_dim}",
            f"Embedding connector bypass active: {'YES' if connector_bypassed else 'NO'}",
            f"Linear weights mapped to GGUF: {len(linear_ok)}",
            f"Linear weights bypassed by conditioning: {len(linear_bypassed)}",
            f"Linear weights by type: {dict(sorted(linear_types.items()))}",
            f"Linear mappings missing/invalid: {len(linear_bad)}",
            f"Required Linear biases missing: {len(linear_bias_missing)}",
            f"Native state entries matched: {state_matched}/{len(state)}",
            f"Native-only state entries: {len(state_native_only)}",
            f"Connector state entries bypassed: {len(state_bypassed)}",
            f"Matched state shape incompatibilities: {len(state_shape_bad)}",
            f"GGUF tensors not represented in native state: {len(infos) - state_matched}",
            f"Native LTXAV assembly compatibility: {'PASS' if passed else 'FAIL'}",
            "Model device: META",
            "Parameter storage allocated: NO",
            "GGUF tensor payloads read: NO",
            "CUDA allocation: NO",
            "Inference executed: NO",
            "Test: INIT-06B",
        ]
        if linear_bypassed:
            lines.append("Bypassed connector Linear weights (first 12):")
            lines.extend(f"  {name}" for name in linear_bypassed[:12])
        if linear_bad:
            lines.append("Linear mapping issues (first 12):")
            lines.extend(f"  {name}: {reason}" for name, reason in linear_bad[:12])
        if linear_bias_missing:
            lines.append("Missing Linear biases (first 12):")
            lines.extend(f"  {name}" for name in linear_bias_missing[:12])
        if state_shape_bad:
            lines.append("State shape issues (first 12):")
            lines.extend(
                f"  {name}: GGUF={actual}, native={expected}"
                for name, actual, expected in state_shape_bad[:12]
            )
        if state_bypassed:
            lines.append("Bypassed connector state entries (first 12):")
            lines.extend(f"  {name}" for name in state_bypassed[:12])
        if state_native_only:
            lines.append("Native-only entries (first 12):")
            lines.extend(f"  {name}" for name in state_native_only[:12])

        del model
        if not passed:
            raise RuntimeError("\n".join(lines))
        return ("\n".join(lines),)
