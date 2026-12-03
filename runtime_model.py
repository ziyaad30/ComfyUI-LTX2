"""Mmap-backed LTXAV runtime model binding for Q3_K/Q5_K checkpoints."""
from __future__ import annotations


class LTX2NativeRuntime:
    """Container retaining the bound native model and its source GGUF mmap."""

    def __init__(self, model, handle, report):
        self.model = model
        self.handle = handle
        self.report = report


class LTX2WorkingSetTrimmer:
    """Trim pageable CPU working-set pages after completed LTXAV blocks on Windows."""

    def __init__(self, interval=15):
        import threading
        self.interval = max(1, min(48, int(interval)))
        self.completed = 0
        self.lock = threading.Lock()
        self.trim_count = 0
        self.last_error = None

    def __call__(self, module, inputs, output):
        with self.lock:
            self.completed += 1
            if self.completed % self.interval:
                return
            self.trim()

    def trim(self):
        import gc
        import os
        gc.collect()
        if os.name != "nt":
            self.last_error = "Windows working-set trim unavailable on this platform"
            return False
        try:
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = kernel32.GetCurrentProcess()
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            psapi.EmptyWorkingSet.restype = ctypes.c_int
            if not psapi.EmptyWorkingSet(process):
                code = ctypes.get_last_error()
                raise OSError(code, ctypes.FormatError(code))
            self.trim_count += 1
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False


def _make_operations(torch, comfy_ops):
    class LTX2RuntimeLinear(comfy_ops.manual_cast.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Module.__init__(self)
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
            self.comfy_cast_weights = True
            self.weight_function = []
            self.bias_function = []
            self._combined_linear = None
            self._ltx2_quant_type = None
            self._ltx2_tensor_name = None
            self.weight_comfy_model_dtype = dtype
            self.bias_comfy_model_dtype = dtype

        def reset_parameters(self):
            return None

        def forward(self, input):
            if input.device.type != "cuda":
                raise RuntimeError("LTX-2 native runtime Linear requires CUDA; CPU inference is disabled")
            if self.weight is None:
                raise RuntimeError(f"Unbound LTX-2 Linear: {self._ltx2_tensor_name}")
            if self._ltx2_quant_type is not None:
                if self.weight_function or self.bias_function:
                    raise RuntimeError("LoRA/weight patches on packed K-quant Linear are not supported yet")
                with comfy_ops.CastBiasWeightContext(
                    self, input, dtype=torch.uint8, bias_dtype=input.dtype, offloadable=True
                ) as (packed, bias):
                    if packed.device.type != "cuda" or packed.dtype != torch.uint8:
                        raise RuntimeError("Packed K-quant weights were not cast to CUDA uint8")
                    from .kquant_kernels import _fused_kquant_linear
                    from .quant_linear import FORMATS
                    quant_kind, block_bytes = FORMATS[self._ltx2_quant_type]
                    x = input.reshape(-1, self.in_features).to(dtype=torch.float32).contiguous()
                    output = torch.empty(
                        (x.shape[0], self.out_features), device=input.device, dtype=torch.float32
                    )
                    _fused_kquant_linear(
                        packed.contiguous(), x, output, self.out_features, self.in_features,
                        self.in_features // 256, quant_kind, block_bytes
                    )
                    if bias is not None:
                        output.add_(bias.to(dtype=torch.float32))
                    return output.reshape(*input.shape[:-1], self.out_features).to(dtype=input.dtype)
            with comfy_ops.CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.linear(input, weight, bias)

    class LTX2RuntimeOps(comfy_ops.manual_cast):
        Linear = LTX2RuntimeLinear

    return LTX2RuntimeOps, LTX2RuntimeLinear


def _module_and_leaf(model, dotted_name):
    parts = dotted_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _mapped_tensor(handle, name, target_shape, torch, np):
    info = handle.tensor_info(name)
    if info.ggml_type not in ("F32", "BF16"):
        raise ValueError(f"{name}: expected dense F32/BF16 tensor, got {info.ggml_type}")
    count = 1
    for dim in target_shape:
        count *= int(dim)
    itemsize = 4 if info.ggml_type == "F32" else 2
    if info.nbytes != count * itemsize:
        raise ValueError(f"{name}: {info.nbytes} bytes do not match target shape {target_shape}")
    if len(info.shape) == 2 and len(target_shape) == 2:
        if info.shape not in (tuple(target_shape), tuple(reversed(target_shape))):
            raise ValueError(f"{name}: GGUF shape {info.shape} incompatible with native {target_shape}")
    elif info.shape != tuple(target_shape):
        raise ValueError(f"{name}: GGUF shape {info.shape} incompatible with native {target_shape}")
    mapped = np.asarray(handle.tensor_data(name))
    if not mapped.flags.c_contiguous:
        raise RuntimeError(f"{name}: mmap tensor storage is not C-contiguous")
    raw = mapped.view(np.uint8).reshape(-1)
    if raw.nbytes != info.nbytes:
        raise RuntimeError(f"{name}: mmap byte view size mismatch")
    base = torch.from_numpy(raw)
    value = base.view(torch.float32 if info.ggml_type == "F32" else torch.bfloat16)
    return value.reshape(tuple(target_shape))


def bind_native_model(handle, conditioning, *, model_dtype=None, trim_interval_blocks=15):
    """Build real LTXAVModel and bind all checkpoint tensors as read-only mmap views."""
    import warnings
    import numpy as np
    import torch
    import comfy.ops
    from .gguf_mmap import LTX2GGUFHandle
    from .quant_linear import FORMATS
    from comfy.ldm.lightricks.av_model import LTXAVModel

    if not isinstance(handle, LTX2GGUFHandle):
        raise TypeError("Input is not an LTX2_GGUF handle")
    try:
        conditioning_dim = int(conditioning[0][0].shape[-1])
    except Exception as exc:
        raise ValueError("Expected CONDITIONING tensor at conditioning[0][0]") from exc

    dtype = torch.float32 if model_dtype is None else model_dtype
    Ops, RuntimeLinear = _make_operations(torch, comfy.ops)
    model = LTXAVModel(dtype=dtype, device=torch.device("meta"), operations=Ops)

    caption_channels = int(getattr(model, "caption_channels", 3840))
    bypass_dims = {caption_channels * 2, 6144}
    if conditioning_dim not in bypass_dims:
        raise ValueError(
            f"Conditioning dimension {conditioning_dim} does not bypass the native embedding connectors; "
            "this checkpoint has no connector weights."
        )

    # This conditioning is already connector-processed; removing the unused
    # modules also removes their 58 intentionally absent meta parameters.
    model.video_embeddings_connector = torch.nn.Identity()
    model.audio_embeddings_connector = torch.nn.Identity()

    linear_by_weight = {}
    for module_name, module in model.named_modules():
        if isinstance(module, RuntimeLinear):
            name = f"{module_name}.weight" if module_name else "weight"
            linear_by_weight[name] = module
            module._ltx2_tensor_name = name

    native_state = model.state_dict()
    bound = []
    type_counts = {"Q3_K": 0, "Q5_K": 0, "F32": 0, "BF16": 0}
    quant_count = 0
    expected_names = set(handle.tensor_map)

    # Tensor payload arrays remain backed by GGUFReader's read-only mmap.
    # Parameter wrappers are metadata objects; they do not clone payloads.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        for name, info in ((item.name, item) for item in handle.infos):
            if name in linear_by_weight and info.ggml_type in ("Q3_K", "Q5_K"):
                module = linear_by_weight[name]
                in_features, out_features = int(module.in_features), int(module.out_features)
                qtype, block_bytes = FORMATS[info.ggml_type]
                if info.shape not in ((in_features, out_features), (out_features, in_features)):
                    raise ValueError(f"{name}: GGUF shape {info.shape} incompatible with Linear {out_features}x{in_features}")
                if in_features % 256:
                    raise ValueError(f"{name}: K-quant input width {in_features} is not 256-aligned")
                expected_bytes = out_features * (in_features // 256) * block_bytes
                if info.nbytes != expected_bytes:
                    raise ValueError(f"{name}: packed bytes {info.nbytes} != expected {expected_bytes}")
                mapped = np.asarray(handle.tensor_data(name))
                if not mapped.flags.c_contiguous:
                    raise RuntimeError(f"{name}: mmap tensor storage is not C-contiguous")
                raw = mapped.view(np.uint8).reshape(-1)
                packed = torch.from_numpy(raw)
                module.weight = torch.nn.Parameter(packed, requires_grad=False)
                module._ltx2_quant_type = info.ggml_type
                module._ltx2_tensor_name = name
                quant_count += 1
                type_counts[info.ggml_type] += 1
            else:
                if name in linear_by_weight:
                    module = linear_by_weight[name]
                    target_shape = (module.out_features, module.in_features)
                    parent, leaf = module, "weight"
                elif name.endswith(".bias"):
                    module_name = name[:-5]
                    module = dict(model.named_modules()).get(module_name)
                    if isinstance(module, RuntimeLinear):
                        target_shape = (module.out_features,)
                        parent, leaf = module, "bias"
                    else:
                        target = native_state.get(name)
                        if target is None:
                            raise KeyError(f"No native parameter for GGUF tensor {name}")
                        target_shape = tuple(target.shape)
                        parent, leaf = _module_and_leaf(model, name)
                else:
                    target = native_state.get(name)
                    if target is None:
                        raise KeyError(f"No native parameter/buffer for GGUF tensor {name}")
                    target_shape = tuple(target.shape)
                    parent, leaf = _module_and_leaf(model, name)

                value = _mapped_tensor(handle, name, target_shape, torch, np)
                if leaf in parent._buffers:
                    parent._buffers[leaf] = value
                else:
                    setattr(parent, leaf, torch.nn.Parameter(value, requires_grad=False))
                type_counts[info.ggml_type] += 1
            bound.append(name)

    actual_state = model.state_dict()
    actual_names = set(actual_state)
    missing = sorted(expected_names - actual_names)
    unexpected = sorted(actual_names - expected_names)
    meta_params = [name for name, param in model.named_parameters() if param is not None and param.is_meta]
    if missing or unexpected or meta_params:
        raise RuntimeError(
            "Runtime binding validation failed: "
            f"missing={len(missing)}, unexpected={len(unexpected)}, meta_parameters={len(meta_params)}; "
            f"missing_examples={missing[:5]}, meta_examples={meta_params[:5]}"
        )
    if len(bound) != handle.tensor_count or len(bound) != 3510:
        raise RuntimeError(f"Bound tensor count {len(bound)} != GGUF tensor count {handle.tensor_count}")

    model._ltx2_gguf_handle = handle
    model._ltx2_conditioning_dim = conditioning_dim
    model._ltx2_bound_tensor_count = len(bound)
    # Release pageable GGUF-backed working-set pages during the real 48-block
    # forward, not merely after an entire denoising pass has completed.
    trim_interval_blocks = max(1, min(48, int(trim_interval_blocks)))
    trimmer = LTX2WorkingSetTrimmer(interval=trim_interval_blocks)
    model._ltx2_working_set_trimmer = trimmer
    model._ltx2_block_trim_hooks = [
        block.register_forward_hook(trimmer) for block in model.transformer_blocks
    ]
    model._ltx2_quantized_linear_count = quant_count
    model._ltx2_runtime_linear_class = RuntimeLinear
    report = "\n".join([
        "LTX-2 NATIVE GGUF | RUNTIME WEIGHT BINDING",
        f"GGUF tensors bound: {len(bound)}/{handle.tensor_count}",
        f"Native transformer blocks: {len(model.transformer_blocks)}",
        f"Native Linear modules: {len(linear_by_weight)}",
        f"Conditioning feature dimension: {conditioning_dim}",
        "Video/audio embedding connectors: bypassed (already-processed CONDITIONING)",
        f"Packed K-quant Linear weights: {quant_count}",
        f"Tensor types: {type_counts}",
        f"Native state entries after binding: {len(actual_state)}",
        f"Unbound GGUF tensors: {len(missing)}",
        f"Unexpected native state entries: {len(unexpected)}",
        f"Remaining meta parameters: {len(meta_params)}",
        "GGUF payload copy: NO",
        "Full checkpoint RAM copy: NO",
        "CUDA weight allocation: NO",
        f"Block memory trim: Windows process working set every {trim_interval_blocks} completed blocks",
        "Inference executed: NO",
        "Test: INIT-06C",
    ])
    return LTX2NativeRuntime(model, handle, report)


class LTX2NativeRuntimeBinder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gguf_handle": ("LTX2_GGUF",),
            "conditioning": ("CONDITIONING",),
            "trim_interval_blocks": ("INT", {"default": 15, "min": 1, "max": 48, "step": 1}),
        }}

    RETURN_TYPES = ("LTX2_NATIVE_MODEL", "STRING")
    RETURN_NAMES = ("native_model", "report")
    FUNCTION = "bind"
    CATEGORY = "LTX-2 Native/Loaders"
    TITLE = "LTX-2 Native GGUF Runtime Binder"
    DESCRIPTION = "Binds all GGUF weights into ComfyUI's native LTXAV module tree as read-only mmap-backed CPU parameters. No payload copies or CUDA allocation."

    def bind(self, gguf_handle, conditioning, trim_interval_blocks):
        runtime = bind_native_model(
            gguf_handle, conditioning, trim_interval_blocks=trim_interval_blocks
        )
        return (runtime, runtime.report)


class LTX2NativeBoundLinearProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "native_model": ("LTX2_NATIVE_MODEL",),
            "projection": ([
                "Q3_K | transformer_blocks.10.attn1.to_q.weight",
                "Q5_K | transformer_blocks.0.attn1.to_q.weight",
                "BF16 | adaln_single.emb.timestep_embedder.linear_1.weight",
            ],),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Bound Linear Probe"

    def run(self, native_model, projection):
        import numpy as np
        import torch
        from .quant_linear import LTX2PackedKQuantLinear, LTX2DenseLinear

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        choices = {
            "Q3_K | transformer_blocks.10.attn1.to_q.weight": "transformer_blocks.10.attn1.to_q.weight",
            "Q5_K | transformer_blocks.0.attn1.to_q.weight": "transformer_blocks.0.attn1.to_q.weight",
            "BF16 | adaln_single.emb.timestep_embedder.linear_1.weight": "adaln_single.emb.timestep_embedder.linear_1.weight",
        }
        name = choices[projection]
        parent, leaf = _module_and_leaf(native_model.model, name)
        module = parent
        if not torch.cuda.is_available():
            raise RuntimeError("Bound Linear probe requires CUDA; CPU fallback is disabled")
        info = native_model.handle.tensor_info(name)
        in_features = int(module.in_features)
        idx = np.arange(in_features, dtype=np.float32)
        values = np.stack([
            np.sin(idx * np.float32(0.013 + i * 0.001))
            + np.cos(idx * np.float32(0.007 + i * 0.0007))
            for i in range(4)
        ]).astype(np.float32)
        x = torch.from_numpy(values).to("cuda")
        torch.cuda.synchronize()
        with torch.inference_mode():
            actual = module(x).float()
            if info.ggml_type in ("Q3_K", "Q5_K"):
                reference_layer = LTX2PackedKQuantLinear.from_handle(native_model.handle, name)
                bias = None if module.bias is None else module.bias.to(device="cuda", dtype=torch.float32)
                expected = reference_layer(x, bias=bias)
            else:
                bias_name = name[:-6] + "bias" if module.bias is not None else None
                reference_layer = LTX2DenseLinear.from_handle(
                    native_model.handle, name, bias_name=bias_name, device="cpu"
                )
                reference_weight = reference_layer.weight.to(device="cuda", dtype=torch.float32)
                reference_bias = None if reference_layer.bias is None else reference_layer.bias.to(
                    device="cuda", dtype=torch.float32
                )
                expected = torch.nn.functional.linear(x, reference_weight, reference_bias)
            torch.cuda.synchronize()
            delta = (actual - expected).abs()
            max_abs = float(delta.max().item())
            passed = bool(torch.allclose(actual, expected, rtol=1e-4, atol=1e-4))
        report = "\n".join([
            "LTX-2 NATIVE GGUF | BOUND LINEAR PROBE",
            f"Tensor: {name}",
            f"Quantization: {info.ggml_type}",
            f"Input shape: {tuple(x.shape)}",
            f"Output shape: {tuple(actual.shape)}",
            f"Maximum absolute difference: {max_abs:.9g}",
            "Tolerance: rtol=1e-4, atol=1e-4",
            f"Bound module vs independent loader: {'PASS' if passed else 'FAIL'}",
            "Source weight: CPU mmap-backed parameter",
            "Selected weight staged to CUDA for this forward: YES",
            "Full checkpoint copied/dequantized: NO",
            "Test: INIT-06C",
        ])
        del actual, expected, reference_layer, x
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if not passed:
            raise RuntimeError(report)
        return (report,)




class LTX2NativeFullStackProbe:
    """Execute all 48 native LTXAV blocks sequentially with tiny synthetic inputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"native_model": ("LTX2_NATIVE_MODEL",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native 48-Block Stack Test"
    DESCRIPTION = (
        "Runs all 48 real ComfyUI BasicAVTransformerBlocks sequentially. "
        "Each mmap-backed Linear weight is staged only for its forward. "
        "Tiny CUDA-only synthetic inputs; no CPU fallback."
    )
    OUTPUT_NODE = True

    def run(self, native_model):
        import time
        import torch
        import comfy.utils

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("NATIVE-48-BLOCK-01 requires CUDA; CPU fallback is disabled")

        model = native_model.model
        blocks = model.transformer_blocks
        if len(blocks) != 48:
            raise RuntimeError(f"Expected 48 native transformer blocks, got {len(blocks)}")

        device = torch.device("cuda")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        reserve = 512 * 1024 * 1024
        if free_before < reserve:
            return {"ui": {"text": ["\n".join([
                "LTX-2 NATIVE | 48-BLOCK STACK TEST",
                f"CUDA free before: {free_before / (1024 ** 2):.1f} MiB",
                f"Safety reserve: {reserve / (1024 ** 2):.1f} MiB",
                "Result: SKIPPED (insufficient CUDA headroom)",
                "CPU inference fallback: NO",
                "Test: NATIVE-48-BLOCK-01",
            ])]}, "result": ("SKIPPED",)}

        def process_memory():
            try:
                import psutil
                info = psutil.Process().memory_info()
                return int(info.rss), int(getattr(info, "peak_wset", info.rss)), int(info.vms)
            except Exception:
                return 0, 0, 0

        ram_before = process_memory()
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

        args = {
            "v_context": v_context,
            "a_context": a_context,
            "attention_mask": None,
            "v_timestep": v_timestep,
            "a_timestep": a_timestep,
            "v_pe": None,
            "a_pe": None,
            "v_cross_pe": None,
            "a_cross_pe": None,
            "v_cross_scale_shift_timestep": v_cross_scale,
            "a_cross_scale_shift_timestep": a_cross_scale,
            "v_cross_gate_timestep": v_cross_gate,
            "a_cross_gate_timestep": a_cross_gate,
            "transformer_options": {},
            "self_attention_mask": None,
            "v_prompt_timestep": None,
            "a_prompt_timestep": None,
        }

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        cuda_before = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        progress = comfy.utils.ProgressBar(len(blocks))
        completed = 0
        finite = False
        report = ""
        try:
            with torch.inference_mode():
                for index, block in enumerate(blocks):
                    vx, ax = block((vx, ax), **args)
                    torch.cuda.synchronize(device)
                    completed = index + 1
                    progress.update_absolute(completed, len(blocks))
                    if completed % 8 == 0:
                        if not bool(torch.isfinite(vx).all().item() and torch.isfinite(ax).all().item()):
                            raise RuntimeError(f"Non-finite AV output after block {completed}")

            torch.cuda.synchronize(device)
            finite = bool(torch.isfinite(vx).all().item() and torch.isfinite(ax).all().item())
            if tuple(vx.shape) != (batch, tokens, 4096):
                raise RuntimeError(f"Unexpected final video shape: {tuple(vx.shape)}")
            if tuple(ax.shape) != (batch, tokens, 2048):
                raise RuntimeError(f"Unexpected final audio shape: {tuple(ax.shape)}")
            if not finite:
                raise RuntimeError("48-block stack returned NaN or Inf values")

            elapsed = time.perf_counter() - started
            cuda_peak = torch.cuda.max_memory_allocated(device)
            ram_after = process_memory()
            report = "\n".join([
                "LTX-2 NATIVE | 48-BLOCK STACK TEST",
                f"Blocks executed: {completed}/48",
                f"Video output: {tuple(vx.shape)}",
                f"Audio output: {tuple(ax.shape)}",
                f"Outputs finite: {'YES' if finite else 'NO'}",
                f"Forward time: {elapsed:.2f} s",
                f"CUDA allocation increase: {(torch.cuda.memory_allocated(device) - cuda_before) / (1024 ** 2):.1f} MiB",
                f"CUDA peak increase: {(cuda_peak - cuda_before) / (1024 ** 2):.1f} MiB",
                f"CUDA free before: {free_before / (1024 ** 2):.1f} MiB",
                f"CUDA total: {total_vram / (1024 ** 2):.1f} MiB",
                f"Process RAM before: {ram_before[0] / (1024 ** 3):.2f} GiB",
                f"Process RAM after: {ram_after[0] / (1024 ** 3):.2f} GiB",
                f"Process peak working set: {ram_after[1] / (1024 ** 3):.2f} GiB",
                f"Process pagefile usage: {ram_after[2] / (1024 ** 3):.2f} GiB",
                "Execution: all 48 AV blocks in order; video/audio outputs passed between blocks",
                "GGUF weights: read-only CPU mmap; each selected Linear weight staged for its forward",
                "Whole block/model copied to CUDA: NO",
                "CPU inference fallback: NO",
                "Pinned-memory staging: NO",
                "RoPE/positional embeddings: omitted; synthetic zero timestep modulation",
                "Full sampler/denoising loop: NO",
                "Result: PASS",
                "Test: NATIVE-48-BLOCK-01",
            ])
        finally:
            del vx, ax, v_context, a_context, v_timestep, a_timestep
            del v_cross_scale, a_cross_scale, v_cross_gate, a_cross_gate, args
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2NativeTransformerBlockProbe:
    """Run the real first ComfyUI BasicAVTransformerBlock with mmap-bound GGUF weights."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"native_model": ("LTX2_NATIVE_MODEL",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Transformer Block Probe"
    DESCRIPTION = (
        "Executes the real first native audio/video transformer block using "
        "the bound GGUF weights. CUDA-only, tiny synthetic token inputs."
    )

    def run(self, native_model):
        import torch

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("INIT-07 requires CUDA; CPU fallback is disabled")

        model = native_model.model
        if len(model.transformer_blocks) != 48:
            raise RuntimeError(f"Expected 48 native transformer blocks, got {len(model.transformer_blocks)}")
        block = model.transformer_blocks[0]
        device = torch.device("cuda")
        dtype = torch.float32
        batch, tokens, context_tokens = 1, 2, 2

        def signal(shape, scale=0.01):
            count = 1
            for dim in shape:
                count *= int(dim)
            values = torch.arange(count, device=device, dtype=dtype)
            values = torch.sin(values * 0.017) * scale
            return values.reshape(shape)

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

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        try:
            with torch.inference_mode():
                out_v, out_a = block(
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
                    transformer_options={},
                    self_attention_mask=None,
                    v_prompt_timestep=None,
                    a_prompt_timestep=None,
                )
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(out_v).all().item() and torch.isfinite(out_a).all().item())
            if tuple(out_v.shape) != (batch, tokens, 4096):
                raise RuntimeError(f"Unexpected video output shape: {tuple(out_v.shape)}")
            if tuple(out_a.shape) != (batch, tokens, 2048):
                raise RuntimeError(f"Unexpected audio output shape: {tuple(out_a.shape)}")
            if not finite:
                raise RuntimeError("Native block returned NaN or Inf values")
            peak = torch.cuda.max_memory_allocated(device)
            report = "\n".join([
                "LTX-2 NATIVE GGUF | TRANSFORMER BLOCK FORWARD",
                "Native block: transformer_blocks.0 (ComfyUI BasicAVTransformerBlock)",
                "Executed paths: video self/text attention; audio self/text attention; bidirectional AV cross-attention; video/audio FFN",
                f"Video input/output: {tuple(vx.shape)} -> {tuple(out_v.shape)}",
                f"Audio input/output: {tuple(ax.shape)} -> {tuple(out_a.shape)}",
                f"Video/audio context tokens: {context_tokens}",
                "RoPE/positional embeddings: omitted in this isolated block probe",
                "Timesteps: synthetic zero modulation inputs",
                f"Outputs finite: {finite}",
                f"CUDA allocated before: {before / (1024 ** 2):.1f} MiB",
                f"CUDA peak allocated during probe: {peak / (1024 ** 2):.1f} MiB",
                "GGUF source weights: CPU mmap-backed; selected Linear weights staged per forward",
                "Full checkpoint copied/dequantized: NO",
                "CPU inference fallback: NO",
                "Test: INIT-07",
            ])
        finally:
            del vx, ax, v_context, a_context
            del v_timestep, a_timestep, v_cross_scale, a_cross_scale, v_cross_gate, a_cross_gate
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return (report,)



class LTX2NativeFullModelForwardProbe:
    """Exercise the complete native LTXAVModel.forward path with tiny synthetic AV latents."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"native_model": ("LTX2_NATIVE_MODEL",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native GGUF Full Model Forward Probe"
    DESCRIPTION = (
        "Runs the actual ComfyUI LTXAVModel.forward path: video/audio patchification, "
        "timestep/AdaLN, text context preparation, RoPE, all 48 AV blocks, and output projections."
    )

    def run(self, native_model):
        import time
        import torch

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("INIT-09 requires CUDA; CPU fallback is disabled")

        model = native_model.model
        if len(model.transformer_blocks) != 48:
            raise RuntimeError(f"Expected 48 native transformer blocks, got {len(model.transformer_blocks)}")
        if int(getattr(model, "_ltx2_conditioning_dim", 0)) != 7680:
            raise RuntimeError("INIT-09 probe requires the audited 7680-wide processed AV conditioning path")

        device = torch.device("cuda")
        dtype = torch.float32
        batch = 1
        context_tokens = 2

        def signal(shape, scale=0.01):
            count = 1
            for dim in shape:
                count *= int(dim)
            values = torch.arange(count, device=device, dtype=dtype)
            return (torch.sin(values * 0.017) + torch.cos(values * 0.009)) .mul_(scale).reshape(shape)

        # Native LTXAV input convention: [video latent, audio latent].
        # One latent video patch and one audio patch keep the diagnostic small.
        video = signal((batch, 128, 1, 1, 1))
        audio = signal((batch, 8, 1, 16))
        context = signal((batch, context_tokens, 7680), scale=0.001)
        video_timestep = torch.full((batch, 1), 0.5, device=device, dtype=dtype)
        audio_timestep = torch.full((batch, 1), 0.5, device=device, dtype=dtype)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = model(
                    [video, audio],
                    (video_timestep, audio_timestep),
                    context,
                    attention_mask=None,
                    frame_rate=24,
                    transformer_options={},
                )
            torch.cuda.synchronize()

            if not isinstance(output, (list, tuple)) or len(output) != 2:
                raise RuntimeError(
                    "Native LTXAV forward did not return [video, audio] latents; "
                    f"got {type(output).__name__}"
                )
            out_video, out_audio = output
            expected_video = (batch, 128, 1, 1, 1)
            expected_audio = (batch, 8, 1, 16)
            if tuple(out_video.shape) != expected_video:
                raise RuntimeError(f"Unexpected video latent output: {tuple(out_video.shape)} != {expected_video}")
            if tuple(out_audio.shape) != expected_audio:
                raise RuntimeError(f"Unexpected audio latent output: {tuple(out_audio.shape)} != {expected_audio}")
            finite = bool(torch.isfinite(out_video).all().item() and torch.isfinite(out_audio).all().item())
            if not finite:
                raise RuntimeError("Native LTXAVModel.forward returned NaN or Inf values")

            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device)
            report = "\n".join([
                "LTX-2 NATIVE GGUF | FULL LTXAV MODEL FORWARD",
                "Native entry point: LTXAVModel.forward (ComfyUI)",
                "Video input latent: " + str(tuple(video.shape)),
                "Audio input latent: " + str(tuple(audio.shape)),
                "Processed AV context: " + str(tuple(context.shape)),
                "Executed native stages: video/audio patchification; timestep and AdaLN preparation; AV context split/projection; video/audio RoPE; 48 AV transformer blocks; video/audio output projection and unpatchification",
                f"Transformer blocks: {len(model.transformer_blocks)}/48",
                f"Video output latent: {tuple(out_video.shape)}",
                f"Audio output latent: {tuple(out_audio.shape)}",
                f"Outputs finite: {finite}",
                f"Forward time: {elapsed:.2f} s",
                f"CUDA allocated before: {allocated_before / (1024 ** 2):.1f} MiB",
                f"CUDA peak allocated: {peak / (1024 ** 2):.1f} MiB",
                "GGUF weights: CPU mmap-backed; selected Linear weights staged per forward",
                "Full checkpoint copied/dequantized: NO",
                "CPU inference fallback: NO",
                "Test: INIT-09",
            ])
        finally:
            if "output" in locals():
                del output
            del video, audio, context, video_timestep, audio_timestep
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return (report,)





class LTX2NativeBlockSwapController:
    """Stage one complete native transformer block from mmap-backed CPU to CUDA."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.handles = []
        self.cpu_parameters = []
        self.cpu_buffers = []
        self.completed = 0
        self._active_bytes = 0
        self.peak_staged_bytes = 0
        self._active = False

    def attach(self):
        if self._active:
            raise RuntimeError("Native block swap controller is already attached")
        if len(self.model.transformer_blocks) != 48:
            raise RuntimeError("Native block swap requires exactly 48 transformer blocks")
        for block_index, block in enumerate(self.model.transformer_blocks):
            params = [(p, p.data) for p in block.parameters(recurse=True)]
            buffers = [(owner, name, value) for owner in block.modules()
                       for name, value in owner._buffers.items() if value is not None]
            self.cpu_parameters.append(params)
            self.cpu_buffers.append(buffers)

            def stage(module, inputs, index=block_index):
                if self._active_bytes:
                    raise RuntimeError("A native transformer block is already staged")
                byte_count = 0
                for parameter, cpu_value in self.cpu_parameters[index]:
                    if parameter.data.device.type != "cpu":
                        raise RuntimeError(f"Block {index}: expected CPU-backed parameter before staging")
                    parameter.data = cpu_value.to(device=self.device, non_blocking=False)
                    byte_count += parameter.data.numel() * parameter.data.element_size()
                for owner, name, cpu_value in self.cpu_buffers[index]:
                    owner._buffers[name] = cpu_value.to(device=self.device, non_blocking=False)
                    byte_count += owner._buffers[name].numel() * owner._buffers[name].element_size()
                self._active_bytes = byte_count
                self.peak_staged_bytes = max(self.peak_staged_bytes, byte_count)

            def offload(module, inputs, output, index=block_index):
                try:
                    import torch
                    torch.cuda.synchronize(self.device)
                    for parameter, cpu_value in self.cpu_parameters[index]:
                        parameter.data = cpu_value
                    for owner, name, cpu_value in self.cpu_buffers[index]:
                        owner._buffers[name] = cpu_value
                    self.completed += 1
                finally:
                    self._active_bytes = 0

            self.handles.append(block.register_forward_pre_hook(stage))
            try:
                self.handles.append(block.register_forward_hook(offload, always_call=True))
            except TypeError:
                raise RuntimeError(
                    "This PyTorch build lacks always_call forward hooks; "
                    "safe block offload after a failed forward cannot be guaranteed"
                )
        self._active = True
        return self

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if self._active_bytes:
            import torch
            torch.cuda.synchronize(self.device)
        for index, block in enumerate(self.model.transformer_blocks):
            for parameter, cpu_value in self.cpu_parameters[index]:
                parameter.data = cpu_value
            for owner, name, cpu_value in self.cpu_buffers[index]:
                owner._buffers[name] = cpu_value
        self._active_bytes = 0
        self._active = False

    def report(self):
        return [
            "Block swapping: CPU mmap -> one complete CUDA block -> CPU mmap",
            f"Blocks staged/offloaded: {self.completed}/48",
            f"Peak single-block staged weights: {self.peak_staged_bytes / (1024 ** 2):.1f} MiB",
            "Pinned-memory staging: NO",
            "Whole-model CUDA copy: NO",
        ]


class LTX2NativeRealLatentForwardProbe:
    """Run one full native LTXAV forward using user-supplied real latents and conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "native_model": ("LTX2_NATIVE_MODEL",),
            "positive": ("CONDITIONING",),
            "video_latent": ("LATENT",),
            "audio_latent": ("LATENT",),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "timestep": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Diagnostics"
    TITLE = "LTX-2 Native Real-Latent Forward Test"
    DESCRIPTION = (
        "Runs one complete native LTXAVModel forward with the connected real video/audio "
        "latents and processed AV conditioning. No noise generation or denoising update."
    )
    OUTPUT_NODE = True

    def run(self, native_model, positive, video_latent, audio_latent, frame_rate, timestep):
        import time
        import torch

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("NATIVE-REAL-LATENT-01 requires CUDA; CPU fallback is disabled")
        if len(native_model.model.transformer_blocks) != 48:
            raise RuntimeError("Expected 48 native LTXAV transformer blocks")
        if not isinstance(positive, (list, tuple)) or len(positive) != 1:
            raise ValueError("Expected one processed positive CONDITIONING entry")
        if not isinstance(video_latent, dict) or "samples" not in video_latent:
            raise TypeError("video_latent must be a LATENT dictionary")
        if not isinstance(audio_latent, dict) or "samples" not in audio_latent:
            raise TypeError("audio_latent must be a LATENT dictionary")

        context = positive[0][0]
        metadata = positive[0][1] if len(positive[0]) > 1 else {}
        attention_mask = metadata.get("attention_mask")
        video = video_latent["samples"]
        audio = audio_latent["samples"]
        if not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[-1] != 7680:
            raise ValueError("Expected processed AV context [B,T,7680]")
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dtype != torch.bool:
            raise ValueError("Processed CONDITIONING must include a boolean attention_mask")
        if tuple(attention_mask.shape) != tuple(context.shape[:2]):
            raise ValueError("attention_mask shape must match processed AV context")
        if not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[1] != 128:
            raise ValueError("Expected video latent [B,128,T,H,W]")
        if not isinstance(audio, torch.Tensor) or audio.ndim != 4 or audio.shape[1] != 8 or audio.shape[-1] != 16:
            raise ValueError("Expected audio latent [B,8,T,16]")
        if video.shape[0] != audio.shape[0] or video.shape[0] != context.shape[0]:
            raise ValueError("Video, audio and conditioning batch sizes must match")
        if not torch.isfinite(video).all() or not torch.isfinite(audio).all() or not torch.isfinite(context).all():
            raise ValueError("Inputs contain NaN/Inf")

        device = torch.device("cuda")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        reserve = 384 * 1024 * 1024
        if free_before < reserve:
            return {"ui": {"text": ["\\n".join([
                "LTX-2 NATIVE | REAL-LATENT FORWARD TEST",
                f"CUDA free before: {free_before / (1024 ** 2):.1f} MiB",
                f"Safety reserve: {reserve / (1024 ** 2):.1f} MiB",
                "Result: SKIPPED (insufficient CUDA headroom)",
                "Test: NATIVE-REAL-LATENT-01",
            ])]}, "result": ("SKIPPED",)}

        model = native_model.model
        video = video.to(device=device, dtype=torch.float32)
        audio = audio.to(device=device, dtype=torch.float32)
        context = context.to(device=device, dtype=torch.float32)
        # LTXAVModel._prepare_attention_mask computes (mask - 1), so its
        # native forward path requires a float 0/1 mask, not bool.
        attention_mask = attention_mask.to(device=device, dtype=torch.float32)
        video_timestep = torch.full((video.shape[0], 1), float(timestep), device=device, dtype=torch.float32)
        audio_timestep = torch.full((audio.shape[0], 1), float(timestep), device=device, dtype=torch.float32)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        output = None
        progress = None
        progress_hooks = []
        completed_blocks = [0]
        try:
            import comfy.utils
            progress = comfy.utils.ProgressBar(len(model.transformer_blocks))

            def _block_progress_hook(module, inputs, result):
                completed_blocks[0] += 1
                progress.update_absolute(completed_blocks[0], len(model.transformer_blocks))

            for _block in model.transformer_blocks:
                progress_hooks.append(_block.register_forward_hook(_block_progress_hook))

            with torch.inference_mode():
                output = model(
                    [video, audio],
                    (video_timestep, audio_timestep),
                    context,
                    attention_mask=attention_mask,
                    frame_rate=float(frame_rate),
                    transformer_options={},
                )
            torch.cuda.synchronize(device)
            if not isinstance(output, (list, tuple)) or len(output) != 2:
                raise RuntimeError("Native LTXAV forward did not return video/audio latents")
            out_video, out_audio = output
            if tuple(out_video.shape) != tuple(video.shape):
                raise RuntimeError(f"Video output shape {tuple(out_video.shape)} != input {tuple(video.shape)}")
            if tuple(out_audio.shape) != tuple(audio.shape):
                raise RuntimeError(f"Audio output shape {tuple(out_audio.shape)} != input {tuple(audio.shape)}")
            finite = bool(torch.isfinite(out_video).all().item() and torch.isfinite(out_audio).all().item())
            if not finite:
                raise RuntimeError("Native LTXAV forward returned NaN/Inf")
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device)
            report = "\n".join([
                "LTX-2 NATIVE | REAL-LATENT FORWARD TEST",
                f"Video latent: {tuple(video.shape)}",
                f"Audio latent: {tuple(audio.shape)}",
                f"Processed AV context: {tuple(context.shape)}",
                f"Video tokens: {int(out_video.numel() // 4096)}",
                f"Audio tokens: {int(out_audio.numel() // 2048)}",
                f"Native blocks executed: {completed_blocks[0]}/48",
                f"Timestep: {float(timestep):.4f}",
                f"Frame rate: {float(frame_rate):.2f}",
                f"Video output: {tuple(out_video.shape)}",
                f"Audio output: {tuple(out_audio.shape)}",
                f"Outputs finite: {'YES' if finite else 'NO'}",
                f"Forward time: {elapsed:.2f} s",
                f"CUDA allocated before: {allocated_before / (1024 ** 2):.1f} MiB",
                f"CUDA peak during forward: {peak / (1024 ** 2):.1f} MiB",
                f"CUDA free before: {free_before / (1024 ** 2):.1f} MiB",
                f"CUDA total: {total_vram / (1024 ** 2):.1f} MiB",
                "Path: native LTXAVModel.forward; real latents, conditioning, RoPE and AdaLN",
                "Denoising update: NO (single model forward only)",
                "CPU inference fallback: NO",
                "Pinned-memory staging: NO",
                "Result: PASS",
                "Test: NATIVE-REAL-LATENT-01",
            ])
        finally:
            for _hook in progress_hooks:
                _hook.remove()
            if output is not None:
                del output
            del video, audio, context, attention_mask, video_timestep, audio_timestep
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2NativeBlockSwapForwardProbe(LTX2NativeRealLatentForwardProbe):
    """Run the real-latent native forward while swapping one full block at a time."""

    TITLE = "LTX-2 Native Block-Swap Forward Test"
    DESCRIPTION = (
        "Runs the real native LTXAV forward with one complete transformer block "
        "staged to CUDA at a time. All other blocks remain CPU mmap-backed."
    )

    def run(self, native_model, positive, video_latent, audio_latent, frame_rate, timestep):
        import torch
        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        controller = LTX2NativeBlockSwapController(
            native_model.model, torch.device("cuda")
        ).attach()
        try:
            result = super().run(
                native_model, positive, video_latent, audio_latent, frame_rate, timestep
            )
        finally:
            controller.detach()
        report = result["result"][0]
        report = report + "\n" + "\n".join(controller.report())
        result["ui"]["text"] = [report]
        result["result"] = (report,)
        return result



class LTX2NativeBlockSwapEulerStep:
    """Execute one real native LTXAV flow-matching Euler step with block swapping."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "native_model": ("LTX2_NATIVE_MODEL",),
            "positive": ("CONDITIONING",),
            "video_latent": ("LATENT",),
            "audio_latent": ("LATENT",),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "sigma": ("FLOAT", {"default": 1.0, "min": 0.000001, "max": 100.0, "step": 0.001}),
            "sigma_next": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 100.0, "step": 0.001}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "audio_latent", "report")
    FUNCTION = "run"
    CATEGORY = "LTX-2 Native/Sampling"
    TITLE = "LTX-2 Native Block-Swap Euler Step"
    DESCRIPTION = (
        "Runs one full 48-block native LTXAV velocity prediction with one block "
        "staged at a time, then applies the LTX-2 rectified-flow Euler update."
    )

    def run(self, native_model, positive, video_latent, audio_latent,
            frame_rate, sigma, sigma_next):
        import time
        import torch

        if not isinstance(native_model, LTX2NativeRuntime):
            raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
        if not torch.cuda.is_available():
            raise RuntimeError("Native Euler step requires CUDA; CPU fallback is disabled")
        if len(native_model.model.transformer_blocks) != 48:
            raise RuntimeError("Expected exactly 48 native LTXAV transformer blocks")
        if not isinstance(positive, (list, tuple)) or len(positive) != 1:
            raise ValueError("Expected one processed positive CONDITIONING entry")
        if not isinstance(video_latent, dict) or "samples" not in video_latent:
            raise TypeError("video_latent must be a LATENT dictionary")
        if not isinstance(audio_latent, dict) or "samples" not in audio_latent:
            raise TypeError("audio_latent must be a LATENT dictionary")

        sigma = float(sigma)
        sigma_next = float(sigma_next)
        if sigma <= 0.0 or sigma_next < 0.0 or sigma_next >= sigma:
            raise ValueError("Require sigma > sigma_next >= 0 for a descending Euler step")

        context = positive[0][0]
        metadata = positive[0][1] if len(positive[0]) > 1 else {}
        attention_mask = metadata.get("attention_mask")
        video_source = video_latent["samples"]
        audio_source = audio_latent["samples"]
        if not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[-1] != 7680:
            raise ValueError("Expected processed AV context [B,T,7680]")
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dtype != torch.bool:
            raise ValueError("Processed CONDITIONING must include a boolean attention_mask")
        if tuple(attention_mask.shape) != tuple(context.shape[:2]):
            raise ValueError("attention_mask shape must match processed AV context")
        if not isinstance(video_source, torch.Tensor) or video_source.ndim != 5 or video_source.shape[1] != 128:
            raise ValueError("Expected video latent [B,128,T,H,W]")
        if not isinstance(audio_source, torch.Tensor) or audio_source.ndim != 4 or audio_source.shape[1] != 8 or audio_source.shape[-1] != 16:
            raise ValueError("Expected audio latent [B,8,T,16]")
        if video_source.shape[0] != audio_source.shape[0] or video_source.shape[0] != context.shape[0]:
            raise ValueError("Video, audio and conditioning batch sizes must match")

        device = torch.device("cuda")
        free_before, total_vram = torch.cuda.mem_get_info(device)
        if free_before < 384 * 1024 * 1024:
            raise RuntimeError("Insufficient CUDA headroom for native Euler step")
        video = video_source.to(device=device, dtype=torch.float32)
        audio = audio_source.to(device=device, dtype=torch.float32)
        context = context.to(device=device, dtype=torch.float32)
        # LTXAVModel._prepare_attention_mask computes (mask - 1), so its
        # native forward path requires a float 0/1 mask, not bool.
        attention_mask = attention_mask.to(device=device, dtype=torch.float32)
        video_timestep = torch.full((video.shape[0], 1), sigma, device=device, dtype=torch.float32)
        audio_timestep = torch.full((audio.shape[0], 1), sigma, device=device, dtype=torch.float32)

        controller = LTX2NativeBlockSwapController(
            native_model.model, device
        ).attach()
        progress_hooks = []
        completed = [0]
        output = None
        started = time.perf_counter()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            import comfy.utils
            progress = comfy.utils.ProgressBar(48)

            def block_progress(module, inputs, result):
                completed[0] += 1
                progress.update_absolute(completed[0], 48)

            for block in native_model.model.transformer_blocks:
                progress_hooks.append(block.register_forward_hook(block_progress))

            with torch.inference_mode():
                output = native_model.model(
                    [video, audio],
                    (video_timestep, audio_timestep),
                    context,
                    attention_mask=attention_mask,
                    frame_rate=float(frame_rate),
                    transformer_options={},
                )
            torch.cuda.synchronize(device)
            if not isinstance(output, (list, tuple)) or len(output) != 2:
                raise RuntimeError("Native LTXAV forward did not return video/audio velocities")
            video_velocity, audio_velocity = output
            if tuple(video_velocity.shape) != tuple(video.shape):
                raise RuntimeError("Video velocity shape does not match input latent")
            if tuple(audio_velocity.shape) != tuple(audio.shape):
                raise RuntimeError("Audio velocity shape does not match input latent")
            finite_velocity = bool(
                torch.isfinite(video_velocity).all().item()
                and torch.isfinite(audio_velocity).all().item()
            )
            if not finite_velocity:
                raise RuntimeError("Native LTXAV returned non-finite velocity values")

            # LTX-2 is rectified-flow: model output is velocity, so integrate
            # directly with x_next = x + v * (sigma_next - sigma).
            dt = sigma_next - sigma
            video_next = (video + video_velocity.to(torch.float32) * dt).to(video_source.dtype)
            audio_next = (audio + audio_velocity.to(torch.float32) * dt).to(audio_source.dtype)
            finite_step = bool(
                torch.isfinite(video_next).all().item()
                and torch.isfinite(audio_next).all().item()
            )
            if not finite_step:
                raise RuntimeError("Euler update produced non-finite latent values")
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device)
            report = "\n".join([
                "LTX-2 NATIVE | BLOCK-SWAP EULER STEP",
                f"Input video latent: {tuple(video.shape)}",
                f"Input audio latent: {tuple(audio.shape)}",
                f"Processed AV context: {tuple(context.shape)}",
                f"Transformer blocks executed: {completed[0]}/48",
                f"Sigma: {sigma:.6f} -> {sigma_next:.6f}",
                f"Euler delta: {dt:.6f}",
                f"Video output latent: {tuple(video_next.shape)}",
                f"Audio output latent: {tuple(audio_next.shape)}",
                f"Velocity finite: {'YES' if finite_velocity else 'NO'}",
                f"Updated latents finite: {'YES' if finite_step else 'NO'}",
                f"Forward + Euler time: {elapsed:.2f} s",
                f"CUDA peak allocated: {peak / (1024 ** 2):.1f} MiB",
                f"CUDA free before: {free_before / (1024 ** 2):.1f} MiB",
                f"CUDA total: {total_vram / (1024 ** 2):.1f} MiB",
                "Update: x_next = x + velocity * (sigma_next - sigma)",
                "Sampler: deterministic rectified-flow Euler",
                "Block swapping: one complete CUDA block at a time",
                f"Blocks staged/offloaded: {controller.completed}/48",
                f"Peak single-block staged weights: {controller.peak_staged_bytes / (1024 ** 2):.1f} MiB",
                "Pinned-memory staging: NO",
                "Whole-model CUDA copy: NO",
                "CPU inference fallback: NO",
                "Result: PASS",
                "Test: NATIVE-BLOCK-SWAP-EULER-01",
            ])
        finally:
            for hook in progress_hooks:
                hook.remove()
            if output is not None:
                del output
            controller.detach()
            del video, audio, context, attention_mask, video_timestep, audio_timestep
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        video_result = dict(video_latent)
        audio_result = dict(audio_latent)
        video_result["samples"] = video_next.to(device=video_source.device)
        audio_result["samples"] = audio_next.to(device=audio_source.device)
        return (video_result, audio_result, report)



def create_comfy_model_patcher(native_model):
    """Wrap the bound native LTXAVModel in ComfyUI's real MODEL/ModelPatcher API.

    The native model is reused; this creates only the BaseModel sampling wrapper
    and ModelPatcher metadata. No second diffusion model or checkpoint is built.
    """
    import torch
    import comfy.model_base
    import comfy.model_management
    import comfy.model_patcher
    import comfy.supported_models

    if not isinstance(native_model, LTX2NativeRuntime):
        raise TypeError("Input is not an LTX2_NATIVE_MODEL runtime")
    if len(native_model.model.transformer_blocks) != 48:
        raise RuntimeError("Expected the bound 48-block native LTXAV model")
    if native_model.model._ltx2_conditioning_dim != 7680:
        raise RuntimeError(
            "This MODEL adapter currently requires the already-processed 7680-wide AV CONDITIONING"
        )
    if any(parameter.is_meta for parameter in native_model.model.parameters()):
        raise RuntimeError("Native LTXAV model still contains meta parameters")

    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()

    # Reuse ComfyUI's supported LTXAV model config without constructing a
    # second diffusion model. FP16 conditioning/activations are essential on
    # small cards such as the user's 4 GB Turing GPU.
    model_config = comfy.supported_models.LTXAV({
        "image_model": "ltxav",
        "disable_unet_model_creation": True,
    })
    model = comfy.model_base.LTXAV(model_config, device=load_device)
    model.diffusion_model = native_model.model
    model.device = load_device
    model.manual_cast_dtype = torch.float16
    model.current_patcher = None
    model.model_loaded_weight_memory = 0
    model.model_offload_buffer_memory = 0
    model.model_lowvram = True
    model.lowvram_patch_counter = 0

    class LTX2MmapModelPatcher(comfy.model_patcher.ModelPatcher):
        """Comfy MODEL lifecycle without treating mmap parameters as resident weights."""

        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            self.model.device = device_to
            self.model.current_patcher = self
            self.model.model_lowvram = True
            self.model.model_loaded_weight_memory = 0
            self.model.model_offload_buffer_memory = 0
            self.inject_model()
            return 0

        def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
            return 0

        def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
            self.model.device = device_to or self.load_device
            self.model.current_patcher = self
            self.model.model_lowvram = True
            self.model.model_loaded_weight_memory = 0
            self.model.model_offload_buffer_memory = 0
            self.inject_model()
            return self.model

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            self.eject_model()
            self.model.current_patcher = None
            return None

        # GGUF mmap views are read-only. They must never be pinned or mutated
        # by ComfyUI's normal checkpoint offload path.
        def pin_weight_to_device(self, key):
            return None

        def unpin_weight(self, key):
            return None

        def unpin_all_weights(self):
            return None

    # The model has effectively zero permanently resident CUDA weights.
    # ComfyUI's own sampling memory estimate accounts for activations; the
    # custom Linear stages one selected matrix at a time from mmap on demand.
    patcher = LTX2MmapModelPatcher(
        model,
        load_device,
        offload_device,
        size=1,
    )
    model.current_patcher = patcher
    return patcher


class LTX2NativeModelPatcherAdapter:
    """Expose the mmap-backed LTXAV runtime through ComfyUI's standard MODEL socket."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"native_model": ("LTX2_NATIVE_MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "adapt"
    CATEGORY = "LTX-2 Native/Loaders"
    TITLE = "LTX-2 Native GGUF ModelPatcher Adapter"
    DESCRIPTION = (
        "Wraps the existing mmap-backed native LTXAV model in ComfyUI's "
        "standard LTXAV BaseModel and ModelPatcher API. No duplicate model is built."
    )

    def adapt(self, native_model):
        patcher = create_comfy_model_patcher(native_model)
        return (patcher,)
