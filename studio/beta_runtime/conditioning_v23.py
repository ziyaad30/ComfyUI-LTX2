"""LTX-2.3 V2 Gemma -> aggregate projection -> AV connector conditioning.

This module is beta-only. It does not import the V1 Gemma encoder or its
19B projection/connector path. The projection tensors come from the 2.3
safetensors checkpoint; the two 8-layer connectors and 128 learned registers
come from the 2.3 GGUF.
"""
from __future__ import annotations

import ctypes
import gc
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, dequantize
from llama_cpp import Llama, llama_cpp as binding
from safetensors import safe_open

GEMMA_LAYERS = 49
GEMMA_WIDTH = 3840
FEATURE_WIDTH = GEMMA_LAYERS * GEMMA_WIDTH
MODALITIES = {
    "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
    "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
}


def _capture_gemma_features(prompt: str, gemma_path: str, gpu_layers: int) -> torch.Tensor:
    if not prompt.strip():
        raise ValueError("Enter a prompt first.")
    if not Path(gemma_path).expanduser().is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {gemma_path}")
    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError("Installed llama_cpp is missing llama_get_gemma3_layer_outputs")
    llm = Llama(
        model_path=str(Path(gemma_path).expanduser()),
        n_gpu_layers=int(gpu_layers),
        n_ctx=max(512, min(8192, len(prompt) * 3)),
        n_batch=128,
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    try:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens:
            raise RuntimeError("Gemma tokenizer returned no tokens")
        llm.reset()
        llm.eval(tokens)
        n_layers, n_tokens, n_embd = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
        ptr = binding.llama_get_gemma3_layer_outputs(
            llm._ctx.ctx,
            ctypes.byref(n_layers),
            ctypes.byref(n_tokens),
            ctypes.byref(n_embd),
        )
        actual = (n_layers.value, n_tokens.value, n_embd.value)
        expected = (GEMMA_LAYERS, len(tokens), GEMMA_WIDTH)
        if not ptr or actual != expected:
            raise RuntimeError(f"Gemma layer capture shape {actual}; expected {expected}")
        raw = np.ctypeslib.as_array(
            ptr, shape=(n_layers.value * n_tokens.value * n_embd.value,)
        )
        states = raw.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
        del raw
        if not np.isfinite(states).all():
            raise RuntimeError("Gemma capture contains NaN or Inf")
        # Native capture is [T,L,D]. Normalize each layer per token, then
        # flatten the 49 hidden layers to the V2 aggregate input width.
        hidden = torch.from_numpy(states).to(dtype=torch.bfloat16).unsqueeze(0)
        del states
        variance = torch.mean(hidden.float().square(), dim=-1, keepdim=True)
        normalized = hidden * torch.rsqrt(variance.to(hidden.dtype) + 1e-6)
        features = normalized.reshape(1, n_tokens.value, FEATURE_WIDTH).contiguous()
        if not torch.isfinite(features).all():
            raise RuntimeError("V2 Gemma feature preparation produced NaN or Inf")
        return features
    finally:
        llm.close()
        del llm
        gc.collect()


def _load_connector(reader, runtime_module, cfg, include_registers=True):
    connector = runtime_module.StandaloneEmbeddings1DConnector(
        attention_head_dim=cfg["head_dim"],
        num_attention_heads=cfg["heads"],
        num_layers=8,
        positional_embedding_max_pos=(4096,),
        num_learnable_registers=128 if include_registers else 0,
        apply_gated_attention=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    tensor_map = {str(t.name): t for t in reader.tensors}
    loaded = 0
    for block_index, block in enumerate(connector.transformer_1d_blocks):
        for runtime_name, parameter in block.state_dict().items():
            gguf_name = f"{cfg['prefix']}.transformer_1d_blocks.{block_index}.{runtime_name}"
            tensor = tensor_map.get(gguf_name)
            if tensor is None:
                raise KeyError(f"Missing LTX-2.3 connector tensor: {gguf_name}")
            elements = int(tensor.n_elements)
            if elements * 4 > 320 * 1024 * 1024:
                raise MemoryError(f"Connector tensor exceeds 320 MiB limit: {gguf_name}")
            expected_shape = (
                tuple(reversed([int(v) for v in tensor.shape]))
                if parameter.ndim == 2
                else tuple(int(v) for v in tensor.shape)
            )
            if tuple(parameter.shape) != expected_shape:
                raise ValueError(f"Connector shape mismatch: {gguf_name}")
            decoded = dequantize(tensor.data, tensor.tensor_type)
            if int(decoded.size) != elements or not np.isfinite(decoded).all():
                raise ValueError(f"Invalid connector tensor payload: {gguf_name}")
            values = np.asarray(decoded).reshape(expected_shape).copy()
            with torch.no_grad():
                parameter.copy_(torch.from_numpy(values).to(dtype=parameter.dtype))
            del decoded, values
            loaded += 1
        if loaded != (block_index + 1) * 16:
            raise RuntimeError(f"Connector block {block_index} loaded an unexpected parameter count")
        gc.collect()
    if loaded != 128:
        raise RuntimeError(f"Connector loaded {loaded}/128 block parameters")
    if include_registers:
        name = f"{cfg['prefix']}.learnable_registers"
        tensor = tensor_map.get(name)
        if tensor is None:
            raise KeyError(f"Missing learned connector registers: {name}")
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        if shape != (128, cfg["width"]):
            raise ValueError(f"Register shape mismatch: {shape}")
        decoded = dequantize(tensor.data, tensor.tensor_type)
        if int(decoded.size) != 128 * cfg["width"] or not np.isfinite(decoded).all():
            raise ValueError(f"Invalid register payload: {name}")
        values = np.asarray(decoded).reshape(shape).copy()
        with torch.no_grad():
            connector.learnable_registers.copy_(torch.from_numpy(values))
        del decoded, values
    if not all(bool(torch.isfinite(p).all().item()) for p in connector.parameters()):
        raise RuntimeError("Connector contains non-finite loaded parameters")
    return connector


def encode_prompt_v23(
    prompt: str,
    gemma_path: str,
    projection_path: str,
    gguf_path: str,
    gpu_layers: int = 15,
    gguf_reader=None,
) -> list:
    """Return sampler CONDITIONING [[context, {attention_mask: bool tensor}]]."""
    if not Path(projection_path).expanduser().is_file():
        raise FileNotFoundError(f"LTX-2.3 projection checkpoint not found: {projection_path}")
    if not Path(gguf_path).expanduser().is_file():
        raise FileNotFoundError(f"LTX-2.3 GGUF not found: {gguf_path}")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    features = _capture_gemma_features(prompt, gemma_path, gpu_layers)
    reader = gguf_reader if gguf_reader is not None else GGUFReader(str(Path(gguf_path).expanduser()), mode="r")
    runtime_path = Path(__file__).with_name("embeddings_connector.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ltx23_beta_embeddings_connector", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import the isolated LTX-2.3 connector implementation")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    outputs = {}
    with safe_open(str(Path(projection_path).expanduser()), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        if metadata.get("model_version") != "2.3.0":
            raise ValueError("Aggregate projection checkpoint model_version must be 2.3.0")
        for modality, cfg in MODALITIES.items():
            prefix = f"text_embedding_projection.{modality}_aggregate_embed"
            weight = sf.get_tensor(prefix + ".weight")
            bias = sf.get_tensor(prefix + ".bias")
            expected = (cfg["width"], FEATURE_WIDTH)
            if tuple(weight.shape) != expected or tuple(bias.shape) != (cfg["width"],):
                raise ValueError(f"{modality} aggregate projection shape mismatch")
            if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
                raise TypeError(f"{modality} aggregate projection must be BF16")
            projected_input = features * math.sqrt(cfg["width"] / GEMMA_WIDTH)
            with torch.inference_mode():
                projected = F.linear(projected_input, weight, bias)
            del weight, bias, projected_input
            if tuple(projected.shape) != (1, features.shape[1], cfg["width"]):
                raise RuntimeError(f"{modality} projection returned an invalid shape")
            if not bool(torch.isfinite(projected).all().item()):
                raise RuntimeError(f"{modality} projection returned NaN or Inf")
            connector = _load_connector(reader, runtime_module, cfg, include_registers=True)
            with torch.inference_mode():
                conditioned, returned_mask = connector(projected.float(), None)
            expected_tokens = math.ceil(max(1024, features.shape[1]) / 128) * 128
            if returned_mask is not None or tuple(conditioned.shape) != (1, expected_tokens, cfg["width"]):
                raise RuntimeError(f"{modality} connector output shape/mask is invalid")
            if not bool(torch.isfinite(conditioned).all().item()):
                raise RuntimeError(f"{modality} connector output contains NaN or Inf")
            outputs[modality] = conditioned.to(dtype=torch.bfloat16).contiguous()
            del projected, connector, conditioned
            gc.collect()

    del features, reader
    gc.collect()
    context = torch.cat((outputs["video"], outputs["audio"]), dim=-1)
    del outputs
    if tuple(context.shape[-1:]) != (6144,) or not bool(torch.isfinite(context).all().item()):
        raise RuntimeError(f"Invalid LTX-2.3 AV context: {tuple(context.shape)}")
    mask = torch.ones(context.shape[:2], dtype=torch.bool, device="cpu")
    return [[context, {"attention_mask": mask}]]
