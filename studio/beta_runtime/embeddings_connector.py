"""Standalone PyTorch implementation of the official LTX-2 1D AV embeddings connector.

Architecture and tensor naming follow ComfyUI's LTX Embeddings1DConnector.
No ComfyUI modules are imported.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _frequency_indices(theta: float, inner_dim: int) -> torch.Tensor:
    # Match ComfyUI generate_freq_grid_np(..., max_pos_count=1, inner_dim).
    powers = np.power(
        theta,
        np.linspace(0.0, 1.0, inner_dim // 2, dtype=np.float64),
    )
    return torch.tensor(powers * math.pi / 2.0, dtype=torch.float32)


def _rotation_matrix(length: int, inner_dim: int, heads: int, device, dtype, max_pos: int = 4096):
    indices = _frequency_indices(10000.0, inner_dim).to(device=device)
    positions = torch.arange(length, device=device, dtype=torch.float32)
    fractional = positions.view(1, 1, length) / float(max_pos)
    # Official spacing="exp" RoPE uses (2 * fractional_position - 1).
    freqs = (
        indices.view(1, -1, 1) * (fractional * 2.0 - 1.0)
    ).transpose(-1, -2).flatten(2)
    pad = inner_dim // 2 - freqs.shape[-1]
    if pad < 0:
        raise RuntimeError(f"Connector RoPE frequency width overflow: {freqs.shape[-1]}")
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    if pad:
        cos = torch.cat((torch.ones_like(cos[..., :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[..., :pad]), sin), dim=-1)
    batch, tokens, half = cos.shape
    cos = cos.reshape(batch, tokens, heads, half // heads)
    sin = sin.reshape(batch, tokens, heads, half // heads)
    matrix = torch.stack((cos, -sin, sin, cos), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2)


def _apply_split_rope(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    original = x.shape
    x = x.reshape(x.shape[0], x.shape[1], matrix.shape[2], -1)
    paired = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2)
    paired = paired.to(matrix.dtype)
    rotated = matrix[..., 0] * paired[..., 0] + matrix[..., 1] * paired[..., 1]
    rotated = rotated.movedim(-1, -2).reshape(x.shape).to(x.dtype)
    return rotated.reshape(original)


class _Attention1D(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, *, apply_gated_attention: bool, dtype, device):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.q_norm = nn.RMSNorm(inner, eps=1e-5, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(inner, eps=1e-5, dtype=dtype, device=device)
        self.to_q = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_k = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_v = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, dtype=dtype, device=device), nn.Dropout(0.0))
        self.to_gate_logits = (
            nn.Linear(dim, heads, bias=True, dtype=dtype, device=device)
            if apply_gated_attention else None
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, rope: torch.Tensor):
        batch, tokens, _ = x.shape
        q = self.q_norm(self.to_q(x))
        k = self.k_norm(self.to_k(x))
        v = self.to_v(x)
        q = _apply_split_rope(q, rope)
        k = _apply_split_rope(k, rope)
        q = q.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        attended = attended.transpose(1, 2).contiguous()
        if self.to_gate_logits is not None:
            gate_logits = self.to_gate_logits(x)
            attended = attended.view(batch, tokens, self.heads, self.head_dim)
            gates = 2.0 * torch.sigmoid(gate_logits)
            attended = (attended * gates.unsqueeze(-1)).reshape(batch, tokens, -1)
        else:
            attended = attended.reshape(batch, tokens, -1)
        return self.to_out(attended)


class _TransformerBlock1D(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, *, apply_gated_attention: bool, dtype, device):
        super().__init__()
        self.attn1 = _Attention1D(
            dim, heads, head_dim, apply_gated_attention=apply_gated_attention,
            dtype=dtype, device=device,
        )
        self.ff = nn.Module()
        self.ff.net = nn.Sequential(
            nn.Module(),
            nn.Dropout(0.0),
            nn.Linear(dim * 4, dim, bias=True, dtype=dtype, device=device),
        )
        self.ff.net[0].proj = nn.Linear(dim, dim * 4, bias=True, dtype=dtype, device=device)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor, rope: torch.Tensor):
        norm = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
        hidden = hidden + self.attn1(norm, mask, rope)
        norm = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
        ff = F.gelu(self.ff.net[0].proj(norm), approximate="tanh")
        hidden = hidden + self.ff.net[2](ff)
        return hidden


class StandaloneEmbeddings1DConnector(nn.Module):
    def __init__(
        self,
        attention_head_dim: int = 128,
        num_attention_heads: int = 30,
        num_layers: int = 2,
        positional_embedding_max_pos=(4096,),
        num_learnable_registers: int = 128,
        apply_gated_attention: bool = True,
        *,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    ):
        super().__init__()
        self.inner_dim = int(attention_head_dim) * int(num_attention_heads)
        self.num_attention_heads = int(num_attention_heads)
        self.positional_embedding_max_pos = tuple(positional_embedding_max_pos)
        self.num_learnable_registers = int(num_learnable_registers)
        self.transformer_1d_blocks = nn.ModuleList([
            _TransformerBlock1D(
                self.inner_dim, self.num_attention_heads, int(attention_head_dim),
                apply_gated_attention=apply_gated_attention,
                dtype=dtype, device=device,
            )
            for _ in range(int(num_layers))
        ])
        self.learnable_registers = nn.Parameter(
            torch.empty(self.num_learnable_registers, self.inner_dim, dtype=dtype, device=device)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        execution_device: torch.device | None = None,
    ):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.inner_dim:
            raise ValueError(
                f"Expected connector input [B,T,{self.inner_dim}], got {tuple(hidden_states.shape)}"
            )
        batch, input_tokens, _ = hidden_states.shape
        if self.num_learnable_registers:
            # The official connector replaces padded positions with registers.
            # With an unpadded Gemma capture (the beta path), all supplied
            # tokens are valid, so registers occupy the prefix and real prompt
            # tokens remain at the end of the 1024-token sequence.
            target_tokens = math.ceil(
                max(1024, input_tokens) / self.num_learnable_registers
            ) * self.num_learnable_registers
            if attention_mask is None:
                valid_mask = torch.ones(
                    (batch, input_tokens), dtype=torch.bool, device=hidden_states.device
                )
            else:
                valid_mask = attention_mask
                if valid_mask.ndim == 4:
                    valid_mask = valid_mask.squeeze(1).squeeze(1)
                elif valid_mask.ndim == 3:
                    valid_mask = valid_mask.squeeze(1)
                elif valid_mask.ndim == 1:
                    valid_mask = valid_mask.unsqueeze(0)
                if tuple(valid_mask.shape) != (batch, input_tokens):
                    raise ValueError(
                        f"Connector mask shape {tuple(valid_mask.shape)} does not match "
                        f"input {(batch, input_tokens)}"
                    )
                if valid_mask.dtype == torch.bool or not torch.is_floating_point(valid_mask):
                    valid_mask = valid_mask.bool()
                elif valid_mask.numel() and valid_mask.min().item() < 0:
                    valid_mask = valid_mask >= -9000.0
                elif valid_mask.numel() and valid_mask.max().item() > 0:
                    valid_mask = valid_mask > 0
                else:
                    # An all-zero additive attention mask means every token is valid.
                    valid_mask = torch.ones_like(valid_mask, dtype=torch.bool)

            register_repeats = math.ceil(
                target_tokens / self.num_learnable_registers
            )
            registers = torch.tile(
                self.learnable_registers.to(hidden_states), (register_repeats, 1)
            )[:target_tokens]
            registered = registers.unsqueeze(0).expand(batch, -1, -1).clone()
            for batch_index in range(batch):
                valid_tokens = hidden_states[batch_index, valid_mask[batch_index]]
                valid_count = valid_tokens.shape[0]
                if valid_count > target_tokens:
                    raise ValueError(
                        f"Connector has {valid_count} valid tokens but target length is {target_tokens}"
                    )
                if valid_count:
                    registered[batch_index, target_tokens - valid_count:] = valid_tokens
            hidden_states = registered
            # Every position now contains either a real token or a learned
            # register, so the connector's output mask is fully unmasked.
            attention_mask = None

        matrix = _rotation_matrix(
            hidden_states.shape[1],
            self.inner_dim,
            self.num_attention_heads,
            hidden_states.device,
            hidden_states.dtype,
            self.positional_embedding_max_pos[0],
        )
        for block in self.transformer_1d_blocks:
            if execution_device is not None:
                block.to(device=execution_device, dtype=hidden_states.dtype)
            hidden_states = block(hidden_states, attention_mask, matrix)
            if execution_device is not None:
                block.to(device="cpu")
                if execution_device.type == "cuda":
                    torch.cuda.empty_cache()
        hidden_states = F.rms_norm(hidden_states, (hidden_states.shape[-1],), eps=1e-6)
        return hidden_states, attention_mask
