from __future__ import annotations

import json
import time
from pathlib import Path

from safetensors import safe_open

TEST_ID = "LTX2-VAE-COMFY-CONFIG-AUDIT-009"

EXPECTED_ENCODER = [
    [
        "res_x",
        {
            "num_layers": 4
        }
    ],
    [
        "compress_space_res",
        {
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 6
        }
    ],
    [
        "compress_time_res",
        {
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 6
        }
    ],
    [
        "compress_all_res",
        {
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 2
        }
    ],
    [
        "compress_all_res",
        {
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 2
        }
    ]
]
EXPECTED_DECODER = [
    [
        "res_x",
        {
            "num_layers": 5,
            "inject_noise": False
        }
    ],
    [
        "compress_all",
        {
            "residual": True,
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 5,
            "inject_noise": False
        }
    ],
    [
        "compress_all",
        {
            "residual": True,
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 5,
            "inject_noise": False
        }
    ],
    [
        "compress_all",
        {
            "residual": True,
            "multiplier": 2
        }
    ],
    [
        "res_x",
        {
            "num_layers": 5,
            "inject_noise": False
        }
    ]
]


def audit_video_vae_config(checkpoint_path: str) -> dict:
    """Compare embedded checkpoint config with ComfyUI's LTX-2 VAE v2 config."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video VAE checkpoint not found: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Expected a .safetensors checkpoint.")

    started = time.perf_counter()
    with safe_open(str(path), framework="np") as checkpoint:
        metadata = checkpoint.metadata() or {}
        raw = metadata.get("config")
        if not raw:
            raise ValueError("Checkpoint metadata does not contain a VAE config.")
        root = json.loads(raw)
        config = root.get("vae", root)

    expected = {
        "dims": 3,
        "in_channels": 3,
        "out_channels": 3,
        "latent_channels": 128,
        "encoder_base_channels": 128,
        "decoder_base_channels": 128,
        "patch_size": 4,
        "norm_layer": "pixel_norm",
        "latent_log_var": "uniform",
        "causal_decoder": False,
        "timestep_conditioning": False,
        "encoder_blocks": EXPECTED_ENCODER,
        "decoder_blocks": EXPECTED_DECODER,
    }
    actual = {key: config.get(key) for key in expected}
    mismatches = [
        key for key, value in expected.items()
        if actual.get(key) != value
    ]

    return {
        "test_id": TEST_ID,
        "result": "VAE_COMFY_CONFIG_MATCH_PASS" if not mismatches else "VAE_COMFY_CONFIG_MISMATCH",
        "checkpoint": path.name,
        "reference": "ComfyUI comfy/sd.py passes checkpoint metadata config to VideoVAE(version=2, config=vae_config); default v2 timestep_conditioning=True is overridden by this checkpoint metadata value.",
        "config_source": "checkpoint embedded metadata (ComfyUI loader override)",
        "comfyui_default_timestep_conditioning": True,
        "checkpoint_timestep_conditioning": actual.get("timestep_conditioning"),
        "timestep_conditioning_is_metadata_override": True,
        "config_fields_checked": len(expected),
        "config_fields_matched": len(expected) - len(mismatches),
        "mismatched_fields": mismatches,
        "actual_core_config": {
            key: actual[key] for key in (
                "dims", "in_channels", "out_channels", "latent_channels",
                "encoder_base_channels", "decoder_base_channels",
                "patch_size", "norm_layer", "latent_log_var",
                "causal_decoder", "timestep_conditioning"
            )
        },
        "encoder_stage_count": len(config.get("encoder_blocks", [])),
        "decoder_stage_count": len(config.get("decoder_blocks", [])),
        "weights_loaded": False,
        "checkpoint_weight_tensor_reads": 0,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
