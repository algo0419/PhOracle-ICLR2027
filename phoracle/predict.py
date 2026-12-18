"""Load a trained model and predict detection log-probabilities."""

from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from phoracle.models.phoracle import (
    PhOracle,
    PhOracleConfig,
)
from phoracle.models.baselines import GenericAdjacencyBaseline


def load_model(checkpoint, device="cpu"):
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if payload.get("model_name", "phoracle") == "phoracle":
        cfg = PhOracleConfig.from_dict(payload["model_config"])
        model = PhOracle(cfg)
    else:
        model = GenericAdjacencyBaseline(payload["model_config"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, payload


@torch.inference_mode()
def predict_log10(model, checkpoint, adjacency_reim, patterns, device="cpu"):
    a = np.asarray(adjacency_reim)
    p = np.asarray(patterns)
    if a.ndim == 3:
        a = a[None]
    if p.ndim == 2:
        p = p[None]
    rails = model.config.rail_count
    side = 2 * rails * model.config.modes_per_rail
    if (
        a.ndim != 4
        or a.shape[1:] != (side, side, 2)
        or p.ndim != 3
        or p.shape[-1] != rails
        or len(a) != len(p)
    ):
        raise ValueError(
            f"Expected [B,{side},{side},2] adjacency and [B,Q,{rails}] integer patterns"
        )
    if (
        not np.isfinite(a).all()
        or not np.issubdtype(p.dtype, np.integer)
        or np.any(p < 0)
    ):
        raise ValueError(
            "Finite adjacency and nonnegative integer occupations are required"
        )
    dev = torch.device(device)
    a = torch.as_tensor(a, dtype=torch.float32, device=dev) / float(
        checkpoint["adjacency_scale"]
    )
    p = torch.as_tensor(p, dtype=torch.long, device=dev)
    ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else nullcontext()
    )
    with ctx:
        result = model(a, p)
    return result.float().cpu().numpy()
