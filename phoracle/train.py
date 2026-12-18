"""Train PhOracle or a baseline using circuit batches and validation selection."""

from contextlib import nullcontext
from pathlib import Path
import json
import math
import random
import numpy as np
import torch
from .data.io import load_split, circuit_arrays
from .models.factory import build_model, training_settings
from .loss import grouped_log10_loss


def tensor_bank(arrays, scale):
    a, n, y, valid = circuit_arrays(arrays)
    return (
        torch.as_tensor(np.ascontiguousarray(a / scale), dtype=torch.float32),
        torch.as_tensor(n.astype(np.int64)),
        torch.as_tensor(y, dtype=torch.float32),
        torch.as_tensor(valid, dtype=torch.bool),
    )


def autocast(device, enabled):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda") and enabled
        else nullcontext()
    )


def learning_rate(step, settings):
    warmup = settings["warmup_optimizer_steps"]
    if step <= warmup:
        multiplier = step / max(1, warmup)
    else:
        progress = min(
            1.0, (step - warmup) / max(1, settings["max_optimizer_steps"] - warmup)
        )
        floor = settings["minimum_learning_rate_ratio"]
        multiplier = floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return settings["learning_rate"] * multiplier


@torch.no_grad()
def validation_mse(model, bank, device, batch_size, amp):
    model.eval()
    squared = 0.0
    count = 0
    for start in range(0, len(bank[0]), batch_size):
        a, n, y, valid = [v[start : start + batch_size].to(device) for v in bank]
        with autocast(device, amp):
            prediction = model(a, n)
        error = prediction.float()[valid] - y[valid]
        squared += float(error.double().square().sum())
        count += int(valid.sum())
    if not count:
        raise ValueError("Validation split has no valid labels")
    return squared / count


def train(config, name, output, device="cuda", data=None, steps=None):
    settings = training_settings(name, config)
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    data = Path(data or config["paths"]["dataset"])
    train_data = load_split(data, "train")
    validation_data = load_split(data, "validation")
    scale = float(
        np.sqrt(np.mean(train_data["adjacency_reim"].astype(np.float64) ** 2))
    )
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training adjacency scale")
    training = tensor_bank(train_data, scale)
    validation = tensor_bank(validation_data, scale)
    del train_data, validation_data
    model = build_model(name, config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        betas=tuple(settings["betas"]),
        eps=settings["epsilon"],
        weight_decay=settings["weight_decay"],
    )
    limit = settings["max_optimizer_steps"] if steps is None else int(steps)
    if not 1 <= limit <= settings["max_optimizer_steps"]:
        raise ValueError("Invalid update count")
    batch = settings["circuit_batch_size"]
    micro = settings["circuit_microbatch_size"]
    if not 1 <= micro <= batch or batch % micro:
        raise ValueError("Microbatch must divide the circuit batch size")
    sampler = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(training[0]), generator=sampler)
    cursor = 0
    best = float("inf")
    best_step = 0
    for step in range(1, limit + 1):
        pieces = []
        need = batch
        while need:
            take = min(need, len(permutation) - cursor)
            pieces.append(permutation[cursor : cursor + take])
            cursor += take
            need -= take
            if cursor == len(permutation):
                permutation = torch.randperm(len(training[0]), generator=sampler)
                cursor = 0
        indices = torch.cat(pieces)
        valid_count = int(training[3][indices].sum())
        if not valid_count:
            raise ValueError("Training batch has no valid labels")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, settings)
        for start in range(0, batch, micro):
            ids = indices[start : start + micro]
            a, n, y, valid = [v[ids].to(device) for v in training]
            with autocast(device, settings["amp_bfloat16"]):
                prediction = model(a, n)
            loss = grouped_log10_loss(
                prediction.float(),
                y,
                valid,
                patterns=n,
                shape_weight=settings["shape_weight"],
            )
            # Weight by valid queries, preserving the global micro-averaged loss.
            (loss.total * loss.valid_count / valid_count).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), settings["gradient_clip_norm"]
        )
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient")
        optimizer.step()
        if step % settings["validation_interval_steps"] == 0 or step == limit:
            mse = validation_mse(
                model,
                validation,
                device,
                settings["validation_circuit_batch_size"],
                settings["amp_bfloat16"],
            )
            if not math.isfinite(mse):
                raise FloatingPointError("Nonfinite validation loss")
            if mse < best:
                best = mse
                best_step = step
                payload = {
                    "model_name": name,
                    "model_config": model.config.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "adjacency_scale": scale,
                    "step": step,
                    "validation_log_mse": mse,
                    "training_settings": settings,
                }
                torch.save(payload, root / "model.pt")
            with (root / "training.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "validation_log_mse": mse}) + "\n")
            print(
                f"step {step}: validation Log-MSE {mse:.7g}; best {best:.7g} at {best_step}",
                flush=True,
            )
    return root / "model.pt"
