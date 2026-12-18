"""Multipair-heralded Bell-state objective."""
from __future__ import annotations
import torch
from torch import nn
from phoracle.physics.tomography import IdealQSTBuresObjective, hartnett_spdc_bridge_qst_frame, hartnett_spdc_bridge_target


MULTIPAIR_2111_IDLER_PATTERN = (2, 1, 1, 1)


def _validated_idler_pattern(idler_pattern: tuple[int, ...]) -> tuple[int, ...]:
    pattern = tuple(int(value) for value in idler_pattern)
    if pattern != MULTIPAIR_2111_IDLER_PATTERN:
        raise ValueError("The active multipair Bell benchmark requires idler 2111")
    return pattern


def multipair_output_ancilla_photons(idler_pattern: tuple[int, ...]) -> int:
    """Ancilla photons required to leave two logical photons."""

    return sum(_validated_idler_pattern(idler_pattern)) - 2


def multipair_2111_qst_objective(
    oracle: nn.Module,
    *,
    setting_count: int = 32,
    seed: int = 2026081417,
    dtype: torch.dtype = torch.complex128,
    probability_floor: float = 1e-30,
    bures_epsilon: float = 1e-7,
    gradient_checkpointing: bool = True,
    analyzer_batching: bool = False,
) -> IdealQSTBuresObjective:
    """Build the four-source, nine-rail ``2111`` Bell QST objective."""

    return multipair_qst_objective(
        oracle,
        idler_pattern=MULTIPAIR_2111_IDLER_PATTERN,
        setting_count=setting_count,
        seed=seed,
        dtype=dtype,
        probability_floor=probability_floor,
        bures_epsilon=bures_epsilon,
        gradient_checkpointing=gradient_checkpointing,
        analyzer_batching=analyzer_batching,
    )


def multipair_qst_objective(
    oracle: nn.Module,
    *,
    idler_pattern: tuple[int, ...],
    setting_count: int = 32,
    seed: int = 2026081417,
    dtype: torch.dtype = torch.complex128,
    probability_floor: float = 1e-30,
    bures_epsilon: float = 1e-7,
    gradient_checkpointing: bool = True,
    analyzer_batching: bool = False,
) -> IdealQSTBuresObjective:
    """Build a four-source, nine-rail multipair Bell QST objective."""

    pattern = _validated_idler_pattern(idler_pattern)
    frame = hartnett_spdc_bridge_qst_frame(
        setting_count=setting_count,
        seed=seed,
        dtype=dtype,
    )
    return IdealQSTBuresObjective(
        oracle,
        frame,
        idler_pattern=pattern,
        target_states=hartnett_spdc_bridge_target(frame),
        signal_rails=(0, 1, 2, 3),
        idler_rails=(4, 5, 6, 7),
        fixed_signal_occupations={8: multipair_output_ancilla_photons(pattern)},
        candidate_mode_count=5,
        analyzer_candidate_modes=(0, 1, 2, 3),
        rail_count=9,
        probability_floor=probability_floor,
        bures_epsilon=bures_epsilon,
        gradient_checkpointing=gradient_checkpointing,
        analyzer_batching=analyzer_batching,
    )
