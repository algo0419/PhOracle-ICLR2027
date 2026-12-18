"""Construct PhOracle or a baseline from the shared configuration."""

from copy import deepcopy
from .phoracle import PhOracle
from .baselines import GenericAdjacencyBaseline

MODEL_NAMES = (
    "phoracle",
    "query_only",
    "additive",
    "resmlp",
    "cnn",
    "block_transformer",
)


def build_model(name, config):
    if name == "phoracle":
        return PhOracle(config["model"])
    return GenericAdjacencyBaseline(config["baselines"][name]["model"])


def training_settings(name, config):
    settings = deepcopy(config["training"])
    if name != "phoracle":
        for key in ("learning_rate", "shape_weight"):
            settings[key] = config["baselines"][name][key]
    return settings
