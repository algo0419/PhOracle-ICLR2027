"""Commands for data generation, model training and circuit discovery."""

import argparse
from pathlib import Path
import torch
from .config import load_config
from .models.factory import MODEL_NAMES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--threads", type=int, default=4, help="CPU threads used by PyTorch"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def device(p):
        p.add_argument("--device", default="cuda")

    def output(p):
        p.add_argument("--output", type=Path, required=True)

    def subset(p):
        p.add_argument("--start", type=int, default=0)
        p.add_argument("--count", type=int)

    source = commands.add_parser("sources", help="Generate physical source covariances")
    output(source)
    device(source)
    source.add_argument("--midpoints", action="store_true")
    source.add_argument("--energies", type=float, nargs="+")
    generate = commands.add_parser("generate", help="Generate a GBSBench split")
    output(generate)
    device(generate)
    subset(generate)
    generate.add_argument(
        "--split", choices=["train", "validation", "test"], required=True
    )
    ood = commands.add_parser(
        "ood", help="Generate source-energy, signature or temporal OOD data"
    )
    ood.add_argument(
        "kind", choices=["source_energy", "collision_signature", "temporal"]
    )
    output(ood)
    device(ood)
    subset(ood)
    ood.add_argument("--source-root", type=Path)
    ood.add_argument("--delays", type=float, nargs="+")
    train = commands.add_parser("train", help="Train PhOracle or one baseline")
    output(train)
    device(train)
    train.add_argument("--model", choices=MODEL_NAMES, default="phoracle")
    train.add_argument(
        "--data",
        type=Path,
        help="Use a generated split, e.g. collision-signature training data",
    )
    train.add_argument(
        "--steps", type=int, help="Stop early; the configured schedule is retained"
    )
    evaluate = commands.add_parser("evaluate", help="Evaluate a trained model")
    device(evaluate)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument(
        "--split",
        choices=["validation", "test", "source_energy", "collision_signature"],
        default="test",
    )
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--count", type=int)
    discover = commands.add_parser("discover", help="Optimize a Bell-state circuit")
    device(discover)
    output(discover)
    discover.add_argument("--task", choices=["single_pair", "multipair"], required=True)
    discover.add_argument(
        "--method", choices=["phoracle", "reference"], default="phoracle"
    )
    discover.add_argument("--checkpoint", type=Path)
    discover.add_argument("--energies", type=float, nargs="+")
    discover.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if hasattr(args, "start") and args.start < 0:
        parser.error("--start must be nonnegative")
    if hasattr(args, "count") and args.count is not None and args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    if args.command == "sources":
        from .physics.sources import generate_sources

        generate_sources(
            config, args.output, args.device, args.midpoints, args.energies
        )
    elif args.command == "generate":
        from .data.generate import generate_benchmark

        generate_benchmark(
            config, args.split, args.output, args.device, args.start, args.count
        )
    elif args.command == "ood":
        from .data.ood import prepare_signatures, generate_energy_ood, generate_temporal

        if args.kind == "collision_signature":
            prepare_signatures(config, args.output)
        elif args.kind == "source_energy":
            generate_energy_ood(
                config,
                args.output,
                args.device,
                args.start,
                args.count,
                args.source_root,
            )
        else:
            generate_temporal(
                config, args.output, args.device, args.start, args.count, args.delays
            )
    elif args.command == "train":
        from .train import train

        train(config, args.model, args.output, args.device, args.data, args.steps)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(
            config, args.checkpoint, args.split, args.device, args.output, args.count
        )
    else:
        from .optimization.discover import discover

        discover(
            config,
            args.task,
            args.method,
            args.output,
            args.device,
            args.checkpoint,
            args.energies,
            args.seeds,
        )


if __name__ == "__main__":
    main()
