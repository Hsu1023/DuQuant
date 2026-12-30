"""Run H3 or Wan2.2 W4A4 conversion and inference."""
import argparse
import json
from pathlib import Path

from . import wan
from .linear import Config
from .smoke import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="Test four H3 ranks or two Wan2.2 experts offline")
    smoke.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    capture = commands.add_parser("capture", help="Sample paired BF16 teacher inputs")
    capture.add_argument("--prompts", type=Path, required=True)
    calibrate = commands.add_parser("calibrate", help="Derive rotations and pack one expert")
    reconstruct = commands.add_parser("reconstruct", help="Refit projection clip ratios without training")
    reconstruct.add_argument("--parent", type=Path, required=True)
    for cmd in (calibrate, reconstruct):
        cmd.add_argument("--side", choices=wan.SIDES, required=True)
        cmd.add_argument("--inputs", type=Path, required=True)
    generate = commands.add_parser("generate", help="Generate a BF16 or W4A4 video tensor")
    generate.add_argument("--weights", type=Path, help="Root containing both exported experts; omit for BF16")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--seed", type=int, default=42)
    for cmd in (smoke, capture, calibrate, reconstruct):
        cmd.add_argument("--config", required=True, type=Path)
    for cmd in (capture, calibrate, reconstruct, generate):
        cmd.add_argument("--checkpoint", required=True, type=Path)
    for cmd in (smoke, capture, calibrate, reconstruct, generate):
        cmd.add_argument("--output", required=True, type=Path)
    evaluate = commands.add_parser("evaluate", help="Measure error between matched raw video tensors")
    evaluate.add_argument("reference", type=Path)
    evaluate.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "evaluate":
        print(json.dumps(wan.evaluate(args.reference, args.candidate)))
    elif args.command == "generate":
        wan.generate(args.checkpoint, args.weights, args.prompt, args.seed, args.output)
    else:
        options = json.loads(args.config.read_text())
        if args.command == "smoke" and "geometry" in options:
            from .h3 import run as run_h3
            print(json.dumps(run_h3(args.config, args.output, args.device), indent=2, allow_nan=False))
            return
        config = Config(**options)
        if args.command == "smoke":
            print(json.dumps(run(args.output, args.device, config), indent=2, allow_nan=False))
        elif args.command == "capture":
            wan.capture(args.checkpoint, args.prompts, args.output, config)
        else:
            wan.export(args, config)


if __name__ == "__main__":
    main()
