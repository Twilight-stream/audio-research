"""Train the offline V0 baseline from a YAML configuration."""

import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nearfield_tse.models  # Explicit registry population for CLI use.
import nearfield_tse.losses
from nearfield_tse.train import Trainer
from nearfield_tse.utils.config import load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v0_tf_locoformer.yaml")
    parser.add_argument("--override", action="extend", nargs="+", default=[], metavar="KEY=VAL")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.override)
    if args.output_dir is not None:
        cfg["training"]["output_dir"] = str(args.output_dir)
    cfg["training"]["device"] = args.device
    trainer = Trainer(cfg)
    if args.resume is not None:
        trainer.resume(args.resume)
    trainer.fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
