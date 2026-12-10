"""Selectively download one X-ASR chunk variant; dry-run performs no I/O."""

import argparse
import json
from pathlib import Path
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("160ms", "480ms", "960ms", "1920ms"), default="160ms")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/x_asr"))
    parser.add_argument("--repo-id", default="Gilgamesh-J/X-ASR-zh-en")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    pattern = f"deployment/models/chunk-{args.variant}-model/*"
    print(json.dumps({"repo_id": args.repo_id, "allow_patterns": [pattern],
                      "local_dir": str(args.output_dir), "dry_run": args.dry_run}, indent=2))
    if args.dry_run:
        return 0
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        print("ModelScope is required for downloads. Run: python -m pip install modelscope", file=sys.stderr)
        return 2
    snapshot_download(args.repo_id, allow_patterns=[pattern], local_dir=str(args.output_dir))
    print(f"Model directory: {args.output_dir / 'deployment/models' / f'chunk-{args.variant}-model'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
