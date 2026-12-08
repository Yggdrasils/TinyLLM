"""Train and evaluate frozen BPE candidates from one experiment configuration."""

import argparse
from pathlib import Path

from llm.config import load_config
from llm.tokenization.experiment import run_tokenizer_experiment


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tokenizer.yaml"))
    args = parser.parse_args(argv)
    return run_tokenizer_experiment(load_config(args.config))


if __name__ == "__main__":
    main()
