"""Run data preparation, training, holdout evaluation and slides for fixed seeds."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from src.international_data import configured_markets
from src.settings import PROJECT_ROOT, Settings


def run_project(seeds: list[int], workers: int, results_root: Path) -> Path:
    """Reproduce one study. Different seed sets have independent output directories."""
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        raise ValueError("Use distinct integer seeds between 0 and 4294967295.")
    if workers < 1:
        raise ValueError("workers must be positive")
    seeds = sorted(seeds)
    seed_args = [str(seed) for seed in seeds]
    folder = results_root.resolve() / ("seeds-" + "-".join(seed_args))
    folder.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env()
    parquet = (PROJECT_ROOT / settings.parquet_path).resolve()
    data_dir = parquet.parent
    env = {**os.environ, "BBG_PARQUET": str(parquet), "RESULTS_DIR": str(folder), "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(module: str, *args: str) -> None:
        subprocess.run([sys.executable, "-m", module, *args], cwd=PROJECT_ROOT, env=env, check=True)

    run("src.international_data")
    # Refuse stale checkpoints after a Terminal refresh or a training code change.
    # Exclude reporting code so a figure can be regenerated without retraining.
    inputs = [spec.parquet_path(data_dir) for spec in configured_markets(parquet).values()]
    inputs += [PROJECT_ROOT / "src" / name for name in (
        "features.py", "regimes.py", "market_frame.py", "backtest.py", "env.py", "train.py",
        "international.py")]
    inputs.append(PROJECT_ROOT / "uv.lock")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    provenance = folder / "inputs.json"
    if provenance.exists() and json.loads(provenance.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Inputs changed for {folder}. Choose another --results-root for the new study.")
    provenance.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    run("src.train", "--seeds", *seed_args, "--workers", str(workers))
    run("src.evaluate")
    run("src.international", "--seeds", *seed_args, "--workers", str(workers))
    run("src.report", "--extra-metrics", *(str(folder / "international" / m / "metrics.csv")
                                           for m in ("de", "jp")))
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--results-root", type=Path, default=Settings.from_env().results_dir)
    args = parser.parse_args()
    print(f"Completed study in {run_project(args.seeds, args.workers, args.results_root)}")


if __name__ == "__main__":
    main()
