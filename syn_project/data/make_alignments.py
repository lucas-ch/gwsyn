"""
Creates the domain alignment splits of simple_shapes_dataset_biased_00 used for training.

    python -m syn_project.data.make_alignments                   # seed 8 (the seed of train_oneshot)
    python -m syn_project.data.make_alignments --seeds 0 1 2
    python -m syn_project.data.make_alignments --start 0 --end 9 # seeds 0 to 9

For each seed, the train / val / test splits pair the domains as in config/attr_color_vlatents.yaml
(v, color, attr and attr,color,v, all at 1.0), over the first 500,000 training examples. They are written
to <dataset>/domain_splits_v2/. Seeds whose split already exists are skipped.
"""
import argparse
from pathlib import Path

import numpy as np

from simple_shapes_dataset.cli.alignments import create_domain_split

ROOT = Path(__file__).resolve().parents[2]
DOMAIN_ALIGNMENT = [("v", 1.0), ("color", 1.0), ("attr", 1.0), ("attr,color,v", 1.0)]
MAX_TRAIN_SIZE = 500_000


def split_exists(dataset: Path, seed: int) -> bool:
    # The split is named after the number of examples used: MAX_TRAIN_SIZE, or fewer for a small dataset
    n_train = np.load(dataset / "train_labels.npy", mmap_mode="r").shape[0]
    name = f"train_attr:1.0_attr,color,v:1.0_color:1.0_v:1.0_seed:{seed}_ms:{min(n_train, MAX_TRAIN_SIZE)}_domain_split.npy"
    return (dataset / "domain_splits_v2" / name).exists()


def make_alignments(dataset: Path, seeds: list[int]) -> None:
    for seed in seeds:
        if split_exists(dataset, seed):
            print(f"seed {seed}: split already exists, skipped")
            continue
        create_domain_split(seed, dataset, DOMAIN_ALIGNMENT, MAX_TRAIN_SIZE)
        print(f"seed {seed}: split created")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[8], help="Seeds to create (default: 8)")
    parser.add_argument("--start", type=int, default=None, help="First seed (with --end, replaces --seeds)")
    parser.add_argument("--end", type=int, default=None, help="Last seed (included)")
    parser.add_argument("--dataset", type=Path, default=ROOT / "simple_shapes_dataset_biased_00")
    args = parser.parse_args()

    if (args.start is None) != (args.end is None):
        parser.error("--start and --end must be given together")
    seeds = list(range(args.start, args.end + 1)) if args.start is not None else args.seeds

    if not args.dataset.is_dir():
        raise SystemExit(f"Dataset not found: {args.dataset} (create it with python -m syn_project.data.create_dataset)")

    make_alignments(args.dataset, seeds)
