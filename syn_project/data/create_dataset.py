"""
Prepares everything train_oneshot needs, in one command:

    python -m syn_project.data.create_dataset
    python -m syn_project.data.create_dataset --light   # small dataset (10,000 train, 1,000 val, 1,000 test) to test the code

1. Pretrained domain checkpoints: downloads the shimmer-ssd checkpoints into checkpoints/
   (domain_v.ckpt, the visual VAE, and domain_attr.ckpt, the attribute module).
2. Dataset: creates simple_shapes_dataset_biased_00 at the root of the repository. 500,000 train,
   50,000 val and 50,000 test images of 32x32 px, 3 shape categories. No image gets the
   category-specific "fixed" color (fixed_color_rate=0.0): color carries no information about the category.
3. VAE latents: encodes every image with domain_v.ckpt and saves the latents to
   <dataset>/saved_latents/<split>/domain_v.npy, which the v_latents domain reads.
4. Domain alignment split for seed 8, the seed of train_oneshot (see make_alignments.py).

--light only changes the number of images (the path stays the same, so the training scripts use it as is).
Steps whose output already exists are skipped, so the command can be run again after an interruption.
"""
import argparse
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from shimmer_ssd.cli.download import CHECKPOINTS_URL
from shimmer_ssd.cli.extract import save_v_latents
from simple_shapes_dataset.cli import create_dataset_biased
from simple_shapes_dataset.cli.download import downlad_file

from syn_project.data.make_alignments import make_alignments
from syn_project.utils.utils_train import DOMAIN_DEFAULT_CHECKPOINT, DOMAIN_V_CHECKPOINT

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"
CONFIG_DIR = ROOT / "config"
LATENT_NAME = "domain_v.npy"  # domain_data_args.v_latents.presaved_path in config/main.yaml
ALIGNMENT_SEEDS = [8]
LIGHT_SIZES = (10_000, 1_000, 1_000)  # train, val, test

# Color of the "fixed color" images of each category (HLS). Unused when fixed_color_rate=0.0.
CLASS_CONFIGS = {
    0: {"fixed_color_hls": np.array([60, 128, 255])},
    1: {"fixed_color_hls": np.array([0, 128, 255])},
    2: {"fixed_color_hls": np.array([120, 128, 255])},
}


def download_checkpoints() -> None:
    required = [DOMAIN_V_CHECKPOINT, DOMAIN_DEFAULT_CHECKPOINT]
    if all((CHECKPOINTS_DIR / name).exists() for name in required):
        print("[1/4] Checkpoints already present, skipped")
        return

    print(f"[1/4] Downloading the pretrained checkpoints from {CHECKPOINTS_URL}")
    CHECKPOINTS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHECKPOINTS_DIR) as tmp:
        archive = Path(tmp) / "simple_shapes_checkpoints.tar.gz"
        downlad_file(CHECKPOINTS_URL, archive)
        if not tarfile.is_tarfile(archive):
            raise SystemExit(
                f"The download from {CHECKPOINTS_URL} is not an archive (the server may have refused it). "
                f"Download it by hand and extract {', '.join(required)} into {CHECKPOINTS_DIR}."
            )
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(tmp)
        # The checkpoints may sit in a subfolder of the archive: move them to checkpoints/ directly
        for ckpt in Path(tmp).rglob("*.ckpt"):
            if not (CHECKPOINTS_DIR / ckpt.name).exists():
                shutil.move(ckpt, CHECKPOINTS_DIR / ckpt.name)

    missing = [name for name in required if not (CHECKPOINTS_DIR / name).exists()]
    if missing:
        raise SystemExit(f"Missing after download: {', '.join(missing)} in {CHECKPOINTS_DIR}")


def create_dataset(output: Path, train: int, val: int, test: int) -> None:
    if output.exists():
        print(f"[2/4] {output} already exists, skipped (delete it to regenerate it)")
        return

    print(f"[2/4] Creating the dataset in {output}")
    create_dataset_biased(
        seed=0,
        img_size=32,
        output_path=output,
        num_train_examples=train,
        num_val_examples=val,
        num_test_examples=test,
        min_scale=7,
        max_scale=14,
        min_lightness=46,
        max_lightness=256,
        max_train_size=None,
        domain_alignment=[],
        biased=True,
        fixed_color_rate=0.0,
        color_given_class=None,
        class_configs=CLASS_CONFIGS,
    )


def extract_latents(dataset: Path) -> None:
    if (dataset / "saved_latents" / "test" / LATENT_NAME).exists():
        print("[3/4] VAE latents already present, skipped")
        return

    print("[3/4] Extracting the VAE latents")
    # force=True: an interrupted run may have written train but not val / test
    save_v_latents(CHECKPOINTS_DIR / DOMAIN_V_CHECKPOINT, CONFIG_DIR, dataset, LATENT_NAME, force=True, argv=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "simple_shapes_dataset_biased_00")
    parser.add_argument("--train", type=int, default=500_000, help="Number of training images")
    parser.add_argument("--val", type=int, default=50_000, help="Number of validation images")
    parser.add_argument("--test", type=int, default=50_000, help="Number of test images")
    parser.add_argument("--light", action="store_true",
                        help="Small dataset to test the code: 10,000 train, 1,000 val and 1,000 test images")
    args = parser.parse_args()
    if args.light:
        args.train, args.val, args.test = LIGHT_SIZES

    download_checkpoints()
    create_dataset(args.output, args.train, args.val, args.test)
    extract_latents(args.output)
    print(f"[4/4] Domain alignment split (seed {', '.join(map(str, ALIGNMENT_SEEDS))})")
    make_alignments(args.output, ALIGNMENT_SEEDS)
    print("Done: you can now run python -m syn_project.train.train_oneshot")
