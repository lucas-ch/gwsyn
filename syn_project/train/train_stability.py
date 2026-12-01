"""
Training of the base model (attr, v_latents, color) for the stability analysis (notebooks/stability.ipynb),
like base_model_126_100ep_small (formerly train_oneshot_40ep.py): each epoch is limited to
--batches-per-epoch batches (Lightning's limit_train_batches), to closely follow the beginning of training.

    python -m syn_project.train.train_stability                        # seed 126, 2000 epochs of 25 batches
    python -m syn_project.train.train_stability --seed 3 --max-epochs 200 --batches-per-epoch 10
    python -m syn_project.train.train_stability --contrastive 0.1      # contrastive coef of the YAML
    CUDA_VISIBLE_DEVICES=1 python -m syn_project.train.train_stability # choice of GPU

Run: checkpoints/syn/base_model_{seed}_{max_epochs}ep_small/ (can be changed with --condition-fmt).
Checkpoints: save-epoch={e}.ckpt for e in SAVE_EPOCHS and for the last epoch, plus
epoch={best}.ckpt / last.ckpt (best val/loss), readable by get_global_workspace(epoch=e).

25 batches x 2048 = ~51k examples per epoch (~1/10 of a full epoch of 500k, ~243 steps):
2000 epochs = 50,000 steps, i.e. ~200 full epochs. Since the train loader is shuffled and reloaded at each
epoch, each epoch sees a different random subset of the dataset.
Contrastive loss coefficient set by --contrastive (default 1, instead of 0.1 in the YAML); the
other coefficients are those of the YAML. OneCycleLR scheduler over config.training.max_steps, set to
max_epochs x batches_per_epoch (otherwise OneCycleLR crashes beyond the 9720 steps of the YAML).
"""
import argparse
import os

import torch
from lightning import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, Callback, ModelCheckpoint
from shimmer_ssd.config import load_config
from ..utils.utils_train import *


PROJECT_NAME = "syn"
DATA = "biased_00"
MODULES = ['attr', 'v_latents', 'color']
EXCLUDE_COLORS = True
CUSTOM_HPARAMS = {"temperature": 1, "alpha": 0.5}

DEFAULT_SEED = 8
DEFAULT_MAX_EPOCHS = 300
DEFAULT_CONTRASTIVE = 0.1
DEFAULT_BATCHES_PER_EPOCH = 25
DEFAULT_CONDITION = "base_model_{seed}_{max_epochs}ep_small_lowcont"
# Epochs sauvegardées (la dernière epoch est toujours sauvegardée en plus)
SAVE_EPOCHS = list(range(1, 11)) + [15, 20, 25, 30, 40, 50] + list(range(100, 100001, 100))  # filtrées à <= max_epochs


class EpochListCheckpoint(Callback):
    """Sauvegarde save-epoch={epoch}.ckpt pour chaque epoch de `epochs` (même nommage que
    CustomFlexibleCheckpoint, compatible avec get_global_workspace(epoch=...))."""

    def __init__(self, dirpath, epochs):
        super().__init__()
        self.dirpath = dirpath
        self.epochs = set(epochs)
        os.makedirs(dirpath, exist_ok=True)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch in self.epochs:
            trainer.save_checkpoint(f"{self.dirpath}/save-epoch={epoch}.ckpt")


def make_config(seed, contrastive, max_steps):
    clean_names = [m.replace("_", "") for m in sorted(MODULES)]
    config = load_config(f"{ROOT_PATH}/config", use_cli=False, load_files=[f"{'_'.join(clean_names)}.yaml"])
    config.dataset.path = f"{ROOT_PATH}/simple_shapes_dataset_{DATA}"
    config.training.batch_size = 2048
    config.max_train_size = 500000
    config.seed = seed
    config.global_workspace.loss_coefficients.update({"contrastives": contrastive})
    config.training.max_steps = max_steps
    return config


def train(seed, condition, max_epochs, batches_per_epoch, save_epochs, contrastive):
    config = make_config(seed, contrastive, max_steps=max_epochs * batches_per_epoch)
    hparams = {"temperature": 1, "alpha": 1, **CUSTOM_HPARAMS}

    save_training_params_pickle({
        "experiment_name": condition,
        "exclude_colors": EXCLUDE_COLORS,
        "apply_custom_init": True,
        "config": config,
        "custom_hparams": CUSTOM_HPARAMS,
        "modules": MODULES,
        "attention_tree_config": None,
        "attention_init": None,
        "attention_weight": 1.0,
        "max_epochs": max_epochs,
        "save_epochs": save_epochs,
        "train_batches_per_epoch": batches_per_epoch,
        "loss_coefficients": dict(config.global_workspace.loss_coefficients),
        "max_steps": config.training.max_steps,
    }, PROJECT_NAME, condition)

    data_module = setup_data_module(config.dataset.path, config, exclude_colors=EXCLUDE_COLORS, modules=MODULES)
    global_workspace, _ = setup_global_workspace(
        config, hparams,
        exclude_colors=EXCLUDE_COLORS,
        apply_custom_init=True,
        load_from_checkpoint=False,
        modules=MODULES,
        modules_to_freeze=[],
        attention_tree_config=None,
        attention_init=None,
        attention_weight=1.0,
    )

    checkpoint_dir = config.default_root_dir / PROJECT_NAME / condition / "checkpoints"
    print(f"Checkpoints : {checkpoint_dir}")
    print(f"{max_epochs} epochs x {batches_per_epoch} batches de {config.training.batch_size} "
          f"= {max_epochs * batches_per_epoch} steps ; epochs sauvegardées : {save_epochs}", flush=True)
    print(f"loss_coefficients = {dict(config.global_workspace.loss_coefficients)}", flush=True)

    callbacks = [
        LearningRateMonitor(logging_interval='step'),
        ModelCheckpoint(dirpath=checkpoint_dir, filename="{epoch}", monitor="val/loss",
                        mode="min", save_last="link", save_top_k=1),
        EpochListCheckpoint(dirpath=checkpoint_dir, epochs=save_epochs),
        FixAttentionLR(attention_lr=global_workspace.attention_lr, attention_group_idx=1),
    ]

    trainer = Trainer(
        logger=None,
        max_epochs=max_epochs,
        limit_train_batches=batches_per_epoch,
        default_root_dir=config.default_root_dir,
        callbacks=callbacks,
        precision=config.training.precision,
        accelerator=config.training.accelerator,
        devices=config.training.devices,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="value",
        reload_dataloaders_every_n_epochs=1,
    )
    trainer.fit(global_workspace, data_module)
    trainer.validate(global_workspace, data_module, "best")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--batches-per-epoch", type=int, default=DEFAULT_BATCHES_PER_EPOCH,
                        help="Nombre de batches (de 2048 exemples) par epoch")
    parser.add_argument("--contrastive", type=float, default=DEFAULT_CONTRASTIVE,
                        help="Coefficient de la loss contrastive")
    parser.add_argument("--condition-fmt", type=str, default=DEFAULT_CONDITION,
                        help="Nom du run, {seed} et {max_epochs} sont remplacés")
    parser.add_argument("--force", action="store_true", help="Relance même si le run existe déjà")
    args = parser.parse_args()

    condition = args.condition_fmt.format(seed=args.seed, max_epochs=args.max_epochs)
    if not args.force and os.path.lexists(f"{ROOT_PATH}/checkpoints/{PROJECT_NAME}/{condition}/checkpoints/last.ckpt"):
        raise SystemExit(f"{condition} existe déjà (--force pour relancer)")

    save_epochs = sorted({e for e in SAVE_EPOCHS if e <= args.max_epochs} | {args.max_epochs})
    train(args.seed, condition, args.max_epochs, args.batches_per_epoch, save_epochs, args.contrastive)
