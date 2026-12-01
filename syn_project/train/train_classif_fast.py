"""
Trains the shape classifier on a seeds x sizes grid, from a frozen base model (base_model_0 by default).
The classifier is the decoder of the GW domain named "action" in the code; it predicts the shape category.
Runs are named action_fast_bm0_<seed>_<size>.

Modules: the classifier ("action") is trained; attr, v_latents, color are frozen and loaded from --base-model.
The size (hidden_dim of the classifier's GW encoder and decoder) is set by --sizes, not by the YAML.

Everything is frozen except the classifier's GW decoder and the attention weights (raw_weights).
The leaves (v_latents, attr, color, color2, attr2 = encode/decode of the frozen base model) therefore
depend only on the input: they are computed once per base model (disk cache), then each run
only trains

    z = sum_i softmax(raw_weights)_i * leaf_i   ->   action GW decoder   ->   cross-entropy(category)

on these tensors, already on the GPU. What is kept identical to a Lightning run through train_global_workspace:
    - GW construction (setup_global_workspace: weight init with the seed, loading of the base model);
    - optimizer and scheduler (MyGlobalWorkspace.configure_optimizers: AdamW 2 groups + OneCycleLR);
    - attention lr set to attention_lr after each step (FixAttentionLR);
    - gradient_clip_val=1.0 in "value" mode (applied after the x10000 of the hook on raw_weights);
    - number of steps per epoch (size of the repeated dataset // batch_size, drop_last);
    - checkpoints: save-epoch={n}.ckpt, epoch={best}.ckpt and last.ckpt = best val (like the
      ModelCheckpoint(monitor="val/loss", save_last="link") of train_global_workspace), same state_dict format.
The custom loss (GW between attr, v_latents, color) is not computed: all its parameters are frozen,
it gives no gradient. Only the order of the batches differs (drawn with torch.randperm).

    python -m syn_project.train.train_classif_fast                    # seeds 0 to 9 x sizes 8..256
    python -m syn_project.train.train_classif_fast --start 0 --end 50 --sizes 8 32
    python -m syn_project.train.train_classif_fast --gpu 1 --base-model base_model_2 --condition-fmt "fast_{seed}_{size}"
    python -m syn_project.train.train_classif_fast --force            # rerun even finished runs
    python -m syn_project.train.train_classif_fast --recompute-leaves # recompute the leaves cache

All runs run one after another in this process (each run takes only a few seconds to minutes).
"""
import argparse
import os
import time

import lightning
import torch
import torch.nn.functional as F
from lightning.fabric.utilities.apply_func import move_data_to_device

from shimmer_ssd.config import load_config

from ..utils.utils_train import *


PROJECT_NAME = "syn"
DATA = "biased_00"
MODULES = ['attr', 'v_latents', 'action', 'color']
MODULES_TO_FREEZE = ['attr', 'v_latents', 'color']
EXCLUDE_COLORS = True
CUSTOM_HPARAMS = {
    "temperature": 1,
    "alpha": 0.5,
}
ATTENTION_WEIGHT = 1.0
ATTENTION_INIT = None

DEFAULT_BASE_MODEL = "base_model_0"
DEFAULT_SIZES = [2, 4, 8, 16, 32, 64, 128, 256]
DEFAULT_CONDITION = "action_fast_bm0_{seed}_{size}"
SAVE_EPOCHS = [1, 2, 5, 10, 20, 30, 50, 70, 100]
GRAD_CLIP_VALUE = 1.0   # = gradient_clip_val du Trainer de train_global_workspace


def attention_tree_config():
    return AttentionTreeConfig(
        level0_domains=["v_latents"],
        level1_domains=["attr", "color"],
        level2_domains=[
            Level2Spec(from_domain="attr", target_domain="color"),  # v_latents -> attr -> color
            Level2Spec(from_domain="color", target_domain="attr"),  # v_latents -> color -> attr
        ],
    )


def make_config(seed, size):
    """Config d'un run action."""
    clean_names = [m.replace("_", "") for m in sorted(MODULES)]
    config = load_config(f"{ROOT_PATH}/config", use_cli=False,
                         load_files=[f"{'_'.join(clean_names)}.yaml"])
    config.dataset.path = f"{ROOT_PATH}/simple_shapes_dataset_{DATA}"
    config.training.batch_size = 2048
    config.max_train_size = 500000
    config.seed = seed
    set_gw_hidden_dim(config, "action", size)
    return config


def ckpt_dir(condition):
    return f"{ROOT_PATH}/checkpoints/{PROJECT_NAME}/{condition}/checkpoints"


def base_ckpt_path(base_model):
    return f"{ROOT_PATH}/checkpoints/{PROJECT_NAME}/{base_model}/checkpoints/last.ckpt"


def build_gw(seed, size, base_model, device, tree_config=None):
    """GW construit exactement comme dans train_global_workspace (modèle de base chargé, modules gelés)."""
    config = make_config(seed, size)
    hparams = {"temperature": 1, "alpha": 1, **CUSTOM_HPARAMS}
    gw, _ = setup_global_workspace(
        config, hparams,
        exclude_colors=EXCLUDE_COLORS,
        apply_custom_init=True,
        load_from_checkpoint=True,
        gw_checkpoint_path=base_ckpt_path(base_model),
        modules=MODULES,
        modules_to_freeze=MODULES_TO_FREEZE,
        attention_tree_config=tree_config if tree_config is not None else attention_tree_config(),
        attention_init=ATTENTION_INIT,
        attention_weight=ATTENTION_WEIGHT,
    )
    gw.to(device)
    gw.on_train_start()        # gèle les encodeurs/décodeurs GW de MODULES_TO_FREEZE
    gw.on_train_epoch_start()  # et les passe en eval
    return gw, config


def paired_key(datasets):
    return next(k for k in datasets if len(k) > 1)


@torch.no_grad()
def compute_leaves_split(gw, loader, key, device):
    """Feuilles [N, n_feuilles, latent_dim] et catégories [N] sur un dataloader (non mélangé)."""
    loss = gw.loss_mod.attention_loss
    names = loss.tree_config.all_score_names()
    all_leaves, all_targets = [], []
    for batch in loader:
        if isinstance(batch, tuple):   # CombinedLoader : (batch, batch_idx, dataloader_idx)
            batch = batch[0]
        if key not in batch:           # le loader peut renvoyer {key: data} ou directement data
            batch = {key: batch}
        batch = move_data_to_device({key: batch[key]}, device)
        latents = gw.encode_domains(batch)
        leaves = loss._compute_leaves(latents, key)
        all_leaves.append(torch.stack([leaves[n] for n in names], dim=1).cpu())
        all_targets.append(torch.argmax(batch[key]["attr"][0], dim=1).cpu())
    return torch.cat(all_leaves), torch.cat(all_targets)


def get_leaves(base_model, device, recompute=False):
    """Charge (ou calcule et met en cache) les feuilles train/val du modèle de base."""
    cache = f"{ROOT_PATH}/checkpoints/{PROJECT_NAME}/{base_model}/action_leaves_{DATA}.pt"
    if os.path.isfile(cache) and not recompute:
        data = torch.load(cache, map_location="cpu")
        print(f"Feuilles chargées depuis {cache}")
    else:
        print(f"Calcul des feuilles de {base_model} -> {cache}")
        t0 = time.time()
        gw, config = build_gw(0, DEFAULT_SIZES[0], base_model, device)   # seed/taille : sans effet sur les feuilles
        dm = setup_data_module(config.dataset.path, config, exclude_colors=EXCLUDE_COLORS, modules=MODULES)
        dm.setup("fit")
        key = paired_key(dm.train_dataset)
        train_loader = dm.train_dataloader(shuffle=False, drop_last=False).iterables[key]
        val_loader = dm.val_dataloader().iterables[paired_key(dm.val_dataset)]
        train = compute_leaves_split(gw, train_loader, key, device)
        val = compute_leaves_split(gw, val_loader, paired_key(dm.val_dataset), device)
        data = {
            "score_names": gw.loss_mod.attention_loss.tree_config.all_score_names(),
            "train_leaves": train[0], "train_targets": train[1],
            "val_leaves": val[0], "val_targets": val[1],
            # taille du dataset répété : fixe le nombre de steps par epoch, comme avec le DataLoader Lightning
            "train_epoch_size": max(len(d) for d in dm.train_dataset.values()),
            "batch_size": config.training.batch_size,
        }
        torch.save(data, cache)
        print(f"Feuilles calculées en {time.time() - t0:.0f} s : train {tuple(train[0].shape)}, val {tuple(val[0].shape)}")
        del gw
    return data


def attention_forward(gw, leaves):
    """Même calcul que MyAttentionGWLosses.step, à partir des feuilles empilées."""
    attention = gw.loss_mod.attention
    weights = torch.softmax(attention.raw_weights, dim=0)
    z = (weights[None, :, None] * leaves).sum(dim=1)
    return gw.gw_mod.gw_decoders["action"](z)


@torch.no_grad()
def evaluate(gw, leaves, targets, batch_size):
    total_loss, correct = 0.0, 0
    for i in range(0, len(targets), batch_size):
        pred = attention_forward(gw, leaves[i:i + batch_size])
        y = targets[i:i + batch_size]
        total_loss += F.cross_entropy(pred, y, reduction="sum").item()
        correct += (pred.argmax(1) == y).sum().item()
    return total_loss / len(targets), correct / len(targets)


def save_ckpt(gw, path, epoch, step):
    # "pytorch-lightning_version" est requis par MyGlobalWorkspace.load_from_checkpoint (notebooks)
    # ainsi que "hyper_parameters" (arguments du constructeur, comme dans un checkpoint Lightning)
    torch.save({"state_dict": gw.state_dict(), "epoch": epoch, "global_step": step,
                "pytorch-lightning_version": lightning.__version__,
                "hparams_name": gw._hparams_name, "hyper_parameters": dict(gw.hparams)}, path)


def train_one_run(seed, size, condition, base_model, max_epochs, data, device,
                  tree_config=None, extra_params=None):
    """tree_config : arbre d'attention du run (défaut : arbre complet). Ses feuilles doivent être un
    sous-ensemble de celles du cache (data["score_names"]) ; seules celles-ci sont envoyées sur le GPU.
    extra_params : entrées ajoutées au pickle des paramètres d'entraînement."""
    if tree_config is None:
        tree_config = attention_tree_config()
    gw, config = build_gw(seed, size, base_model, device, tree_config)
    names = gw.loss_mod.attention_loss.tree_config.all_score_names()
    missing = [n for n in names if n not in data["score_names"]]
    assert not missing, f"Feuilles absentes du cache : {missing}"
    cols = [data["score_names"].index(n) for n in names]

    save_training_params_pickle({
        "experiment_name": condition,
        "exclude_colors": EXCLUDE_COLORS,
        "apply_custom_init": True,
        "config": config,
        "custom_hparams": CUSTOM_HPARAMS,
        "modules": MODULES,
        "attention_tree_config": tree_config,
        "attention_init": ATTENTION_INIT,
        "attention_weight": ATTENTION_WEIGHT,
        "max_epochs": max_epochs,
        "base_model": base_model,
        "fast_precomputed_leaves": True,
        **(extra_params or {}),
    }, PROJECT_NAME, condition)

    # Une seule feuille : softmax(1 poids) = 1 exactement, aucun gradient possible -> on gèle raw_weights
    if len(names) == 1:
        gw.loss_mod.attention.raw_weights.requires_grad_(False)

    opt_conf = gw.configure_optimizers()
    optimizer, scheduler = opt_conf["optimizer"], opt_conf["lr_scheduler"]["scheduler"]
    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]

    train_leaves = data["train_leaves"][:, cols].to(device)
    train_targets = data["train_targets"].to(device)
    val_leaves = data["val_leaves"][:, cols].to(device)
    val_targets = data["val_targets"].to(device)
    n_train = len(train_targets)
    batch_size = config.training.batch_size
    steps_per_epoch = data["train_epoch_size"] // batch_size   # drop_last=True

    directory = ckpt_dir(condition)
    os.makedirs(directory, exist_ok=True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_loss, best_path, step = float("inf"), None, 0
    t0 = time.time()

    gw.gw_mod.gw_decoders["action"].train()
    for epoch in range(max_epochs):
        # même échantillonnage que RepeatedDataset + DataLoader(shuffle=True, drop_last=True)
        order = torch.randperm(data["train_epoch_size"], generator=generator) % n_train
        order = order.to(device)
        for b in range(steps_per_epoch):
            idx = order[b * batch_size:(b + 1) * batch_size]
            pred = attention_forward(gw, train_leaves[idx])
            loss = ATTENTION_WEIGHT * F.cross_entropy(pred, train_targets[idx], reduction="mean")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(params, GRAD_CLIP_VALUE)
            optimizer.step()
            scheduler.step()
            optimizer.param_groups[1]["lr"] = gw.attention_lr   # FixAttentionLR
            step += 1

        gw.gw_mod.gw_decoders["action"].eval()
        val_loss, val_acc = evaluate(gw, val_leaves, val_targets, batch_size)
        gw.gw_mod.gw_decoders["action"].train()

        n = epoch + 1
        if n in SAVE_EPOCHS:
            save_ckpt(gw, f"{directory}/save-epoch={n}.ckpt", n, step)
        if val_loss < best_loss:   # ModelCheckpoint(monitor="val/loss", save_top_k=1)
            if best_path is not None and os.path.exists(best_path):
                os.remove(best_path)
            best_loss, best_path = val_loss, f"{directory}/epoch={epoch}.ckpt"
            save_ckpt(gw, best_path, n, step)

        if n == 1 or n % 10 == 0 or n == max_epochs:
            w = torch.softmax(gw.loss_mod.attention.raw_weights.detach(), 0).tolist()
            weights = " ".join(f"{name}={v:.3f}" for name, v in zip(names, w))
            print(f"  epoch {n:3d} | val CE {val_loss:.4f} acc {val_acc:.3f} | {weights}", flush=True)

    # last.ckpt -> meilleur checkpoint val, comme save_last="link"
    last = f"{directory}/last.ckpt"
    if os.path.lexists(last):
        os.remove(last)
    os.symlink(os.path.basename(best_path), last)
    print(f"  {condition} terminé en {time.time() - t0:.0f} s, last.ckpt -> {os.path.basename(best_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=int, default=0, help="Première seed (incluse)")
    parser.add_argument("--end", type=int, default=9, help="Dernière seed (incluse)")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES, help="Tailles du module action")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--condition-fmt", type=str, default=DEFAULT_CONDITION,
                        help="Nom des runs, {seed} et {size} sont remplacés")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--force", action="store_true", help="Relance les runs déjà terminés")
    parser.add_argument("--recompute-leaves", action="store_true", help="Recalcule le cache des feuilles")
    args = parser.parse_args()

    if not os.path.isfile(base_ckpt_path(args.base_model)):
        raise SystemExit(f"Modèle de base introuvable : {base_ckpt_path(args.base_model)}")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    data = get_leaves(args.base_model, device, recompute=args.recompute_leaves)

    results = {}
    for seed in range(args.start, args.end + 1):
        for size in args.sizes:
            condition = args.condition_fmt.format(seed=seed, size=size)
            if not args.force and os.path.lexists(f"{ckpt_dir(condition)}/last.ckpt"):
                print(f"[SKIP] {condition} : déjà entraîné")
                results[condition] = "skip"
                continue
            print(f"[{time.strftime('%F %T')}] START {condition}", flush=True)
            try:
                train_one_run(seed, size, condition, args.base_model, args.max_epochs, data, device)
                results[condition] = "ok"
            except Exception as e:
                results[condition] = f"ÉCHEC : {type(e).__name__}: {e}"
                print(f"  {results[condition]}", flush=True)

    print("\nRésumé :")
    for condition, status in results.items():
        print(f"  {condition:<30} {status}")
