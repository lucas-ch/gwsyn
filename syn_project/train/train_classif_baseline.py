"""
Shape classifier baselines with a forced "pure" selection: the classifier (decoder of the GW domain
named "action" in the code) receives only one leaf of the attention tree.

    python -m syn_project.train.train_classif_baseline         # seeds 0..4 x 6 sizes x 3 selections
    python -m syn_project.train.train_classif_baseline --selections color2 --action-sizes 32 64
    python -m syn_project.train.train_classif_baseline --start 0 --end 9
    python -m syn_project.train.train_classif_baseline --force # rerun runs that are already finished

Available selections:
    v_latents : level 0, g = encode(v_latents)                                (z = g_v_latents)
    attr      : level 1, v_latents -> attr                                    (z = g_attr)
    color2    : level 2, v_latents -> attr -> color                           (z = g_color2)

The attention tree contains a single leaf: softmax over a single weight = exactly 1,
no gradient, so the selection is strictly forced. The runs are named baseline_<selection>_<seed>_<size>.

Fast training (see train_classif_fast): the leaves of the frozen base model are read from the cache
action_leaves_<data>.pt (computed once per base model, shared with train_classif_fast), only the
column of the selection is used, and only the action's GW decoder receives gradients
(raw_weights is frozen, the GW custom loss is not computed). All runs run in this process.
"""
import argparse
import os
import time

import torch

from ..utils.utils_train import *
from .train_classif_fast import ckpt_dir, base_ckpt_path, get_leaves, train_one_run as train_fast


# Sélection pure -> arbre d'attention à une seule feuille
PURE_SELECTIONS = {
    "v_latents": lambda: AttentionTreeConfig(level0_domains=["v_latents"]),
    "attr": lambda: AttentionTreeConfig(level1_domains=["attr"]),
    "color2": lambda: AttentionTreeConfig(
        level2_domains=[Level2Spec(from_domain="attr", target_domain="color")],  # v_latents -> attr -> color
    ),
}

DEFAULT_CONDITION = "baseline_{selection}_{seed}_{size}"
DEFAULT_BASE_MODEL = "base_model_0"


def train_one_run(seed, size, selection, condition, base_model, max_epochs, data, device):
    tree_config = PURE_SELECTIONS[selection]()
    assert len(tree_config.all_score_names()) == 1
    train_fast(seed, size, condition, base_model, max_epochs, data, device,
               tree_config=tree_config, extra_params={"pure_selection": selection})


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selections", type=str, nargs="+", default=list(PURE_SELECTIONS),
                        choices=list(PURE_SELECTIONS), help="Sélections pures à entraîner")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="Une ou plusieurs seeds (défaut : 0 à 4)")
    parser.add_argument("--start", type=int, default=None, help="Première seed (avec --end, remplace --seeds)")
    parser.add_argument("--end", type=int, default=None, help="Dernière seed (incluse)")
    parser.add_argument("--action-sizes", type=int, nargs="+",
                        default=[2, 4, 8, 16, 32, 64, 128, 256],
                        help="Tailles des couches cachées de l'encodeur/décodeur GW action")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--condition", type=str, default=DEFAULT_CONDITION,
                        help="Nom des runs, {selection}, {seed} et {size} sont remplacés")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--force", action="store_true", help="Relance les runs déjà terminés")
    parser.add_argument("--recompute-leaves", action="store_true", help="Recalcule le cache des feuilles")
    args = parser.parse_args()

    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None:
            parser.error("--start et --end doivent être donnés ensemble")
        seeds = list(range(args.start, args.end + 1))
    else:
        seeds = args.seeds

    if not os.path.isfile(base_ckpt_path(args.base_model)):
        raise SystemExit(f"Modèle de base introuvable : {base_ckpt_path(args.base_model)}")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    data = get_leaves(args.base_model, device, recompute=args.recompute_leaves)

    # Seed en boucle externe : toutes les (taille, sélection) d'une seed sont finies avant de passer
    # à la suivante -> résultats préliminaires complets dès la première seed.
    results = {}
    for seed in seeds:
        for size in args.action_sizes:
            for selection in args.selections:
                condition = args.condition.format(selection=selection, seed=seed, size=size)
                if not args.force and os.path.lexists(f"{ckpt_dir(condition)}/last.ckpt"):
                    print(f"[SKIP] {condition} : déjà entraîné")
                    results[condition] = "skip"
                    continue
                print(f"[{time.strftime('%F %T')}] START {condition}", flush=True)
                try:
                    train_one_run(seed, size, selection, condition, args.base_model, args.max_epochs, data, device)
                    results[condition] = "ok"
                except Exception as e:
                    results[condition] = f"ÉCHEC : {type(e).__name__}: {e}"
                    print(f"  {results[condition]}", flush=True)

    print("\nRésumé :")
    for condition, status in results.items():
        print(f"  {condition:<30} {status}")
