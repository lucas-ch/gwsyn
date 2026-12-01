"""
Ablation over the GW loss_coefficients: trains one run or launches a parallel sweep of runs.

Single run (trained directly in this process, output in the terminal):
    python -m syn_project.train.train_ablation --ablation cont_cy_dcy_trans
    python -m syn_project.train.train_ablation --ablation cy_dcy --seed 1 # -> ablation_cy_dcy_1
    python -m syn_project.train.train_ablation --ablation cy_dcy --max-epochs 20

Several runs (parallel sweep, one subprocess per run):
    python -m syn_project.train.train_ablation --seeds 1 2 3 4 5      # 15 combinations x 5 seeds
    python -m syn_project.train.train_ablation --seeds 1 2 3 --jobs 6 # 6 simultaneous runs
    python -m syn_project.train.train_ablation --seeds 1 --gpus 1     # only on GPU 1
    python -m syn_project.train.train_ablation --seeds 7 --ablations cy_dcy cy_dcy_trans
    python -m syn_project.train.train_ablation --seeds 7 --force      # rerun even runs that are already finished
    python -m syn_project.train.train_ablation --ablation cont_dcy --cont-coef 1 --seeds 0 1 2 3 4
                                                                       # -> ablation_cont_dcy_contcoef1_<seed>

The losses listed in an ablation (cy, dcy, cont, trans) are set to 1, the others to 0.
The run is named ablation_<ablation>_<seed>, with the abbreviations sorted alphabetically
(e.g. --ablation dcy_cy --seed 126 -> ablation_cy_dcy_126). --ablation/--ablations and --seed/--seeds
are synonyms; without --ablations, all non-empty combinations are launched.

Sweep mode: each run runs in a subprocess (GPU and wandb released at the end of the run), its output goes
to logs/<condition>.log. Up to --jobs runs run at the same time, assigned to the GPUs in turn
(CUDA_VISIBLE_DEVICES). A run whose last.ckpt already exists is skipped; a run that crashes does not stop the sweep.
"""
import argparse
import itertools
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from shimmer_ssd.config import load_config
from ..utils.utils_train import *


# Abréviation -> clé de loss_coefficients, dans l'ordre alphabétique des noms de run
LOSS_ABBREVIATIONS = {
    "cont": "contrastives",
    "cy": "cycles",
    "dcy": "demi_cycles",
    "trans": "translations",
}

# Coefficient appliqué à une loss quand elle est activée (1.0 par défaut)
DEFAULT_CONT_COEF = 0.1
ACTIVE_COEFFICIENTS = {
    "contrastives": DEFAULT_CONT_COEF,
}

# Toutes les combinaisons non vides de loss, de la plus complète à la plus réduite
DEFAULT_ABLATIONS = [
    "_".join(combo)
    for n in range(len(LOSS_ABBREVIATIONS), 0, -1)
    for combo in itertools.combinations(LOSS_ABBREVIATIONS, n)
]

DEFAULT_SEED = 0
DEFAULT_MAX_EPOCHS = 20


def set_cont_coef(coef: float):
    """Change le coefficient de la loss contrastive quand elle est active."""
    ACTIVE_COEFFICIENTS["contrastives"] = coef


def ablation_condition(ablation: str, seed: int) -> str:
    """('dcy_cy', 3) -> 'ablation_cy_dcy_3'
    Avec un coef contrastif non standard (ex : 1) et 'cont' actif : 'ablation_cont_dcy_contcoef1_3'."""
    ablation = canonical_ablation(ablation)
    coef = ACTIVE_COEFFICIENTS["contrastives"]
    suffix = f"_contcoef{coef:g}" if "cont" in ablation.split("_") and coef != DEFAULT_CONT_COEF else ""
    return f"ablation_{ablation}{suffix}_{seed}"


def canonical_ablation(ablation: str) -> str:
    """'dcy_cy' -> 'cy_dcy' : abréviations triées par ordre alphabétique."""
    return "_".join(sorted(ablation.split("_")))


def parse_ablation(ablation: str) -> dict:
    """'cont_cy' -> {'contrastives': 0.1, 'cycles': 1.0, 'demi_cycles': 0.0, 'translations': 0.0}"""
    active = ablation.split("_")
    unknown = [a for a in active if a not in LOSS_ABBREVIATIONS]
    if unknown:
        raise ValueError(f"Loss inconnue(s) {unknown}, choix possibles : {list(LOSS_ABBREVIATIONS)}")
    return {
        loss: ACTIVE_COEFFICIENTS.get(loss, 1.0) if abbr in active else 0.0
        for abbr, loss in LOSS_ABBREVIATIONS.items()
    }


# ---------------------------------------------------------------------------
# Un run
# ---------------------------------------------------------------------------

def train_one(ablation, seed, condition, max_epochs, losses_from_config=False):
    torch.autograd.set_detect_anomaly(True)

    loss_coefficients = parse_ablation(ablation)

    project_name = "syn"
    data = "biased_00"

    modules = ['attr', 'v_latents', 'color']
    modules_to_freeze = []
    load_from_checkpoint = False
    checkpoint_to_load = 'base_model_13'
    exclude_colors = True
    custom_hparams = {
        "temperature": 1,
        "alpha": 0.5
    }

    # Pas de module action : pas d'arbre d'attention (comme base_model_13)
    attention_weight = 0.0
    attention_tree_config = None
    attention_init = None

    clean_names = [m.replace("_", "") for m in sorted(modules)]
    config_filename = f"{'_'.join(clean_names)}.yaml"
    config = load_config(f"{ROOT_PATH}/config", use_cli=False, load_files=[config_filename])

    config.dataset.path = f"{ROOT_PATH}/simple_shapes_dataset_{data}"
    config.training.batch_size = 2048
    config.max_train_size = 500000
    config.seed = seed
    if not losses_from_config:
        config.global_workspace.loss_coefficients.update(loss_coefficients)

    print(f"[{condition}] max_epochs = {max_epochs}", flush=True)
    print(f"[{condition}] pertes : {'YAML ' + config_filename if losses_from_config else '--ablation ' + ablation}",
          flush=True)
    print(f"[{condition}] loss_coefficients = {config.global_workspace.loss_coefficients}", flush=True)

    log_training_params = {
        "experiment_name": condition,
        "exclude_colors": exclude_colors,
        "apply_custom_init": True,
        "config": config,
        "custom_hparams": custom_hparams,
        "modules": modules,
        "attention_tree_config": attention_tree_config,
        "attention_init": attention_init,
        "attention_weight": attention_weight,
        "max_epochs": max_epochs,
    }

    save_training_params_pickle(log_training_params, project_name, condition)

    model, checkpoint_path = train_global_workspace(
        config,
        custom_hparams=custom_hparams,
        project_name=project_name,
        experiment_name=condition,
        exclude_colors=exclude_colors,
        load_from_checkpoint=load_from_checkpoint,
        gw_checkpoint_path=f"{ROOT_PATH}/checkpoints/syn/{checkpoint_to_load}/checkpoints/last.ckpt",
        modules=modules,
        modules_to_freeze=modules_to_freeze,
        attention_tree_config=attention_tree_config,
        attention_init=attention_init,
        attention_weight=attention_weight,
        max_epochs=max_epochs,
    )
    return model, checkpoint_path


# ---------------------------------------------------------------------------
# Sweep parallèle
# ---------------------------------------------------------------------------

def run_subprocess(ablation, seed, condition, max_epochs, losses_from_config, gpu_slots, log_dir):
    """Relance ce script pour un seul run, dans un sous-processus sur un slot GPU libre."""
    gpu = gpu_slots.get()   # bloque tant qu'aucun slot n'est libre
    try:
        log_path = f"{log_dir}/{condition}.log"
        print(f"[{time.strftime('%T')}] START {condition} (GPU {gpu}) -> {log_path}", flush=True)
        start = time.time()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        cmd = [sys.executable, "-m", "syn_project.train.train_ablation",
               "--ablation", ablation, "--seed", str(seed),
               "--condition", condition, "--max-epochs", str(max_epochs),
               "--cont-coef", str(ACTIVE_COEFFICIENTS["contrastives"])]
        if losses_from_config:
            cmd.append("--losses-from-config")
        with open(log_path, "w") as log:
            proc = subprocess.run(cmd, cwd=ROOT_PATH, env=env, stdout=log, stderr=subprocess.STDOUT)
        minutes = (time.time() - start) / 60
        status = "ok" if proc.returncode == 0 else f"ÉCHEC (code {proc.returncode}), voir {log_path}"
        print(f"[{time.strftime('%T')}] END   {condition} : {status} en {minutes:.1f} min", flush=True)
        return status
    finally:
        gpu_slots.put(gpu)


def sweep(ablations, seeds, max_epochs, losses_from_config, gpus, jobs, force):
    gpus = gpus if gpus is not None else list(range(torch.cuda.device_count()))
    if not gpus:
        sys.exit("Aucun GPU disponible")
    jobs = jobs or 2 * len(gpus)

    # Un slot par run simultané, répartis à tour de rôle sur les GPUs
    gpu_slots = queue.Queue()
    for i in range(jobs):
        gpu_slots.put(gpus[i % len(gpus)])

    log_dir = f"{ROOT_PATH}/logs"
    os.makedirs(log_dir, exist_ok=True)

    # Seed par seed : les premières seeds complètes arrivent en premier
    results, futures = {}, {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for seed in seeds:
            for ablation in ablations:
                condition = ablation_condition(ablation, seed)
                last_ckpt = f"{ROOT_PATH}/checkpoints/syn/{condition}/checkpoints/last.ckpt"
                if not force and os.path.exists(last_ckpt):
                    print(f"[SKIP] {condition} : déjà entraîné")
                    results[condition] = "skip"
                    continue
                futures[condition] = pool.submit(
                    run_subprocess, ablation, seed, condition, max_epochs, losses_from_config,
                    gpu_slots, log_dir)

        print(f"\n{len(futures)} runs à lancer ({max_epochs} epochs), "
              f"{jobs} en parallèle sur GPU(s) {gpus}\n", flush=True)
        for condition, future in futures.items():
            try:
                results[condition] = future.result()
            except Exception as e:
                results[condition] = f"ÉCHEC ({e})"

    print("\nRésumé :")
    for condition, status in results.items():
        print(f"  {condition:<30} {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablations", "--ablation", dest="ablations", type=str, nargs="+",
                        default=DEFAULT_ABLATIONS,
                        help="Loss actives séparées par '_' parmi cy, dcy, cont, trans (ex : cy_dcy cy_dcy_trans)")
    parser.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=[DEFAULT_SEED])
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--condition", type=str, default=None,
                        help="Nom du run, un seul run uniquement (défaut : ablation_<ablation triée>_<seed>)")
    parser.add_argument("--losses-from-config", action="store_true",
                        help="Garde les loss_coefficients du YAML tels quels (l'ablation sert alors seulement au nom par défaut)")
    parser.add_argument("--gpus", type=int, nargs="+", default=None,
                        help="Sweep : GPUs à utiliser (défaut : tous les GPUs visibles)")
    parser.add_argument("--jobs", type=int, default=None,
                        help="Sweep : nombre de runs simultanés (défaut : 2 par GPU)")
    parser.add_argument("--force", action="store_true", help="Sweep : relance les runs déjà terminés")
    parser.add_argument("--cont-coef", type=float, default=DEFAULT_CONT_COEF,
                        help=f"Coefficient de la loss contrastive quand elle est active (défaut : {DEFAULT_CONT_COEF}). "
                             "Si différent du défaut, le run est suffixé _contcoef<coef>")
    args = parser.parse_args()
    set_cont_coef(args.cont_coef)

    # Vérifie toutes les combinaisons avant de lancer quoi que ce soit
    for ablation in args.ablations:
        parse_ablation(ablation)
    ablations = list(dict.fromkeys(canonical_ablation(a) for a in args.ablations))
    seeds = list(dict.fromkeys(args.seeds))

    if len(ablations) == 1 and len(seeds) == 1:
        ablation, seed = ablations[0], seeds[0]
        train_one(ablation, seed, args.condition or ablation_condition(ablation, seed),
                  args.max_epochs, args.losses_from_config)
    else:
        if args.condition is not None:
            parser.error("--condition n'est utilisable qu'avec un seul run")
        sweep(ablations, seeds, args.max_epochs, args.losses_from_config,
              args.gpus, args.jobs, args.force)
