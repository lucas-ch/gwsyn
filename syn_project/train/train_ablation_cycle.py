"""
Ablation dedicated to cycles: varies the individual cycle terms (cycle_<source>_through_<targets>)
instead of the aggregated `cycles` loss. The other parameters are those of train_ablation
(contrastives 0.1, demi_cycles 1, translations 1, 20 epochs, same modules / data / hparams).

Conditions:
    no_attr_color_attr   : cycle_attr_through_color (attr -> color -> attr) at 0, the 8 other cycles active
    only_attr_color_attr : only cycle_attr_through_color active, the 8 other cycles at 0

The coefficients are rescaled (see loss_coefficients_for) so that cont/dcy/trans keep the weight
they have in train_ablation. Each active cycle keeps its reference weight 1/36 and the removed cycles
go to 0, so the cycles block weighs k/36 (k active cycles) instead of 9/36.

The run is named ablation_cycle_<condition>_<seed>.

Sweep (default: 2 conditions x seeds 0 to 9, parallel subprocesses, logs in logs/<run>.log;
runs that are already finished are skipped):
    python -m syn_project.train.train_ablation_cycle
    python -m syn_project.train.train_ablation_cycle --seeds 0 1 --jobs 2 --gpus 1
    python -m syn_project.train.train_ablation_cycle --conditions no_attr_color_attr --force

Single run (in this process):
    python -m syn_project.train.train_ablation_cycle --condition no_attr_color_attr --seed 0
"""
import argparse
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, combinations

import torch
from shimmer_ssd.config import load_config
from ..utils.utils_train import *


MODULES = ['attr', 'v_latents', 'color']

# Mêmes valeurs que la condition complète de train_ablation (cont_cy_dcy_trans), hors cycles
BASE_COEFFICIENTS = {
    "contrastives": 0.1,
    "demi_cycles": 1.0,
    "translations": 1.0,
    "cycles": 0.0,   # la loss agrégée est remplacée par les termes individuels ci-dessous
}

ATTR_COLOR_ATTR = {"cycle_attr_through_color"}

DEFAULT_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_MAX_EPOCHS = 20


def cycle_terms(modules):
    """Noms des termes de cycle tels que calculés par shimmer.modules.losses.cycle_loss."""
    names = []
    for source in sorted(modules):
        others = sorted(m for m in modules if m != source)
        for combo in chain.from_iterable(combinations(others, r) for r in range(1, len(others) + 1)):
            names.append(f"cycle_{source}_through_{'/'.join(combo)}")
    return names


CYCLE_TERMS = cycle_terms(MODULES)
assert ATTR_COLOR_ATTR <= set(CYCLE_TERMS), CYCLE_TERMS

CONDITIONS = {
    "no_attr_color_attr": {t: 0.0 if t in ATTR_COLOR_ATTR else 1.0 for t in CYCLE_TERMS},
    "only_attr_color_attr": {t: 1.0 if t in ATTR_COLOR_ATTR else 0.0 for t in CYCLE_TERMS},
}


def loss_coefficients_for(condition: str) -> dict:
    """
    Coefficients qui donnent à cont/dcy/trans le même poids que dans train_ablation (cont_cy_dcy_trans),
    et à chaque cycle actif son poids de référence.

    Référence : combine_loss moyenne 4 termes, et `cycles` est la moyenne des 9 cycles :
        L_ref = (0.1*cont + dcy + trans + sum(cycle_i)/9) / 4
    Ici combine_loss moyenne les N termes de coef > 0 (dcy, trans, cont + k cycles actifs) :
        L = sum(coef * terme) / N
    On veut L = (0.1*cont + dcy + trans + sum(cycles actifs)/9) / 4 : chaque cycle actif garde
    son poids 1/(4*9). D'où coef = N/4 * coef_ref pour cont/dcy/trans, et N/(4*9) par cycle actif.
    """
    cycles = CONDITIONS[condition]
    active_cycles = [t for t, on in cycles.items() if on > 0]
    others = {k: v for k, v in BASE_COEFFICIENTS.items() if v > 0}
    n_terms = len(others) + len(active_cycles)
    n_ref = len(others) + 1   # référence : cont, dcy, trans + `cycles`
    scale = n_terms / n_ref
    cycle_coef = scale / len(CYCLE_TERMS)
    return {
        **{k: v * scale for k, v in BASE_COEFFICIENTS.items()},
        **{t: cycle_coef if t in active_cycles else 0.0 for t in CYCLE_TERMS},
    }


def run_name(condition: str, seed: int) -> str:
    return f"ablation_cycle_{condition}_{seed}"


# ---------------------------------------------------------------------------
# Un run
# ---------------------------------------------------------------------------

def train_one(condition, seed, max_epochs):
    torch.autograd.set_detect_anomaly(True)

    name = run_name(condition, seed)
    project_name = "syn"
    data = "biased_00"

    modules = MODULES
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
    # Remplace entièrement les coefficients du YAML pour ne garder aucun terme résiduel
    loss_coefficients = config.global_workspace.loss_coefficients
    loss_coefficients.clear()
    loss_coefficients.update(loss_coefficients_for(condition))

    print(f"[{name}] max_epochs = {max_epochs}", flush=True)
    print(f"[{name}] loss_coefficients = {config.global_workspace.loss_coefficients}", flush=True)

    log_training_params = {
        "experiment_name": name,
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

    save_training_params_pickle(log_training_params, project_name, name)

    return train_global_workspace(
        config,
        custom_hparams=custom_hparams,
        project_name=project_name,
        experiment_name=name,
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


# ---------------------------------------------------------------------------
# Sweep parallèle
# ---------------------------------------------------------------------------

def run_subprocess(condition, seed, max_epochs, gpu_slots, log_dir):
    """Relance ce script pour un seul run, dans un sous-processus sur un slot GPU libre."""
    name = run_name(condition, seed)
    gpu = gpu_slots.get()   # bloque tant qu'aucun slot n'est libre
    try:
        log_path = f"{log_dir}/{name}.log"
        print(f"[{time.strftime('%T')}] START {name} (GPU {gpu}) -> {log_path}", flush=True)
        start = time.time()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        cmd = [sys.executable, "-m", "syn_project.train.train_ablation_cycle",
               "--condition", condition, "--seed", str(seed), "--max-epochs", str(max_epochs)]
        with open(log_path, "w") as log:
            proc = subprocess.run(cmd, cwd=ROOT_PATH, env=env, stdout=log, stderr=subprocess.STDOUT)
        minutes = (time.time() - start) / 60
        status = "ok" if proc.returncode == 0 else f"ÉCHEC (code {proc.returncode}), voir {log_path}"
        print(f"[{time.strftime('%T')}] END   {name} : {status} en {minutes:.1f} min", flush=True)
        return status
    finally:
        gpu_slots.put(gpu)


def sweep(conditions, seeds, max_epochs, gpus, jobs, force):
    gpus = gpus if gpus is not None else list(range(torch.cuda.device_count()))
    if not gpus:
        sys.exit("Aucun GPU disponible")
    jobs = jobs or 2 * len(gpus)

    gpu_slots = queue.Queue()
    for i in range(jobs):
        gpu_slots.put(gpus[i % len(gpus)])

    log_dir = f"{ROOT_PATH}/logs"
    os.makedirs(log_dir, exist_ok=True)

    results, futures = {}, {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for seed in seeds:
            for condition in conditions:
                name = run_name(condition, seed)
                last_ckpt = f"{ROOT_PATH}/checkpoints/syn/{name}/checkpoints/last.ckpt"
                if not force and os.path.exists(last_ckpt):
                    print(f"[SKIP] {name} : déjà entraîné")
                    results[name] = "skip"
                    continue
                futures[name] = pool.submit(run_subprocess, condition, seed, max_epochs, gpu_slots, log_dir)

        print(f"\n{len(futures)} runs à lancer ({max_epochs} epochs), "
              f"{jobs} en parallèle sur GPU(s) {gpus}\n", flush=True)
        for name, future in futures.items():
            try:
                results[name] = future.result()
            except Exception as e:
                results[name] = f"ÉCHEC ({e})"

    print("\nRésumé :")
    for name, status in results.items():
        print(f"  {name:<45} {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", "--condition", dest="conditions", nargs="+",
                        choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--gpus", type=int, nargs="+", default=None,
                        help="Sweep : GPUs à utiliser (défaut : tous les GPUs visibles)")
    parser.add_argument("--jobs", type=int, default=None,
                        help="Sweep : nombre de runs simultanés (défaut : 2 par GPU)")
    parser.add_argument("--force", action="store_true", help="Sweep : relance les runs déjà terminés")
    args = parser.parse_args()

    conditions = list(dict.fromkeys(args.conditions))
    seeds = list(dict.fromkeys(args.seeds))

    if len(conditions) == 1 and len(seeds) == 1:
        train_one(conditions[0], seeds[0], args.max_epochs)
    else:
        sweep(conditions, seeds, args.max_epochs, args.gpus, args.jobs, args.force)
