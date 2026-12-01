"""
Sweep over beta: trains from scratch an attr + v_latents + color model (without attention)
for each value of beta and each seed, in parallel on several GPUs.
beta is passed to the domain modules as the "alpha" hparam (shimmer_ssd's name for it).

    python -m syn_project.train.train_ablation_beta                      # beta = 0.1 to 2.0 in steps of 0.1, seeds 0 to 4
    python -m syn_project.train.train_ablation_beta --seeds 0 5 6        # other seeds
    python -m syn_project.train.train_ablation_beta --betas 0.5 1.0 1.5  # explicit list
    python -m syn_project.train.train_ablation_beta --start 0.1 --end 1.0 --step 0.1
    python -m syn_project.train.train_ablation_beta --gpus 0 --per-gpu 1 # a single run at a time on GPU 0
    python -m syn_project.train.train_ablation_beta --force              # rerun even runs that are already finished

    python -m syn_project.train.train_ablation_beta --beta 0.7 --seed 2 # a single run, without a subprocess

Run names: --condition-fmt, where {beta} is the raw value, {beta10} = round(10 * beta) and {seed} the seed
(default "beta{beta10:02d}_{seed}": beta = 0.1, seed 1 -> beta01_1; beta = 1.0, seed 3 -> beta10_3).

Parallelism: --per-gpu simultaneous runs on each of the --gpus (2 x 2 = 4 runs by default).
Each run runs in a subprocess (CUDA_VISIBLE_DEVICES), its output goes to logs/<condition>.log.
As soon as a run finishes, the next one starts on the freed GPU. A run whose last.ckpt already exists
is skipped; a run that crashes does not stop the others. Ctrl+C cleanly stops all running runs.
"""
import argparse
import os
import subprocess
import sys
import time

import torch
from shimmer_ssd.config import load_config
from ..utils.utils_train import *


PROJECT_NAME = "syn"
DATA = "biased_00"
MODULES = ['attr', 'v_latents', 'color']
MODULES_TO_FREEZE = []
EXCLUDE_COLORS = True
TEMPERATURE = 1
ATTENTION_WEIGHT = 0.0
ATTENTION_TREE_CONFIG = None
ATTENTION_INIT = None

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_CONDITION = "beta{beta10:02d}_{seed}"


def condition_name(fmt, beta, seed):
    return fmt.format(beta=beta, beta10=round(beta * 10), seed=seed)


def train_one_run(beta, seed, condition, max_epochs):
    torch.autograd.set_detect_anomaly(True)

    custom_hparams = {"temperature": TEMPERATURE, "alpha": beta}   # "alpha" : nom attendu par shimmer_ssd

    clean_names = [m.replace("_", "") for m in sorted(MODULES)]
    config = load_config(f"{ROOT_PATH}/config", use_cli=False,
                         load_files=[f"{'_'.join(clean_names)}.yaml"])
    config.dataset.path = f"{ROOT_PATH}/simple_shapes_dataset_{DATA}"
    config.training.batch_size = 2048
    config.max_train_size = 500000
    config.seed = seed

    save_training_params_pickle({
        "experiment_name": condition,
        "exclude_colors": EXCLUDE_COLORS,
        "apply_custom_init": True,
        "config": config,
        "custom_hparams": custom_hparams,
        "modules": MODULES,
        "attention_tree_config": ATTENTION_TREE_CONFIG,
        "attention_init": ATTENTION_INIT,
        "attention_weight": ATTENTION_WEIGHT,
        "max_epochs": max_epochs,
    }, PROJECT_NAME, condition)

    train_global_workspace(
        config,
        custom_hparams=custom_hparams,
        project_name=PROJECT_NAME,
        experiment_name=condition,
        exclude_colors=EXCLUDE_COLORS,
        load_from_checkpoint=False,
        gw_checkpoint_path=None,
        modules=MODULES,
        modules_to_freeze=MODULES_TO_FREEZE,
        attention_tree_config=ATTENTION_TREE_CONFIG,
        attention_init=ATTENTION_INIT,
        attention_weight=ATTENTION_WEIGHT,
        max_epochs=max_epochs,
        save_epochs=(),     # pas de checkpoint intermédiaire (epoch 10), seulement le résultat final
    )


def launch(beta, seed, condition, gpu, args, log_dir):
    cmd = [sys.executable, "-m", "syn_project.train.train_ablation_beta",
           "--beta", repr(beta), "--seed", str(seed),
           "--condition-fmt", args.condition_fmt, "--max-epochs", str(args.max_epochs)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log = open(f"{log_dir}/{condition}.log", "w")
    proc = subprocess.Popen(cmd, cwd=ROOT_PATH, stdout=log, stderr=subprocess.STDOUT, env=env)
    return {"proc": proc, "log": log, "condition": condition, "gpu": gpu, "start": time.time()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--betas", type=float, nargs="+", default=None,
                        help="Valeurs de beta (remplace --start/--end/--step)")
    parser.add_argument("--start", type=float, default=0.1, help="Premier beta (inclus)")
    parser.add_argument("--end", type=float, default=2.0, help="Dernier beta (inclus)")
    parser.add_argument("--step", type=float, default=0.1, help="Pas entre deux betas")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help="Seeds à entraîner pour chaque beta")
    parser.add_argument("--condition-fmt", type=str, default=DEFAULT_CONDITION,
                        help="Nom des runs, {beta}, {beta10} et {seed} sont remplacés")
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--gpus", type=str, default="0,1", help="GPU à utiliser, séparés par des virgules")
    parser.add_argument("--per-gpu", type=int, default=2, help="Runs simultanés par GPU")
    parser.add_argument("--stagger", type=float, default=30,
                        help="Secondes entre deux lancements (évite que les chargements se télescopent)")
    parser.add_argument("--force", action="store_true", help="Relance les runs déjà terminés")
    parser.add_argument("--beta", type=float, default=None, help="Un seul run, dans ce processus")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEEDS[0], help="Seed du run unique (avec --beta)")
    args = parser.parse_args()

    # Un seul run, directement (c'est aussi ce que lancent les sous-processus)
    if args.beta is not None:
        condition = condition_name(args.condition_fmt, args.beta, args.seed)
        train_one_run(args.beta, args.seed, condition, args.max_epochs)
        sys.exit(0)

    if args.betas is not None:
        betas = args.betas
    else:
        n = int(round((args.end - args.start) / args.step))
        betas = [round(args.start + i * args.step, 6) for i in range(n + 1)]

    log_dir = f"{ROOT_PATH}/logs"
    os.makedirs(log_dir, exist_ok=True)

    results, queue = {}, []
    for seed in args.seeds:
        for beta in betas:
            condition = condition_name(args.condition_fmt, beta, seed)
            last_ckpt = f"{ROOT_PATH}/checkpoints/syn/{condition}/checkpoints/last.ckpt"
            if not args.force and os.path.exists(last_ckpt):
                print(f"[SKIP] {condition} : déjà entraîné")
                results[condition] = "skip"
            else:
                queue.append((beta, seed, condition))

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    free_slots = [g for _ in range(args.per_gpu) for g in gpus]     # ex. ['0', '1', '0', '1']
    print(f"{len(queue)} runs à lancer (seeds {args.seeds}, {args.max_epochs} epochs), "
          f"GPU {gpus} x {args.per_gpu} runs en parallèle", flush=True)

    running = []
    try:
        while queue or running:
            # Lance des runs tant qu'il reste des places
            while queue and free_slots:
                beta, seed, condition = queue.pop(0)
                gpu = free_slots.pop(0)
                running.append(launch(beta, seed, condition, gpu, args, log_dir))
                print(f"[{time.strftime('%F %T')}] START {condition} (beta={beta}, seed={seed}) sur GPU {gpu} "
                      f"-> logs/{condition}.log", flush=True)
                if queue and free_slots:
                    time.sleep(args.stagger)

            # Récupère les runs terminés
            time.sleep(10)
            for run in [r for r in running if r["proc"].poll() is not None]:
                running.remove(run)
                run["log"].close()
                free_slots.append(run["gpu"])
                code = run["proc"].returncode
                minutes = (time.time() - run["start"]) / 60
                results[run["condition"]] = ("ok" if code == 0 else
                                             f"ÉCHEC (code {code}), voir logs/{run['condition']}.log")
                print(f"[{time.strftime('%F %T')}] FIN   {run['condition']} (GPU {run['gpu']}) : "
                      f"{results[run['condition']]} en {minutes:.1f} min", flush=True)
    except KeyboardInterrupt:
        print("\nInterruption : arrêt des runs en cours...", flush=True)
        for run in running:
            run["proc"].terminate()
        for run in running:
            try:
                run["proc"].wait(timeout=60)
            except subprocess.TimeoutExpired:
                run["proc"].kill()
            run["log"].close()
            results[run["condition"]] = "interrompu"
        for _, _, condition in queue:
            results[condition] = "non lancé"

    print("\nRésumé :")
    for condition, status in results.items():
        print(f"  {condition:<30} {status}")
