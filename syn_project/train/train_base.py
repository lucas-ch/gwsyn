"""
Launches the "full model" trainings (3 modules: attr, v_latents, color) for a range of seeds,
in parallel on several GPUs.

    python -m syn_project.train.train_base                      # seeds 1 to 10 -> base_model_<seed>, 20 epochs
    python -m syn_project.train.train_base --start 11 --end 20
    python -m syn_project.train.train_base --gpus 0 --per-gpu 1 # a single run at a time on GPU 0
    python -m syn_project.train.train_base --losses all --max-epochs 20 --condition-fmt "base_model_{seed}"
    python -m syn_project.train.train_base --force              # rerun even runs that are already finished

Losses:
  --losses config (default): loss_coefficients of config/attr_color_vlatents.yaml as is;
  --losses all             : contrastives, cycles, demi_cycles, translations at 1 (old behavior).
In both cases all contrastive pairs are kept, no action
and no attention. Training through train_ablation.

Parallelism: --per-gpu simultaneous runs on each of the --gpus (CUDA_VISIBLE_DEVICES per subprocess).
As soon as a run finishes, the next one starts on the freed GPU. Each run writes to logs/<condition>.log.
A run whose last.ckpt already exists is skipped; a run that crashes does not stop the sweep.
Ctrl+C cleanly stops all running runs.
"""
import argparse
import os
import subprocess
import sys
import time

from ..utils.utils_train import ROOT_PATH
from .train_ablation import LOSS_ABBREVIATIONS

ALL_LOSSES = "_".join(LOSS_ABBREVIATIONS)   # cont_cy_dcy_trans


def launch(condition, seed, gpu, args, log_dir):
    cmd = [sys.executable, "-m", "syn_project.train.train_ablation",
           "--ablation", ALL_LOSSES, "--seed", str(seed),
           "--condition", condition, "--max-epochs", str(args.max_epochs)]
    if args.losses == "config":
        cmd.append("--losses-from-config")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log = open(f"{log_dir}/{condition}.log", "w")
    proc = subprocess.Popen(cmd, cwd=ROOT_PATH, stdout=log, stderr=subprocess.STDOUT, env=env)
    return {"proc": proc, "log": log, "condition": condition, "gpu": gpu, "start": time.time()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1, help="Première seed (incluse)")
    parser.add_argument("--end", type=int, default=10, help="Dernière seed (incluse)")
    parser.add_argument("--condition-fmt", type=str, default="base_model_{seed}",
                        help="Nom des runs, {seed} est remplacé par la seed")
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--losses", choices=["config", "all"], default="config",
                        help="config : pertes du YAML ; all : les 4 pertes à 1")
    parser.add_argument("--gpus", type=str, default="0,1", help="GPU à utiliser, séparés par des virgules")
    parser.add_argument("--per-gpu", type=int, default=2, help="Runs simultanés par GPU")
    parser.add_argument("--stagger", type=float, default=30,
                        help="Secondes entre deux lancements (évite que les chargements se télescopent)")
    parser.add_argument("--force", action="store_true", help="Relance les runs déjà terminés")
    args = parser.parse_args()

    log_dir = f"{ROOT_PATH}/logs"
    os.makedirs(log_dir, exist_ok=True)

    # File d'attente des runs à faire
    results, queue = {}, []
    for seed in range(args.start, args.end + 1):
        condition = args.condition_fmt.format(seed=seed)
        last_ckpt = f"{ROOT_PATH}/checkpoints/syn/{condition}/checkpoints/last.ckpt"
        if not args.force and os.path.exists(last_ckpt):
            print(f"[SKIP] {condition} : déjà entraîné")
            results[condition] = "skip"
        else:
            queue.append((condition, seed))

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    free_slots = [g for g in gpus for _ in range(args.per_gpu)]     # ex. ['0', '0', '1', '1']
    print(f"{len(queue)} runs à lancer, {args.max_epochs} epochs, pertes = {args.losses}, "
          f"GPU {gpus} x {args.per_gpu} runs en parallèle", flush=True)

    running = []
    try:
        while queue or running:
            # Lance des runs tant qu'il reste des places
            while queue and free_slots:
                condition, seed = queue.pop(0)
                gpu = free_slots.pop(0)
                running.append(launch(condition, seed, gpu, args, log_dir))
                print(f"[{time.strftime('%F %T')}] START {condition} sur GPU {gpu} "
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
        for condition, _ in queue:
            results[condition] = "non lancé"

    print("\nRésumé :")
    for condition, status in results.items():
        print(f"  {condition:<30} {status}")
