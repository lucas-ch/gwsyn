"""
Status of the runs launched by the train_* scripts (each run's output is in logs/<run>.log).

    python -m syn_project.data.run_status            # running runs + failed / interrupted runs
    python -m syn_project.data.run_status --all      # + finished runs
    python -m syn_project.data.run_status --since 24 # only logs modified in the last 24 hours

Classification of each log:
    EN COURS    the log is open (stdout) by a live process
    OK          contains "`Trainer.fit` stopped" and no error after it
    ÉCHEC       contains a Traceback (excluding multiprocessing cleanup noise) not followed by a normal end
    INTERROMPU  neither a normal end nor a Traceback, and no process left (Ctrl+C, kill, OOM killer, reboot...)

Stdlib only: no need for the poetry environment.
"""
import argparse
import glob
import os
import re
import subprocess
import time

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SUCCESS_MARKER = "`Trainer.fit` stopped"
# Tracebacks sans conséquence (finalizers de multiprocessing qui n'arrivent pas à vider /tmp/pymp-*)
HARMLESS_TB = ("_run_finalizers", "_remove_temp_dir")
ERROR_LINE = re.compile(r"^(\w+\.)*\w*(Error|Exception|Interrupt)\b.*|.*\bKilled\b.*|.*out of memory.*", re.I)


def fmt_duration(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}min"
    if seconds < 86400:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}"
    return f"{seconds // 86400}j{(seconds % 86400) // 3600:02d}h"


def list_processes():
    """{pid: {"ppid", "etimes", "args"}} pour les processus de l'utilisateur."""
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,etimes=,args="],
                         capture_output=True, text=True).stdout
    procs = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            procs[int(parts[0])] = {"ppid": int(parts[1]), "etimes": int(parts[2]), "args": parts[3]}
    return procs


def log_owners(procs, log_dir):
    """{chemin du log: pid principal} pour les logs ouverts en stdout par un processus vivant.
    Les workers de DataLoader héritent du même stdout : on garde le processus le plus haut."""
    owners = {}
    for pid in procs:
        try:
            target = os.readlink(f"/proc/{pid}/fd/1")
        except OSError:
            continue
        if target.startswith(log_dir + os.sep) and target.endswith(".log"):
            owners.setdefault(target, set()).add(pid)
    return {log: next((p for p in pids if procs[p]["ppid"] not in pids), min(pids))
            for log, pids in owners.items()}


def other_trainings(procs, owned_pids):
    """Processus `-m syn_project.*` qui n'écrivent pas dans un log (lanceurs, runs dans un terminal)."""
    res = []
    for pid, p in procs.items():
        if "syn_project." not in p["args"] or "run_status" in p["args"] or pid in owned_pids:
            continue
        parent = procs.get(p["ppid"])
        if parent and parent["args"] == p["args"]:     # worker de DataLoader
            continue
        if p["ppid"] in owned_pids:
            continue
        res.append((pid, p))
    return sorted(res)


def checkpoint_dir(run_name):
    """Dossier de checkpoints d'un run, en essayant aussi sans le suffixe (_continue, ...)."""
    candidates = [run_name]
    if "_" in run_name:
        candidates.append(run_name.rsplit("_", 1)[0])
    for name in candidates:
        found = glob.glob(f"{ROOT_PATH}/checkpoints/*/{name}/checkpoints")
        if found:
            return found[0]
    return None


def last_checkpoint(run_name):
    directory = checkpoint_dir(run_name)
    if directory is None:
        return None
    ckpts = [f for f in glob.glob(f"{directory}/*.ckpt") if not f.endswith("last.ckpt")]
    if not ckpts:
        return None
    newest = max(ckpts, key=os.path.getmtime)
    return os.path.basename(newest), time.time() - os.path.getmtime(newest)


def classify(path):
    """("ok" | "échec" | "interrompu", dernière ligne d'erreur ou None)."""
    with open(path, errors="replace") as f:
        text = f.read().replace("\r", "\n")
    lines = text.splitlines()

    # Repère les tracebacks significatifs (position dans le texte + ligne d'erreur finale)
    last_tb_pos, error = -1, None
    for m in re.finditer(r"^Traceback \(most recent call last\):", text, re.M):
        block = text[m.start():].split("\n")
        body = []
        for line in block[1:]:
            body.append(line)
            if line and not line.startswith((" ", "\t")):   # première ligne non indentée = l'exception
                break
        if any(h in "\n".join(body) for h in HARMLESS_TB):
            continue
        last_tb_pos, error = m.start(), body[-1].strip() if body else "Traceback"

    success_pos = text.rfind(SUCCESS_MARKER)
    if last_tb_pos > success_pos:
        return "échec", error
    if success_pos >= 0:
        return "ok", None
    # Pas de traceback : erreur éventuelle hors Python (Killed, OOM CUDA...)
    for line in reversed(lines[-50:]):
        if ERROR_LINE.match(line.strip()) and "warning" not in line.lower():
            return "échec", line.strip()
    return "interrompu", None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", default=f"{ROOT_PATH}/logs", help="Dossier des logs")
    parser.add_argument("--all", action="store_true", help="Affiche aussi les runs terminés")
    parser.add_argument("--since", type=float, default=None,
                        help="Ne regarde que les logs modifiés depuis N heures")
    args = parser.parse_args()

    log_dir = os.path.abspath(args.logs)
    now = time.time()
    procs = list_processes()
    owners = log_owners(procs, log_dir)

    status = {"en cours": [], "échec": [], "interrompu": [], "ok": []}
    for path in sorted(glob.glob(f"{log_dir}/*.log")):
        mtime = os.path.getmtime(path)
        if args.since is not None and path not in owners and now - mtime > args.since * 3600:
            continue
        name = os.path.basename(path)[:-4]
        if path in owners:
            status["en cours"].append((name, path, None))
        else:
            state, error = classify(path)
            status[state].append((name, path, error))

    width = max([len(n) for runs in status.values() for n, _, _ in runs] + [20])

    print(f"=== EN COURS ({len(status['en cours'])})")
    for name, path, _ in status["en cours"]:
        p = procs[owners[path]]
        ck = last_checkpoint(name)
        ck_txt = f"dernier ckpt {ck[0]} (il y a {fmt_duration(ck[1])})" if ck else "pas encore de ckpt"
        max_ep = re.search(r"--max-epochs\s+(\d+)", p["args"])
        print(f"  {name:<{width}}  pid {owners[path]:<8} depuis {fmt_duration(p['etimes']):<7} "
              f"log écrit il y a {fmt_duration(now - os.path.getmtime(path)):<6} {ck_txt}"
              + (f" / {max_ep.group(1)} epochs" if max_ep else ""))

    for state in ("échec", "interrompu"):
        print(f"\n=== {state.upper()} ({len(status[state])})")
        for name, path, error in status[state]:
            age = fmt_duration(now - os.path.getmtime(path))
            print(f"  {name:<{width}}  fini il y a {age:<6}" + (f"  {error}" if error else ""))

    if args.all:
        print(f"\n=== OK ({len(status['ok'])})")
        for name, path, _ in status["ok"]:
            print(f"  {name:<{width}}  fini il y a {fmt_duration(now - os.path.getmtime(path))}")
    else:
        print(f"\n({len(status['ok'])} runs terminés OK, --all pour les lister)")

    others = other_trainings(procs, set(owners.values()))
    if others:
        print(f"\n=== AUTRES PROCESSUS syn_project (lanceurs ou runs sans log) ({len(others)})")
        for pid, p in others:
            cmd = p["args"].split("-m ", 1)[-1]
            print(f"  pid {pid:<8} depuis {fmt_duration(p['etimes']):<7} {cmd}")


if __name__ == "__main__":
    main()
