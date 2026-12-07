"""Run the closed-loop evaluation grid: every variant x every condition (eval/routes/*.xml).

Run on the laptop in the "carla" env, with CarlaUE4.exe running (window A) and the policy
server running in the "vfm" env (window C: python eval/policy_server.py). Then, window B:

    python eval/run_grid.py --ckpt-dir D:\\518\\checkpoints\\v2 --bench D:\\518\\hw\\performance_benchmark

Results: results/grid/<variant>/<condition>.json (leaderboard checkpoint, one record per
route) and results/grid/agent_log.jsonl. Safe to stop and rerun: finished runs are skipped
and unfinished ones resume. Summarize with:  python eval/summarize.py results/grid
"""
import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from make_routes import CONDITIONS  # noqa: E402

VARIANTS = ("rgb", "gt_explicit", "vfm_explicit", "vfm_implicit", "hybrid")
TRAFFIC_PATCH = "amount = int(os.environ.get('PROJECT_TRAFFIC', amount))  # ec518 project patch"


def patch_traffic(bench):
    """The course leaderboard spawns a fixed number of background cars per town. Let the
    PROJECT_TRAFFIC env var override it (backup saved as route_scenario.py.orig)."""
    path = os.path.join(bench, "leaderboard", "leaderboard", "scenarios", "route_scenario.py")
    src = open(path).read()
    if TRAFFIC_PATCH in src:
        return
    anchor = "amount = town_amount[config.town] if config.town in town_amount else 0"
    if anchor not in src:
        sys.exit("could not find the traffic line in %s; patch it by hand" % path)
    line = next(l for l in src.splitlines() if anchor in l)
    indent = line[:len(line) - len(line.lstrip())]
    with open(path + ".orig", "w") as f:
        f.write(src)
    with open(path, "w") as f:
        f.write(src.replace(line, line + "\n" + indent + TRAFFIC_PATCH))
    print("patched", path, "(backup: route_scenario.py.orig)")


def carla_alive(port, host="127.0.0.1"):
    try:
        socket.create_connection((host, port), timeout=5).close()
        return True
    except OSError:
        return False


def drop_crashed(checkpoint):
    """A route that ended in 'Simulation crashed' (CARLA died) is not a result. The leaderboard's
    resume would keep it, so move such a file aside and rerun that cell from scratch."""
    try:
        records = json.load(open(checkpoint))["_checkpoint"].get("records", [])
    except (OSError, ValueError, KeyError):
        return
    if any("crash" in r.get("status", "").lower() for r in records):
        os.replace(checkpoint, checkpoint + ".crashed")
        print("    %s had crashed routes: moved aside, rerunning this cell" % checkpoint)


def finished(checkpoint, n_routes):
    try:
        data = json.load(open(checkpoint))["_checkpoint"]
    except (OSError, ValueError, KeyError):
        return False
    records = data.get("records", [])
    return len(records) >= n_routes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", required=True, help="folder with <variant>_seed<k>.pt files")
    p.add_argument("--seed", type=int, default=0, help="which training seed's checkpoints")
    p.add_argument("--bench", default=r"D:\518\hw\performance_benchmark")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--out", default=os.path.join(ROOT, "results", "grid"))
    p.add_argument("--port", type=int, default=2000, help="CARLA port")
    p.add_argument("--tm-port", type=int, default=8000)
    p.add_argument("--server", default="127.0.0.1:5555", help="policy server address")
    p.add_argument("--n-routes", type=int, default=4, help="routes per condition file")
    p.add_argument("--tag", default="", help="suffix for result files, e.g. _test")
    p.add_argument("--record", help="folder to save overlay frames for a demo video (slow, use for 1-2 runs)")
    p.add_argument("--chase", action="store_true", help="simulator window follows the car (for screen recording)")
    p.add_argument("--carla-root", default=os.environ.get("CARLA_ROOT", r"D:\WindowsNoEditor"))
    a = p.parse_args()
    if sys.version_info[:2] != (3, 7):
        sys.exit("run this in the 'carla' env (Python 3.7): conda activate carla")

    a.out = os.path.abspath(a.out)  # the leaderboard runs with cwd=bench, so relative paths break
    a.ckpt_dir = os.path.abspath(a.ckpt_dir)
    patch_traffic(a.bench)
    lb = os.path.join(a.bench, "leaderboard")
    env = dict(os.environ)
    api = os.path.join(a.carla_root, "PythonAPI")
    eggs = glob.glob(os.path.join(api, "carla", "dist", "carla-*py3.7*.egg"))
    if not eggs:
        sys.exit("no CARLA py3.7 egg under %s; pass --carla-root" % api)
    extra = [lb, os.path.join(lb, "leaderboard"), os.path.join(a.bench, "scenario_runner"), ROOT,
             eggs[0], os.path.join(api, "carla"), api]
    env["PYTHONPATH"] = os.pathsep.join(extra + [env.get("PYTHONPATH", "")])
    env["PROJECT_ROOT"] = ROOT
    env["PROJECT_POLICY_SERVER"] = a.server
    env["PROJECT_LOG"] = os.path.join(a.out, "agent_log.jsonl")
    env.pop("PROJECT_WEATHER", None)  # weather comes from the route file
    if a.record:
        env["PROJECT_RECORD_DIR"] = os.path.abspath(a.record)
    if a.chase:
        env["PROJECT_CHASE_CAM"] = "1"

    # condition-major order: every variant gets the in-distribution runs first
    jobs = [(c, v) for c in a.conditions for v in a.variants]
    started = time.time()
    for k, (cond, variant) in enumerate(jobs, 1):
        name = "%s_seed%d" % (variant, a.seed)
        ckpt = os.path.join(a.ckpt_dir, name + ".pt")
        if not os.path.exists(ckpt):  # also accept <ckpt-dir>/<name>/<name>.pt (train.py layout)
            ckpt = os.path.join(a.ckpt_dir, name, name + ".pt")
        if not os.path.exists(ckpt):
            print("[%d/%d] skip %s / %s: no %s" % (k, len(jobs), variant, cond, ckpt))
            continue
        out_dir = os.path.join(a.out, variant)
        os.makedirs(out_dir, exist_ok=True)
        checkpoint = os.path.join(out_dir, cond + a.tag + ".json")
        drop_crashed(checkpoint)
        if finished(checkpoint, a.n_routes):
            print("[%d/%d] done already: %s / %s" % (k, len(jobs), variant, cond))
            continue
        town, weather, traffic = CONDITIONS[cond]
        env["PROJECT_TRAFFIC"] = str(traffic)
        env["PROJECT_CONDITION"] = cond
        cmd = [sys.executable, os.path.join(lb, "leaderboard", "leaderboard_evaluator.py"),
               "--routes", os.path.join(HERE, "routes", cond + ".xml"),
               "--scenarios", os.path.join(HERE, "routes", "no_scenarios.json"),
               "--agent", os.path.join(HERE, "project_agent.py"),
               "--agent-config", os.path.abspath(ckpt),
               "--checkpoint", checkpoint,
               "--track", "SENSORS", "--repetitions", "1", "--resume", "True",
               "--port", str(a.port), "--trafficManagerPort", str(a.tm_port), "--timeout", "300"]
        print("[%d/%d] %s / %s (%s, %s, %d cars)  elapsed %.0f min"
              % (k, len(jobs), variant, cond, town, weather, traffic, (time.time() - started) / 60),
              flush=True)
        t0 = time.time()
        code = subprocess.call(cmd, cwd=a.bench, env=env)
        print("    exit %d after %.1f min" % (code, (time.time() - t0) / 60), flush=True)
        if not carla_alive(a.port):
            sys.exit("CARLA is not answering on port %d (crashed?). Restart CarlaUE4.exe and run the "
                     "same command again: finished routes are kept and it resumes here." % a.port)
    print("grid finished in %.0f min. Next: python eval/summarize.py %s" % ((time.time() - started) / 60, a.out))


if __name__ == "__main__":
    main()
