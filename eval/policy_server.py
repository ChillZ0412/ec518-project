"""Run any trained policy in a modern Python env and serve it to the CARLA agent.

Why: the CARLA 0.9.10 client only works on Python 3.7 (torch 1.13), but DINOv2, Depth
Anything V2 and SegFormer need a recent transformers / torch. So the leaderboard agent
(Python 3.7) sends each observation over a local socket, and this process (Python 3.10,
conda env "vfm") runs Policy.act() with exactly the code used for training-time features.

Usage, in a second Anaconda Prompt (conda env "vfm"), from the repo root:
    python eval/policy_server.py --port 5555 --device cuda
then run the leaderboard with PROJECT_POLICY_SERVER=127.0.0.1:5555 (see eval/run_grid.py).
"""
import argparse
import gc
import os
import socket
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import wire  # noqa: E402


class Server(object):
    def __init__(self, device):
        self.device = device
        self.path, self.policy = None, None

    def load(self, path):
        if path == self.path:
            return self.policy
        import torch
        from policy.policy_interface import load_policy
        self.policy = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        started = time.perf_counter()
        self.policy = load_policy(path, device=self.device)
        self.path = path
        print("loaded %s (%s) in %.1fs" % (path, getattr(self.policy, "variant", "?"),
                                           time.perf_counter() - started), flush=True)
        return self.policy

    def handle(self, header, arrays):
        op = header["op"]
        if op == "load":
            policy = self.load(header["path"])
            return {"ok": True, "variant": getattr(policy, "variant", header["path"]),
                    "needs_gt": bool(getattr(policy, "needs_gt", False))}
        if op == "reset":
            self.policy.reset()
            return {"ok": True}
        if op == "act":
            obs = dict(arrays)
            obs["speed"] = float(header["speed"])
            obs["command"] = int(header["command"])
            started = time.perf_counter()
            control = self.policy.act(obs)
            return {"ok": True, "control": [float(v) for v in control],
                    "ms": (time.perf_counter() - started) * 1000.0}
        if op == "ping":
            return {"ok": True}
        raise ValueError("unknown op %r" % op)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preload", help="checkpoint to load at startup (optional)")
    args = parser.parse_args()
    server = Server(args.device)
    if args.preload:
        server.load(args.preload)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.host, args.port))
    listener.listen(1)
    print("policy server on %s:%d, device %s. Ctrl+C to stop." % (args.host, args.port, args.device),
          flush=True)
    while True:
        conn, _ = listener.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        steps = 0
        try:
            while True:
                header, arrays = wire.recv(conn)
                try:
                    reply = server.handle(header, arrays)
                except Exception as error:  # report to the agent instead of dying
                    print("error in %s: %r" % (header.get("op"), error), flush=True)
                    reply = {"ok": False, "error": "%s: %s" % (type(error).__name__, error)}
                wire.send(conn, reply)
                steps += header.get("op") == "act"
        except ConnectionError:
            pass
        finally:
            conn.close()
            print("client disconnected after %d steps" % steps, flush=True)


if __name__ == "__main__":
    main()
