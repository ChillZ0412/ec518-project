"""Client side of eval/policy_server.py: a Policy whose act() runs in another process.

Needs only numpy and the standard library, so it works inside the Python 3.7 CARLA env.
"""
import os
import socket
import sys

from policy.policy_interface import Policy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import wire  # noqa: E402


class RemotePolicy(Policy):
    @classmethod
    def load(cls, ckpt_path, address="127.0.0.1:5555", timeout=120.0):
        host, port = address.rsplit(":", 1)
        policy = cls()
        policy.sock = socket.create_connection((host, int(port)), timeout=timeout)
        policy.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # the server loads the checkpoint itself, so pass an absolute path on this machine
        reply = policy._call({"op": "load", "path": os.path.abspath(str(ckpt_path))})
        policy.variant = reply["variant"]
        policy.needs_gt = reply["needs_gt"]
        policy.server_ms = []
        return policy

    def _call(self, header, arrays=None):
        wire.send(self.sock, header, arrays)
        reply, _ = wire.recv(self.sock)
        if not reply.get("ok"):
            raise RuntimeError("policy server: " + reply.get("error", "unknown error"))
        return reply

    def reset(self):
        self._call({"op": "reset"})

    def act(self, obs):
        arrays = {"rgb": obs["rgb"]}
        if self.needs_gt:
            arrays["seg"], arrays["depth"] = obs["seg"], obs["depth"]
        reply = self._call({"op": "act", "speed": float(obs["speed"]), "command": int(obs["command"])},
                           arrays)
        self.server_ms.append(reply["ms"])
        return tuple(reply["control"])

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
