"""Tiny message format for the policy server (eval/policy_server.py <-> policy/remote.py).

Works on Python 3.7 (CARLA client side) and 3.10+ (server side); needs only numpy.
One message = 4-byte length + 4-byte header length + JSON header + raw array bytes.
"""
import json
import struct

import numpy as np

_LEN = struct.Struct(">I")


def _recv_exact(sock, n):
    chunks, got = [], 0
    while got < n:
        chunk = sock.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def send(sock, header, arrays=None):
    """header: JSON-serializable dict. arrays: optional dict name -> numpy array."""
    header = dict(header)
    blobs, specs = [], []
    for name, value in (arrays or {}).items():
        value = np.ascontiguousarray(value)
        specs.append({"name": name, "dtype": value.dtype.str, "shape": list(value.shape),
                      "nbytes": int(value.nbytes)})
        blobs.append(value.tobytes())
    header["arrays"] = specs
    head = json.dumps(header).encode("utf-8")
    body = _LEN.pack(len(head)) + head + b"".join(blobs)
    sock.sendall(_LEN.pack(len(body)) + body)


def recv(sock):
    """Returns (header dict, dict name -> numpy array)."""
    size = _LEN.unpack(_recv_exact(sock, 4))[0]
    body = _recv_exact(sock, size)
    head_len = _LEN.unpack(body[:4])[0]
    header = json.loads(body[4:4 + head_len].decode("utf-8"))
    arrays, offset = {}, 4 + head_len
    for spec in header.pop("arrays", []):
        n = spec["nbytes"]
        arrays[spec["name"]] = np.frombuffer(body[offset:offset + n], dtype=np.dtype(spec["dtype"])) \
            .reshape(spec["shape"]).copy()
        offset += n
    return header, arrays
