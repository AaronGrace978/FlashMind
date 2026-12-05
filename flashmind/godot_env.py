"""GodotWorld: the FlashMind world rendered by Godot 4, driven over TCP.

Godot owns the look (low-poly pines, crystals, a reflecting lake, mountains, real-time
lighting); the rules are the same as World3D's, so the models, the data recorder and
the 3D gates work unchanged:

    actions   0 stay, 1 forward, 2 back, 3 turn left, 4 turn right
    pose      (x, y, heading) on a 256 x 256 wrapping map, 16 headings, 4 units per move
    blocking  water and tree trunks; crystals (gems) vanish when you walk into them

The server is stateless per request: every request carries the full world state
(seed, pose, collected gems), so `clone()` is free and the gates can render any
candidate pose. Start the server with

    godot --path godot -- --server --port 7777          # needs a display or xvfb-run

and use `--world godot` in the CLI. `FLASHMIND_GODOT=host:port` points elsewhere.

Wire protocol (one TCP connection per process, requests answered in order):
    request   one line of JSON, e.g.
              {"op": "step", "seed": 3, "res": 64, "pose": [x, y, h], "collected": [2, 7], "action": 1}
    response  one line of JSON {"ok": true, "pose": [...], "collected": [...], "n_gems": 40, "bytes": N}
              followed by N raw bytes: an RGB8 frame of res x res x 3 (N = 0 when no frame was asked for)
    ops       hello | reset (seed, res) | step (+ action) | render | bye
              "frame": false on reset/step skips the image.

`serve_reference()` speaks the same protocol with World3D behind it: the tests use it,
and it lets you work on the Python side without Godot installed.
"""
from __future__ import annotations

import json
import os
import socket
import socketserver
import threading

import numpy as np

PROTOCOL = 1
DEFAULT_ADDR = "127.0.0.1:7777"


class GodotError(RuntimeError):
    pass


class GodotClient:
    def __init__(self, addr: str | None = None, timeout: float = 120.0):
        host, port = (addr or os.environ.get("FLASHMIND_GODOT", DEFAULT_ADDR)).rsplit(":", 1)
        self.addr = f"{host}:{port}"
        try:
            self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        except OSError as e:
            raise GodotError(
                f"no Godot server at {self.addr} ({e}). Start one with "
                "`godot --path godot -- --server --port 7777` (xvfb-run on a headless machine), "
                "or set FLASHMIND_GODOT=host:port") from e
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("rb")
        hello = self.call("hello")[0]
        if hello.get("protocol") != PROTOCOL:
            raise GodotError(f"server speaks protocol {hello.get('protocol')}, client speaks {PROTOCOL}")
        self.info = hello

    def call(self, op: str, **kw):
        self.sock.sendall((json.dumps({"op": op, **kw}) + "\n").encode())
        line = self.rfile.readline()
        if not line:
            raise GodotError(f"Godot server at {self.addr} closed the connection")
        head = json.loads(line)
        if not head.get("ok"):
            raise GodotError(head.get("error", "unknown error"))
        n = int(head.get("bytes", 0))
        data = self.rfile.read(n) if n else b""
        if len(data) != n:
            raise GodotError("short frame from Godot server")
        return head, data

    def close(self):
        try:
            self.sock.sendall(b'{"op": "bye"}\n')
        except OSError:
            pass
        self.sock.close()


_CLIENTS: dict = {}


def shared_client(addr: str | None = None) -> GodotClient:
    """One connection per process and address (worker processes open their own)."""
    key = (os.getpid(), addr or os.environ.get("FLASHMIND_GODOT", DEFAULT_ADDR))
    if key not in _CLIENTS:
        _CLIENTS[key] = GodotClient(key[1])
    return _CLIENTS[key]


class GodotWorld:
    """Same interface as World3D: step, render, pose, clone, seed, res, collected."""

    def __init__(self, seed: int, res: int = 64, client: GodotClient | None = None, _state=None):
        self.seed, self.res = int(seed), int(res)
        self.client = client or shared_client()
        if _state is None:
            head, _ = self.client.call("reset", seed=self.seed, res=self.res, frame=False)
            self._pose = tuple(head["pose"])
            self.collected = np.zeros(int(head["n_gems"]), bool)
            self.collected[head["collected"]] = True
        else:
            self._pose, self.collected = _state

    def _req(self, op, frame=True, **kw):
        head, data = self.client.call(op, seed=self.seed, res=self.res, pose=list(self._pose),
                                      collected=np.flatnonzero(self.collected).tolist(), frame=frame, **kw)
        return head, (np.frombuffer(data, np.uint8).reshape(self.res, self.res, 3).copy() if data else None)

    def step(self, action: int, frame: bool = True):
        head, img = self._req("step", frame=frame, action=int(action))
        self._pose = (float(head["pose"][0]), float(head["pose"][1]), int(head["pose"][2]))
        self.collected[:] = False
        self.collected[head["collected"]] = True
        return img

    def render(self, pose=None) -> np.ndarray:
        if pose is None:
            return self._req("render")[1]
        saved, self._pose = self._pose, tuple(pose)
        try:
            return self._req("render")[1]
        finally:
            self._pose = saved

    def pose(self):
        return self._pose

    def clone(self) -> "GodotWorld":
        return GodotWorld(self.seed, self.res, self.client, _state=(self._pose, self.collected.copy()))


# --- reference server (World3D behind the Godot protocol) -------------------------------------------

def _handler_for(make):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            worlds = {}
            for line in self.rfile:
                req = json.loads(line)
                op = req.get("op")
                if op == "bye":
                    return
                try:
                    if op == "hello":
                        head, img = {"ok": True, "protocol": PROTOCOL, "engine": "reference (World3D)"}, None
                    else:
                        key = (int(req["seed"]), int(req["res"]))
                        if key not in worlds:
                            worlds[key] = make(*key)
                        w = worlds[key].clone()
                        if op != "reset":
                            x, y, h = req["pose"]
                            w.state.x, w.state.y, w.state.heading = float(x), float(y), int(h)
                            w.collected[:] = False
                            w.collected[req.get("collected", [])] = True
                        img = None
                        if op == "step":
                            w.step(int(req["action"]))
                        elif op not in ("reset", "render"):
                            raise ValueError(f"unknown op {op!r}")
                        if req.get("frame", True):
                            img = w.render()
                        head = {"ok": True, "pose": list(w.pose()), "n_gems": len(w.collected),
                                "collected": np.flatnonzero(w.collected).tolist()}
                except Exception as e:  # noqa: BLE001  (report to the client, keep serving)
                    head, img = {"ok": False, "error": f"{type(e).__name__}: {e}"}, None
                data = b"" if img is None else np.ascontiguousarray(img, np.uint8).tobytes()
                head["bytes"] = len(data)
                self.wfile.write((json.dumps(head) + "\n").encode() + data)
    return Handler


def serve_reference(port: int = 7777, host: str = "127.0.0.1", background: bool = False):
    """Serve World3D over the Godot protocol. Returns the server (port 0 picks a free port)."""
    from .sim3d import World3D

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server((host, port), _handler_for(lambda seed, res: World3D(seed, res=res)))
    if background:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    else:
        print(f"reference server (World3D) on {host}:{srv.server_address[1]}", flush=True)
        srv.serve_forever()
    return srv


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Godot-protocol reference server backed by World3D")
    p.add_argument("--port", type=int, default=7777)
    p.add_argument("--host", default="127.0.0.1")
    a = p.parse_args()
    serve_reference(a.port, a.host)
