"""python -m flashmind.cli {data,train-vae,train-core,train-diffusion,evaluate,all} [--quick]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import gates
from .data import TEST_SEED0, load, make_splits, record
from .models import CopyLast, DiffusionWorldModel, LatentGRUWorldModel, VAE
from .models.diffusion import UNet
from .models.latent_gru import LatentGRUCore
from .train import train_core, train_diffusion, train_vae

PRESETS = {
    #           worlds  val steps  vae_steps core_steps diff_steps batch test_worlds
    "quick": dict(train=40, val=8, steps=48, vae=200, core=150, diffusion=150, batch=8, test=6),
    "full": dict(train=2000, val=100, steps=96, vae=15_000, core=20_000, diffusion=30_000, batch=64, test=64),
}
CTX = 4


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(runs: Path, dev, diffusion_steps=(1, 4)):
    models = [CopyLast()]
    if (runs / "vae.pt").exists() and (runs / "core.pt").exists():
        vae = VAE().to(dev)
        vae.load_state_dict(torch.load(runs / "vae.pt", map_location=dev)["state"])
        core = LatentGRUCore().to(dev)
        core.load_state_dict(torch.load(runs / "core.pt", map_location=dev)["state"])
        models.append(LatentGRUWorldModel(vae, core).eval())
    if (runs / "diffusion.pt").exists():
        ck = torch.load(runs / "diffusion.pt", map_location=dev)
        net = UNet(ck["ctx"]).to(dev)
        net.load_state_dict(ck["state"])
        for s in diffusion_steps:
            m = DiffusionWorldModel(net.eval(), ck["ctx"], steps=s)
            m.name = f"diffusion-{s}step"
            models.append(m)
    return models


def evaluate(runs: Path, n_test: int, dev):
    torch.manual_seed(0)
    np.random.seed(0)
    test = record(range(TEST_SEED0, TEST_SEED0 + n_test), CTX - 1 + 64)
    results = {}
    for model in load_models(runs, dev):
        print(f"\n== {model.name} ==", flush=True)
        r = {}
        for gate in (gates.control_gate, gates.rollout_gate, gates.memory_gate, gates.cost_gate):
            r.update(gate(model, test, CTX, dev))
        results[model.name] = r
        print(json.dumps(r, indent=1), flush=True)
    (runs / "results.json").write_text(json.dumps({"device": str(dev), "test_worlds": n_test, "results": results}, indent=2))
    (runs / "results.md").write_text(results_table(results, str(dev), n_test))
    print("\n" + results_table(results, str(dev), n_test))


def results_table(results: dict, dev: str, n_test: int) -> str:
    cols = [
        ("control_acc", "Control ↑", "{:.0%}"),
        ("control_acc_wrong_actions", "Wrong-action ↓", "{:.0%}"),
        ("respects_walls", "Walls ↑", "{:.0%}"),
        ("pos_hit@4", "Pos @4 ↑", "{:.0%}"),
        ("pos_hit@16", "Pos @16 ↑", "{:.0%}"),
        ("pos_hit@64", "Pos @64 ↑", "{:.0%}"),
        ("round_trip@8", "Round trip @8 ↑", "{:.0%}"),
        ("round_trip@16", "Round trip @16 ↑", "{:.0%}"),
        ("return_mse@8", "Return MSE @8 ↓", "{:.4f}"),
        ("return_mse@16", "Return MSE @16 ↓", "{:.4f}"),
        ("ms_per_frame_p50", "ms/frame p50", "{:.1f}"),
        ("ms_per_frame_p95", "ms/frame p95", "{:.1f}"),
        ("gpu_s_per_s@24fps", "GPU-s per s", "{:.2f}"),
        ("params_M", "Params (M)", "{:.1f}"),
    ]
    lines = [f"Held-out worlds: {n_test} · device: {dev}", "",
             "| Model | " + " | ".join(c[1] for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for name, r in results.items():
        cells = []
        for key, _, fmt in cols:
            v = r.get(key)
            cells.append("–" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["data", "train-vae", "train-core", "train-diffusion", "evaluate", "visualize", "all"])
    p.add_argument("--quick", action="store_true", help="tiny settings to check everything runs")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = p.parse_args()
    cfg = PRESETS["quick" if args.quick else "full"]
    dev = device()
    args.runs.mkdir(parents=True, exist_ok=True)
    print(f"device: {dev}  preset: {'quick' if args.quick else 'full'}", flush=True)
    cmd = args.command
    if cmd in ("data", "all"):
        make_splits(args.data, cfg["train"], cfg["val"], cfg["steps"])
    if cmd in ("train-vae", "train-core", "train-diffusion", "all"):
        train = load(args.data / "train.npz")
    if cmd in ("train-vae", "all"):
        train_vae(train, dev, cfg["vae"], cfg["batch"], args.runs / "vae.pt")
    if cmd in ("train-core", "all"):
        vae = VAE().to(dev)
        vae.load_state_dict(torch.load(args.runs / "vae.pt", map_location=dev)["state"])
        train_core(train, vae, dev, cfg["core"], cfg["batch"], args.runs / "core.pt", ctx=CTX)
    if cmd in ("train-diffusion", "all"):
        train_diffusion(train, dev, cfg["diffusion"], cfg["batch"], args.runs / "diffusion.pt", ctx=CTX)
    if cmd in ("evaluate", "all"):
        evaluate(args.runs, cfg["test"], dev)
    if cmd in ("visualize", "all"):
        from .viz import visualize
        torch.manual_seed(0)
        for path in visualize(load_models(args.runs, dev), args.runs, CTX, dev):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
