"""python -m flashmind.cli {data,train-vae,train-core,train-diffusion,evaluate,evaluate-recorded,visualize,all}
       [--world 2d|3d|webgl|godot] [--preset quick|full|a100] [--res 64|128] [--guided]

--guided adds the 3D-guided models (flashmind/models/guided.py): the data stage also records G-buffers
(into data/<world>-g), and `all` also runs train-gvae, train-gcore and train-shader. The baselines share
the runs folder, so ones already trained are reused and every model lands in one results table.

`all` skips any stage whose output already exists (use --fresh to redo), and training
resumes from its last checkpoint, so re-running after a Colab disconnect continues.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import STALE, TEST_SEED0, WORLDS, _renderer_world, check_frames, load, make_splits, record_checked
from .models import CopyLast, DiffusionWorldModel, EngineCheap, EngineShaderModel, GuidedDreamModel, LatentGRUWorldModel
from .models.diffusion import load_unet
from .models.guided import load_shader
from .models.latent_gru import load_core
from .models.vae import load_vae
from .train import ARCH, on_device, train_core, train_diffusion, train_shader, train_vae

PRESETS = {
    #   worlds, val worlds, steps per episode, training steps per model, batch, held-out test worlds
    "quick": dict(train=40, val=8, steps=48, vae=200, core=150, diffusion=150, batch=8, test=6),
    "full": dict(train=2000, val=100, steps=96, vae=15_000, core=20_000, diffusion=30_000, batch=64, test=64),
    "a100": dict(train=4000, val=100, steps=96, vae=25_000, core=30_000, diffusion=50_000, batch=128, test=64),
}
CTX = 4


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gates_for(world: str):
    if world in ("3d", "godot") or world.startswith("webgl"):
        from . import gates3d as g
    else:
        from . import gates as g
    return g


def load_models(runs: Path, dev, diffusion_steps=(1, 4), guided=True):
    models = [CopyLast()]
    if (runs / "vae.pt").exists():
        vae = load_vae(runs / "vae.pt", dev)
        for fname, name in (("core.pt", "latent-gru"), ("core_shuffled.pt", "latent-gru-shuffled")):
            if (runs / fname).exists():
                m = LatentGRUWorldModel(vae, load_core(runs / fname, dev)).eval()
                m.name = name
                models.append(m)
    if (runs / "diffusion.pt").exists():
        net, ctx = load_unet(runs / "diffusion.pt", dev)
        for s in diffusion_steps:
            m = DiffusionWorldModel(net.eval(), ctx, steps=s)
            m.name = f"diffusion-{s}step"
            models.append(m)
    if guided and (runs / "shader.pt").exists():
        shader = load_shader(runs / "shader.pt", dev)
        if (runs / "gvae.pt").exists() and (runs / "gcore.pt").exists():
            gvae = load_vae(runs / "gvae.pt", dev).eval()
            models.append(GuidedDreamModel(gvae, load_core(runs / "gcore.pt", dev).eval(), shader).eval())
        models += [EngineCheap(), EngineShaderModel(shader).eval()]       # engine in the loop: not world models
    return models


ENGINE_NOTE = ("engine-* rows have the game engine in the loop (it moves the camera and draws the cheap G-buffer): "
               "they are not world models, so their Control, Rollout and Memory come from the engine. Compare them "
               "on frame MSE and cost.")


def evaluate(runs: Path, n_test: int, dev, world: str, res: int):
    torch.manual_seed(0)
    np.random.seed(0)
    g = gates_for(world)
    models = load_models(runs, dev, guided=world == "3d" or world.startswith("webgl"))
    guided = any(getattr(m, "guided", False) for m in models)
    # Both the test episodes and each model's scores are saved as they finish, so a run that stops
    # (a Colab disconnect) picks up at the next unscored model instead of starting the gates over.
    test_file = runs / f"test_{world.replace(':', '_').replace(',', '-')}_{res}_{n_test}{'_g' if guided else ''}.npz"
    if test_file.exists():
        test = load(test_file)
        print(f"test worlds: reusing {test_file.name}", flush=True)
    else:
        test = record_checked(range(TEST_SEED0, TEST_SEED0 + n_test), CTX - 1 + 64, world, res, where="test worlds",
                              gbuffer=guided)
        np.savez(test_file.with_name(test_file.stem + ".tmp.npz"), **test)
        test_file.with_name(test_file.stem + ".tmp.npz").replace(test_file)
    stamp = {p.name: p.stat().st_mtime for p in sorted(runs.glob("*.pt"))}   # retrained models are scored again
    partial = runs / "results.partial.json"
    done = json.loads(partial.read_text()) if partial.exists() else {}
    if done.get("stamp") != stamp or done.get("test") != test_file.name:
        done = {"stamp": stamp, "test": test_file.name, "results": {}}
    results = {}
    for model in models:
        print(f"\n== {model.name} ==", flush=True)
        if model.name in done["results"]:
            results[model.name] = done["results"][model.name]
            print("already scored in an earlier run", flush=True)
            continue
        r = {}
        for gate in (g.control_gate, g.rollout_gate, g.memory_gate, g.cost_gate):
            r.update(gate(model, test, CTX, dev))
        results[model.name] = done["results"][model.name] = r
        partial.write_text(json.dumps(done, indent=1))
        print(json.dumps(r, indent=1), flush=True)
    meta = f"{world} world · {res}x{res} · held-out worlds: {n_test} · device: {dev}"
    if guided:
        meta += "\n\n" + ENGINE_NOTE
    (runs / "results.json").write_text(json.dumps({"world": world, "res": res, "device": str(dev),
                                                   "test_worlds": n_test, "results": results}, indent=2))
    (runs / "results.md").write_text(results_table(results, meta))
    print("\n" + results_table(results, meta))


def results_table(results: dict, meta: str) -> str:
    cols = [
        ("control_acc", "Control ↑", "{:.0%}"),
        ("control_acc_wrong_actions", "Wrong-action ↓", "{:.0%}"),
        ("respects_walls", "Walls ↑", "{:.0%}"),
        ("pos_hit@4", "Pos @4 ↑", "{:.0%}"),
        ("pos_hit@16", "Pos @16 ↑", "{:.0%}"),
        ("pos_hit@64", "Pos @64 ↑", "{:.0%}"),
        ("round_trip@8", "Round trip @8 ↑", "{:.0%}"),
        ("round_trip@16", "Round trip @16 ↑", "{:.0%}"),
        ("look_back@4", "Look back 90° ↑", "{:.0%}"),
        ("look_back@8", "Look back 180° ↑", "{:.0%}"),
        ("return_mse@16", "Return MSE @16 ↓", "{:.4f}"),
        ("mse@16", "Frame MSE @16 ↓", "{:.4f}"),
        ("ms_per_frame_p50", "ms/frame p50", "{:.1f}"),
        ("gpu_s_per_s@24fps", "GPU-s per s", "{:.2f}"),
        ("params_M", "Params (M)", "{:.1f}"),
    ]
    cols = [c for c in cols if any(c[0] in r for r in results.values())]
    lines = [meta, "",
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
    p.add_argument("command", choices=["data", "train-vae", "train-core", "train-core-shuffled",
                                       "train-diffusion", "train-gvae", "train-gcore", "train-shader",
                                       "evaluate", "evaluate-recorded", "visualize", "tour", "all"])
    p.add_argument("--world", choices=WORLDS, default="2d")
    p.add_argument("--preset", choices=list(PRESETS), default="full")
    p.add_argument("--quick", action="store_true", help="same as --preset quick")
    p.add_argument("--res", type=int, default=64, help="frame size; the 3D and Godot worlds also render 128")
    p.add_argument("--data", type=Path, default=None, help="default: data/<world>")
    p.add_argument("--runs", type=Path, default=None, help="default: runs/<world>")
    p.add_argument("--fresh", action="store_true", help="redo stages whose outputs already exist")
    p.add_argument("--guided", action="store_true",
                   help="3d / webgl: also record G-buffers and train the 3D-guided shader and dream model")
    p.add_argument("--retrain", action="store_true", help="retrain every model but keep the recorded data")
    p.add_argument("--look", default="hd", help="webgl only: hd, lowpoly, cel, paper or comic")
    p.add_argument("--biomes", default="all", help="webgl only: all, or a list such as jungle,snow,city")
    p.add_argument("--train-worlds", type=int, default=None, help="override the preset's number of training worlds")
    p.add_argument("--val-worlds", type=int, default=None, help="override the preset's number of validation worlds")
    p.add_argument("--test-worlds", type=int, default=None, help="override the preset's number of held-out test worlds")
    args = p.parse_args()
    if args.world == "webgl":
        from .webworld import parse, world_id
        args.world = world_id(args.look, args.biomes)
        parse(args.world)                                       # fail early on a typo
    preset = "quick" if args.quick else args.preset
    cfg = dict(PRESETS[preset])
    for key in ("train", "val", "test"):
        if getattr(args, f"{key}_worlds") is not None:
            cfg[key] = getattr(args, f"{key}_worlds")
    dev = device()
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    tag = args.world.replace(":", "_").replace(",", "-")
    guided = args.guided or args.command in ("train-gvae", "train-gcore", "train-shader")
    if guided and not (args.world == "3d" or args.world.startswith("webgl")):
        p.error("--guided needs --world 3d or webgl (the worlds that draw G-buffers)")
    data_dir = args.data or Path("data") / (tag + ("-g" if guided else ""))
    runs = args.runs or Path("runs") / tag
    runs.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"
    print(f"device: {gpu}  world: {args.world}  res: {args.res}  preset: {preset}", flush=True)
    cmd = args.command
    if cmd == "tour":
        from .viz import world_tour
        for path in world_tour(runs, world=args.world, res=128 if args.world != "2d" else 64):
            print(f"wrote {path}")
        return
    run_all = cmd == "all"
    redone = set()

    def stale(path: Path, kind: str) -> bool:
        return torch.load(path, map_location="cpu").get("arch") != ARCH[kind]

    def todo(stage: str, path: Path, kind: str | None = None, needs: str | None = None) -> bool:
        go = cmd == stage
        if not go and run_all:
            if not path.exists() or args.fresh or (args.retrain and kind):
                go = True
            elif kind and stale(path, kind):
                print(f"{stage}: {path} is from an older model version, retraining", flush=True)
                go = True
            elif needs in redone:
                print(f"{stage}: {needs} was retrained, so this is too", flush=True)
                go = True
            else:
                print(f"skip {stage}: {path} exists (--fresh to redo everything, --retrain to redo models)", flush=True)
        if go:
            redone.add(stage)
        return go

    if todo("data", data_dir / "train.npz"):
        make_splits(data_dir, cfg["train"], cfg["val"], cfg["steps"], args.world, args.res, fresh=args.fresh,
                    gbuffer=guided)
    elif run_all and _renderer_world(args.world) and (data_dir / "train.npz").exists():
        with np.load(data_dir / "train.npz") as d:          # data from an earlier run: make sure it is not blank
            check_frames(d["frames"], f"existing {data_dir / 'train.npz'}", STALE)
        print("checked the saved training data: frames are not blank", flush=True)
    train = None

    def train_data():
        nonlocal train
        if train is None:
            train = on_device(load(data_dir / "train.npz"), dev)
        return train

    def vae():
        return load_vae(runs / "vae.pt", dev)

    if todo("train-vae", runs / "vae.pt", "vae"):
        train_vae(train_data(), dev, cfg["vae"], cfg["batch"], runs / "vae.pt")
    if todo("train-core", runs / "core.pt", "core", needs="train-vae"):
        train_core(train_data(), vae(), dev, cfg["core"], cfg["batch"], runs / "core.pt", ctx=CTX)
    if todo("train-core-shuffled", runs / "core_shuffled.pt", "core", needs="train-vae"):
        train_core(train_data(), vae(), dev, cfg["core"], cfg["batch"], runs / "core_shuffled.pt", ctx=CTX,
                   shuffle_actions=True)
    if todo("train-diffusion", runs / "diffusion.pt", "diffusion"):
        train_diffusion(train_data(), dev, cfg["diffusion"], cfg["batch"], runs / "diffusion.pt", ctx=CTX)

    def gvae():
        return load_vae(runs / "gvae.pt", dev)

    if guided:   # the 3D-guided models: G-VAE, then the GRU over G-buffer latents, then the shader
        if todo("train-gvae", runs / "gvae.pt", "vae"):
            train_vae(train_data(), dev, cfg["vae"], cfg["batch"], runs / "gvae.pt", key="gbuf")
        if todo("train-gcore", runs / "gcore.pt", "core", needs="train-gvae"):
            train_core(train_data(), gvae(), dev, cfg["core"], cfg["batch"], runs / "gcore.pt", ctx=CTX, key="gbuf")
        if todo("train-shader", runs / "shader.pt", "shader", needs="train-gvae"):
            train_shader(train_data(), dev, cfg["diffusion"], cfg["batch"], runs / "shader.pt",
                         gvae=gvae() if (runs / "gvae.pt").exists() else None)
    train = None
    if cmd in ("evaluate", "all"):
        evaluate(runs, cfg["test"], dev, args.world, args.res)
    if cmd == "evaluate-recorded":
        # no engine needed: scores models on recorded held-out episodes (val.npz, or test.npz if present)
        from .recorded import dreams_recorded, evaluate_recorded, results_table as recorded_table
        torch.manual_seed(0)
        split = data_dir / "test.npz" if (data_dir / "test.npz").exists() else data_dir / "val.npz"
        held = load(split)
        models = load_models(runs, dev, guided="gbuf" in held)
        res_ = held["frames"].shape[2]
        results = evaluate_recorded(models, held, CTX, dev, episodes=cfg["test"])
        meta = (f"{args.world} world · {res_}x{res_} · recorded held-out episodes: {min(cfg['test'], len(held['frames']))}"
                f" from {split.name} · device: {dev}")
        (runs / "results_recorded.json").write_text(json.dumps({"world": args.world, "res": res_, "results": results}, indent=2))
        (runs / "results_recorded.md").write_text(recorded_table(results, meta))
        print("\n" + recorded_table(results, meta))
        for path in dreams_recorded(models, held, CTX, dev, runs):
            print(f"wrote {path}")
    if cmd in ("visualize", "all"):
        from .viz import visualize
        torch.manual_seed(0)
        models = load_models(runs, dev, guided=args.world == "3d" or args.world.startswith("webgl"))
        for path in visualize(models, runs, CTX, dev, world=args.world, res=args.res):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
