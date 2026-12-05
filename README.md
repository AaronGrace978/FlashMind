# FlashMind

| Python worlds (2D / 3D) | Godot 4 worlds |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/main/notebooks/flashmind_colab.ipynb) | [![Open the Godot 4 notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/claude/godot4-backend/notebooks/flashmind_godot_colab.ipynb) |

![The Godot 4 backend: design concept](godot/docs/concept.webp)
<sub>Godot 4 backend, design concept (a mock-up, not measured results). See [godot/README.md](godot/README.md).</sub>

Small, playable, action-conditioned world models that are measured honestly.

The first target is not "recreate Genie". It is:

> A small world model that demonstrably follows controls, survives multi-step rollouts,
> and costs less than a diffusion-everywhere baseline, scored on held-out worlds.

## What's here (v0.1)

| Piece | File | What it does |
|---|---|---|
| **World3D simulator** | `flashmind/sim3d.py` | First-person 3D version: perspective ground with sun-tinted haze, **ray-traced soft shadows** (a ray from every ground patch to the sun through each tree crown and trunk, baked per world), lit crowns, trunks and faceted gems, lakes that reflect the sky and glint, clouds and lit mountains, 2x supersampling. Same rules: lakes and trunks block, gems vanish, the map wraps. Actions: stay, forward, back, turn left, turn right (16 headings). Renders 64 or 128 px. |
| **3D gates** | `flashmind/gates3d.py` | Same four gates against exact poses. The probe renders the true pose, every pose within two moves, and the obvious wrong answers ("never moved", "other action") and asks which one the generated frame matches. Adds `look_back@N`: turn round and back, the real memory test in 3D. |
| **Godot 4 backend** | `godot/`, `flashmind/godot_env.py` | The same first-person world as a real Godot 4 scene: low-poly pines, glowing crystals, reflecting lakes, snowy ranges, real-time soft shadows. Same rules and actions as World3D, served to Python over TCP (`--world godot`); playable with a debug HUD. See [`godot/README.md`](godot/README.md). |
| **DinoWorld simulator** | `flashmind/sim.py` | Ground truth. A fresh procedural world per seed: water blocks movement, tree canopies hide Dino (occlusion), gems vanish when collected (persistent state), the map wraps (revisits). Exact state is always known. |
| **Data** | `flashmind/data.py` | Records frames, actions and exact state. A sticky random player that sometimes retraces its steps, so revisits are in the data. Splits are by **world seed**, never by frame. |
| **Copy-last baseline** | `flashmind/models/baselines.py` | Repeats the last frame. Anything that can't beat it is ignoring dynamics. |
| **Cheap core** | `flashmind/models/vae.py`, `latent_gru.py` | VAE (64×64 → 16×16×4 latents) + convolutional GRU conditioned on the action with FiLM. Trained on its **own multi-step rollouts**, not just next-frame prediction. |
| **Diffusion baseline** | `flashmind/models/diffusion.py` | DIAMOND-style pixel diffusion with EDM preconditioning and noisy-context augmentation, sampled with 1 or 4 steps. |
| **Position probe** | `flashmind/probe.py` | Finds where a generated frame puts Dino by matching it against the true world. Verified exact on real frames (`tests/`). |
| **Four gates** | `flashmind/gates.py` | Control, rollout, memory and cost, on held-out worlds. |

## The gates

| Gate | Question | Metrics |
|---|---|---|
| **Control** | Change only the action: does the outcome change like the real world's? | `control_acc` (true actions), `control_acc_wrong_actions` (should be low: a model that scores the same with wrong actions ignores them), `respects_walls` (moves into water must not move) |
| **Rollout** | Replay a recorded action sequence: is Dino where he should be? | Position hit rate and error at 1, 4, 16 and 64 steps, plus frame MSE |
| **Memory** | Walk out N steps and back. | `round_trip@N`: the turnaround **and** the return must both be right. Return MSE alone is a trap: copy-last "returns" perfectly because it never leaves. |
| **Cost** | What does a frame cost? | p50/p95 ms per frame at batch 1, GPU-seconds per generated second at 24 fps, parameters |

## Run it

```bash
pip install -e .[dev]
python -m pytest -q                         # simulator, probe and gate sanity checks
python -m flashmind.cli all --quick         # ~10 min on CPU: proves the pipeline runs
python -m flashmind.cli all                 # full run: GPU recommended (Colab T4 or better)
```

```bash
python -m flashmind.cli all --world 3d --quick              # the 3D world, smoke test
python -m flashmind.cli all --world 3d --preset a100 --res 128   # the real 3D run on an A100
```

```bash
scripts/godot_server.sh 7777 &                              # Godot 4.3+ renders the world (xvfb on headless boxes)
python -m flashmind.cli all --world godot --preset a100 --res 128
```

Options: `--world 2d|3d|godot`, `--preset quick|full|a100`, `--res 64|128` (128 is 3D/Godot only), `--data`, `--runs` (default `data/<world>`, `runs/<world>`).
Steps can be run one at a time: `data`, `train-vae`, `train-core`, `train-core-shuffled`, `train-diffusion`, `evaluate`, `visualize`.
`all` skips stages whose output exists (`--fresh` redoes them) and training resumes from a checkpoint saved every 5 minutes, so after a Colab disconnect you just run it again.
`latent-gru-shuffled` is the control experiment: the same core trained with actions scrambled between sequences. A model that follows the controls must beat it.
On CUDA the dataset is kept on the GPU when it fits, matmuls use TF32 and diffusion trains in bf16 (A100) or fp16.

Results land in `runs/<world>/results.md` and `results.json`; `visualize` draws `dreams.png` and `dreams.gif` (the real world vs each model's dream from the same key presses).
On Colab, use the **Open in Colab** badge at the top: choose an A100 (High-RAM), set `WORLD`, `PRESET`, `RES`, and Run all. It shows a walk through the 3D world before training and saves everything to Google Drive.
The code is packed inside the notebook, so no token is needed; after changing code, run `python scripts/build_colab_notebook.py` to repack it.

### Smoke-test numbers (not results)

From `--quick` on a CPU: 40 training worlds, a few hundred training steps, 6 test worlds.
They only show the pipeline works; the full run is the experiment.

| Model | Control ↑ | Wrong-action ↓ | Walls ↑ | Pos @16 ↑ | Round trip @8 ↑ | ms/frame p50 (CPU) | Params (M) |
|---|---|---|---|---|---|---|---|
| copy-last | 20% | 20% | 0% | 0% | 0% | 0.0 | 0 |
| latent-gru | 60% | 0% | 100% | 67% | 0% | 5.1 | 2.4 |
| diffusion-1step | 13% | 0% | 0% | 0% | 0% | 31.9 | 10.7 |
| diffusion-4step | 33% | 0% | 0% | 17% | 0% | 126.7 | 10.7 |

## Roadmap

Each step has to earn its complexity through an ablation on the gates.

1. **v0.1 (this):** harness, baselines, cheap core vs diffusion.
2. **Full-scale comparison** on a GPU; multiple seeds; action-shuffled *training* baseline (added).
2b. **3D world (added):** first-person World3D with exact poses, the same gates plus look-back memory.
3. **Selective refinement:** a calibrated predictor decides when the diffusion model is worth calling; report the cost/quality trade-off.
4. **Persistent memory:** recurrent compressed state or retrieval, added only where round-trip tests fail.
5. **Engine-state + neural renderer:** a real engine (three.js) owns state; the model paints frames from rough renders of DinoBuddy's own 3D model.
6. **Latent-space agents:** policies trained on latents without decoding RGB.

Training data is generated by our own simulators and renders only.
