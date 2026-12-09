<p align="center">
  <img src="docs/banner.png" alt="FlashMind: small world models you can walk around in" width="100%">
</p>

<p align="center">
  <b>Small, playable, action-conditioned world models, measured honestly.</b><br>
  Procedural 3D worlds to train on · four pass/fail gates · runs on one GPU
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/main/notebooks/flashmind_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/main/notebooks/flashmind_godot_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Godot%204%20notebook-478cbf?logo=googlecolab&logoColor=white" alt="Open the Godot 4 notebook in Colab"></a>
  <a href="https://github.com/AaronGrace978/FlashMind/actions/workflows/tests.yml"><img src="https://github.com/AaronGrace978/FlashMind/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c" alt="PyTorch 2.2+">
  <img src="https://img.shields.io/badge/WebGL2-worlds-38e8c8" alt="WebGL2">
  <img src="https://img.shields.io/badge/status-research%20preview-f5a623" alt="Status: research preview">
</p>

---

A **world model** watches a game and learns to *be* the game: you press a key, it paints the next frame.
Big labs do this with huge models on huge clusters. FlashMind asks a smaller question:

> Can a small model **demonstrably follow the controls**, **survive long rollouts**, **remember what it saw**,
> and **cost less** than a diffusion-everywhere baseline, scored on worlds it has never seen?

Everything here is built so that question has a measurable answer: our own worlds with exact ground truth,
baselines that expose cheating, and gates that a model either passes or fails.

## The worlds

<p align="center"><img src="docs/worlds.png" alt="Eight procedural worlds: jungle, desert, neon city, snow, volcano, autumn, alien planet, island" width="100%"></p>

**FlashMind Worlds** (`web/world.html`) is a self-contained WebGL2 engine: one HTML file, no build step, no assets.
Every world is generated from a seed: jungle rivers, desert dunes and mesas, a neon city with lit towers and signs,
snowy pine forests, lava fields, autumn hills, an alien planet of glowing crystals and mushrooms, and tropical islands.
Shadow-mapped sun, haze, clouds, a sky with stars, and water, ice, lava or goo that reflect it.

Every world comes in five looks. **HD** (the default) has dense GPU grass that sways in the wind, smooth textured ground,
drifting clouds, soft ambient occlusion, bloom, light shafts and colour grading. **Low-poly** is the flat-shaded original.
**Cel-shaded**, **paper** and **comic ink** are stylised looks: flat colour and clean edges are far easier for a small world model to learn.

<p align="center"><img src="docs/looks.png" alt="The same jungle and alien worlds in HD, low-poly, cel-shaded, paper and comic-ink looks" width="100%"></p>

```bash
python -m http.server -d web 8000    # then open http://localhost:8000/world.html
```

Arrow keys or WASD to move, or press **Wander**. **Model's-eye view** shows the small frame a model would see.
Add `#city`, `#desert`, `#alien` … to the URL to jump straight to a world, and `/lowpoly`, `/cel`, `/paper` or `/comic` for a look (`#snow/paper`).

**The models train on these worlds.** Headless Chrome renders them for the training data and the gates:
Python keeps the exact state (position, heading, gems) and applies the same rules as the page, so every frame
can be redrawn exactly for scoring. Pick the look and the biomes:

```bash
pip install -e .[dev] playwright && python -m playwright install --with-deps chromium
python -m flashmind.cli all --world webgl --look hd --biomes all --preset full --res 128
python -m flashmind.cli tour --world webgl --look paper            # a walk through every biome, no training
```

### Godot 4 worlds

<p align="center"><img src="godot/docs/concept.webp" alt="Design concept for the Godot 4 backend" width="100%"></p>
<p align="center"><sub>Design concept (a mock-up of where it is going, not measured results).</sub></p>

**FlashMind Godot** (`godot/`) is the same first-person world built as a real Godot 4 scene: low-poly pines,
glowing crystal clusters, a mirror-like lake, snowy ranges, real-time shadows and lush grass. It follows the
World3D rules exactly (same map, actions and blocking), and Godot serves frames to Python over TCP, so
`--world godot` works with the recorder, the gates and the models. Design, protocol and play mode: [godot/README.md](godot/README.md).

<a href="https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/main/notebooks/flashmind_godot_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the Godot 4 notebook in Colab"></a>
**Godot 4 notebook:** pick a GPU runtime (a T4 is fine) and **Run all**. It installs Godot, records worlds,
trains, scores and saves everything to Google Drive.

```bash
godot --path godot                                         # play: W/S forward/back, A/D turn
godot --path godot -- --server --port 7777 &               # serve frames (scripts/godot_server.sh on headless boxes)
python -m flashmind.cli all --world godot --preset full --res 128
```

There are also two simpler worlds in pure numpy that need no browser:

| | World | What's in it |
|---|---|---|
| <img src="docs/sim3d.png" width="300"> | **World3D** · `flashmind/sim3d.py` | First-person, 64 or 128 px. Ray-traced soft shadows baked per world, lit trees, lakes that reflect the sky, faceted gems, clouds and mountains. Lakes and trunks block you, gems vanish when collected, the map wraps. 5 actions, 16 headings. |
| | **DinoWorld** · `flashmind/sim.py` | The original top-down world: water, canopies that hide you, gems, wrap-around. |

## The gates

A model has to pass these on **held-out worlds** (splits are by world seed, never by frame):

| Gate | Question | What's measured |
|---|---|---|
| **Control** | Change only the action. Does the outcome change the way the real world's does? | Accuracy with the true actions, with wrong actions (should drop), and against walls (pressing into a lake must not move you) |
| **Rollout** | Replay a recorded key sequence. Is the camera where it should be? | Pose hit rate and error at 1, 4, 16 and 64 steps; frame MSE |
| **Memory** | Walk out and back, or turn round and back. Is the world still the same? | `round_trip@N` and `look_back@N`: the way out **and** the way back must both be right |
| **Cost** | What does a frame cost? | ms per frame (p50/p95), GPU-seconds per generated second at 24 fps, parameters |

**How it can't be gamed.** A *probe* renders the true pose, every pose within two moves, and the tempting
wrong answers ("never moved", "pressed a different key"), and asks which one the generated frame matches.
On real frames it is exact. Two baselines keep everyone honest:

* **copy-last** repeats the last frame. It scores perfectly on "return to where you were" because it never leaves, which is why memory only counts if the way out was right too.
* **latent-gru-shuffled** is trained with the actions scrambled. It learns what happens *on average*. A model that really follows the controls has to beat it.

## The models

| Model | Idea |
|---|---|
| **latent-gru** | A VAE squeezes each frame to 16×16×4 latents; a convolutional GRU, steered by the action through FiLM, predicts the next latent. Each action also owns a learned camera move (zoom and shift) that moves the latent and the hidden state first, fitted to the data before training, so a turn pans the picture instead of smearing it; the GRU fills in the edge that comes into view. Trained on its **own** multi-step rollouts, not just one step ahead. ~2.4 M params. |
| **diffusion** | DIAMOND-style pixel diffusion with EDM preconditioning, sampled in 1 or 4 steps. Past frames get noise of a random level up to σ = 0.7 in training, and the network is told the level, which keeps long rollouts from drifting. The expensive baseline to beat. ~10.7 M params. |
| **copy-last**, **latent-gru-shuffled** | The honesty baselines above. |
| **guided-dream** *(3D-guided, experimental)* | The GRU dreams *geometry* (a G-buffer: cheap colour, normals, depth, squeezed by a G-VAE) and a 1-step diffusion **neural shader** paints it, reusing its own last frame reprojected with depth. A real world model: after the context it sees nothing from the engine. ~5.0 M params. |
| **engine+shader**, **engine-cheap** *(engine in the loop)* | The DLSS-5-style mode: the game engine moves the camera and rasterises the cheap G-buffer, the same shader upgrades it. Not a world model, so compare it on frame MSE and cost; engine-cheap is the unshaded cheap render it has to beat. 2.7 M params. |

### 3D-guided neural rendering

Every 3D frame can come with a **G-buffer** (`flashmind/guidance.py`): cheap colour (World3D: Lambert-lit albedo;
FlashMind Worlds: the low-poly look), view-space normals and log depth, plus the camera pose. With depth and two
poses any pixel can be found in the previous frame (the motion-vector step of DLSS), so the shader gets
G-buffer + its own reprojected last frame + a disocclusion mask, and runs once per frame.
The shader never sees an action, so one set of weights serves both the dreaming GRU and a live engine.

```bash
# RTX 5060 Ti 16 GB (or any CUDA card): records G-buffers into data/<world>-g, trains everything, scores it in one table
python -m flashmind.cli all --world 3d --preset full --res 64 --guided
python -m flashmind.cli all --world webgl --look hd --preset full --res 64 --guided
```

## Run it on Colab

1. Click [**Open in Colab**](https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/main/notebooks/flashmind_colab.ipynb). It opens the WebGL training notebook from `main`.
   While the repo is private, Colab asks you to sign in to GitHub the first time: allow it (and tick **Include private repos** if asked).
2. **Runtime → Change runtime type → A100 GPU, High-RAM.** A T4 works too, slower.
3. In the first cell keep `WORLD = 'webgl'`, pick `LOOK` (`hd`, `paper`, `comic`, `cel`, `lowpoly`), `BIOMES`, `PRESET` and `RES`, then **Runtime → Run all**.

The code is packed inside the notebook, so no token is needed. It installs headless Chrome, shows a walk through every biome before training,
then trains every model, runs the gates and draws each model's dream next to the real world.
Checkpoints and results go to Google Drive; if Colab disconnects, **Run all** again and it picks up where it stopped.

## Run it locally

```bash
pip install -e .[dev] playwright
python -m playwright install --with-deps chromium            # headless Chrome for the WebGL worlds
python -m pytest -q                                          # worlds, probe and gate checks
python -m flashmind.cli all --world webgl --quick            # ~15 min on CPU: proves the pipeline runs
python -m flashmind.cli all --world webgl --look hd --preset full --res 128   # the real run (GPU)
```

| Option | Values |
|---|---|
| `--world` | `webgl` (FlashMind Worlds), `3d` (numpy first-person) or `2d` (top-down) |
| `--look`, `--biomes` | webgl only: `hd`, `lowpoly`, `cel`, `paper`, `comic`; `all` or e.g. `jungle,snow,city` |
| `--preset` | `quick` (smoke test), `full` (T4-sized), `a100` (4,000 worlds, bf16) |
| `--res` | `64` or `128` (not for 2D; about 4× the cost) |
| `--data`, `--runs` | where data and checkpoints go (default `data/<world>`, `runs/<world>`, e.g. `runs/webgl_hd_all`) |
| `--fresh` | redo stages whose output already exists, data included |
| `--retrain` | retrain every model but keep the recorded data |

`all` also retrains, by itself, any checkpoint saved by an older version of a model (and the GRUs when the VAE is retrained), keeping the data.
| `--guided` | 3d / webgl: also record G-buffers and train `gvae`, `gcore` and `shader` (stages `train-gvae`, `train-gcore`, `train-shader`) |

Stages can also run one at a time: `data`, `train-vae`, `train-core`, `train-core-shuffled`, `train-diffusion`, `evaluate`, `visualize`.
Results land in `runs/<world>/results.md`; `visualize` writes `dreams.png` and `dreams.gif`, with a VAE-reconstruction row (the sharpest a latent model can be) and each model's error against the real world.
On CUDA the dataset stays on the GPU when it fits, matmuls use TF32 and diffusion trains in bf16 (A100) or fp16.
After changing code, run `python scripts/build_colab_notebook.py` to repack the notebook.

## Results

The full A100 run hasn't been reported yet. Until it is, the only numbers are CPU smoke tests
(40 training worlds, a few hundred steps), which show the pipeline works and nothing more:

| Model (2D, smoke test) | Control ↑ | Wrong-action ↓ | Walls ↑ | Pos @16 ↑ | ms/frame (CPU) | Params (M) |
|---|---|---|---|---|---|---|
| copy-last | 20% | 20% | 0% | 0% | 0.0 | 0 |
| latent-gru | 60% | 0% | 100% | 67% | 5.1 | 2.4 |
| diffusion-1step | 13% | 0% | 0% | 0% | 31.9 | 10.7 |
| diffusion-4step | 33% | 0% | 0% | 17% | 126.7 | 10.7 |

## Project layout

```
flashmind/
  webworld.py             FlashMind Worlds as a training world (headless Chrome)
  sim.py, sim3d.py        the numpy worlds (exact ground truth)
  data.py                 recording episodes; splits by world seed
  guidance.py             G-buffer layout, camera reprojection (motion vectors)
  models/                 VAE, latent GRU, diffusion U-Net, neural shader + guided models, baselines
  gates.py, gates3d.py    control, rollout, memory and cost gates
  train.py, cli.py        training loops and the command line
  viz.py                  world tours and dream comparisons
web/world.html            FlashMind Worlds, the WebGL2 engine
notebooks/                the Colab notebook (code packed inside)
tests/                    simulator, probe and gate checks
```

## Roadmap

Each step has to earn its place with an ablation on the gates.

- [x] Harness, baselines, cheap core vs diffusion
- [x] Action-shuffled baseline; A100 notebook with resumable training
- [x] World3D: first-person worlds with exact poses and look-back memory
- [x] FlashMind Worlds: eight WebGL2 biomes in five looks (HD, low-poly, cel, paper, comic ink)
- [ ] Full A100 comparison across several seeds
- [x] Train on the WebGL2 worlds (the same shaders rendered headless in Colab)
- [ ] 3D guidance: G-buffers, reprojection and a 1-step neural shader (code in; full-run numbers pending)
- [ ] Dream mode: export a trained model to ONNX and play it in the browser next to the real world
- [ ] Desktop app (Tauri)
- [ ] Selective refinement: call the diffusion model only where the cheap model is unsure
- [ ] Persistent memory, added only where round-trip tests fail

All training data comes from our own simulators. No game footage, no scraped video.
