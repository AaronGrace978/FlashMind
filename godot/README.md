# FlashMind · Godot 4 backend

[![Open the Godot notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AaronGrace978/FlashMind/blob/godot4/notebooks/flashmind_godot_colab.ipynb) &nbsp;**Run all in Colab** (T4 or A100): installs Godot, records worlds, trains and scores.

![Design concept: the Godot world on the left, ground truth vs the model's dream and the gates on the right](docs/concept.webp)

<sub>Design concept (a mock-up of where this is going, not measured results). Real frames come from `--selftest` and play mode, and real scores from the notebook.</sub>

The FlashMind world as a real 3D scene in Godot 4: low-poly pines, glowing crystal
clusters, lakes that reflect the sky, snow-capped mountain ranges, soft real-time
shadows. It follows **exactly the same rules as `World3D`** (`flashmind/sim3d.py`),
so the models, the data recorder and the 3D gates run unchanged with `--world godot`.

| Rule | Value |
|---|---|
| Map | 256 × 256 units, wrapping (rendered as 3 × 3 tiles, so the seam never shows) |
| Pose | `(x, y, heading)`, 16 headings of 22.5°, heading 0 looks along +x |
| Actions | `0` stay, `1` forward 4 units, `2` back, `3` turn left, `4` turn right |
| Blocking | lakes, and tree trunks within 2.5 units |
| Crystals | vanish when you come within 3 units (persistent state) |
| Camera | eye height 5, 90° field of view, horizon at 26/64 of the frame |

Every world comes from its seed. Rendering is deterministic (nothing animates, no
temporal effects), so the gates can render any candidate pose and compare.

![Top-down maps made by the world generator: lakes, beaches, pines, crystals and the start pose](docs/layouts.png)

## Design

![Architecture: Godot owns the rules and the look, Python owns the models; they talk over TCP](docs/architecture.svg)

* **Godot is the ground truth.** `world_data.gd` makes the layout from the seed and applies the rules;
  `world_scene.gd` and `renderer.gd` only draw it. The rules are the same as World3D's, so nothing in the
  models or gates changes.
* **Stateless server.** Every request carries the seed, pose and collected crystals. `clone()` costs nothing
  and the gates can render any candidate pose, which is what the probe needs.
* **One renderer per connection.** Recorder worker processes each open a connection and render in parallel.
* **Deterministic frames.** No animation, TAA or volumetrics; the sky is processed in one go. `--selftest`
  checks that the same pose gives the same bytes.

## Train it on Colab

![Workflow: Run all installs Godot, records worlds, trains on the GPU and scores the models, all inside Colab](docs/workflow.svg)

Open [`notebooks/flashmind_godot_colab.ipynb`](../notebooks/flashmind_godot_colab.ipynb) with the button above,
choose a GPU runtime (**T4 works**; A100 is faster) and **Run all**. Resolution, training length and dataset size adapt to the GPU and memory. Nothing to install or upload:

1. it installs Godot 4.3 and a virtual display, starts the server (Forward+ if Vulkan works, else the
   OpenGL Compatibility renderer) and shows the first frame,
2. measures how fast Godot records, then records as many worlds as fit in `RECORD_MINUTES`,
3. trains the four models on the GPU (resumable),
4. scores them on held-out worlds (frame error, action gap, cost) and runs the full probe gates against Godot.

Data, checkpoints and results go to `MyDrive/FlashMind`; Run all again after a disconnect and it carries on.
Godot renders on Colab's CPU (no screen for the GPU), so recording is the slow part; on your own machine with a
GPU, `python -m flashmind.cli data --world godot` is much faster.

## Run it

Godot **4.3 or newer** (standard build, not .NET).

```bash
godot --path godot                                  # play: W/S forward/back, A/D turn, N next world
godot --path godot -- --seed 42                     # play a given world
godot --path godot -- --selftest                    # rules + deterministic rendering, writes sample frames
godot --path godot -- --server --port 7777          # serve frames to Python
```

On a machine without a display (a cloud GPU box), give Godot a virtual one:

```bash
scripts/godot_server.sh 7777                         # xvfb-run wrapper; GODOT=/path/to/godot if not on PATH
```

`--headless` will **not** work for the server: it swaps in a dummy renderer that draws nothing.
Without a Vulkan driver, add `--rendering-driver opengl3` (Compatibility renderer; no
screen-space reflections or SSAO, so frames look a little flatter).

## From Python

```bash
python -m flashmind.cli data --world godot --res 128     # record training data from Godot
python -m flashmind.cli all --world godot --preset a100 --res 128
FLASHMIND_GODOT=10.0.0.5:7777 python -m flashmind.cli all --world godot   # server elsewhere
```

```python
from flashmind.godot_env import GodotWorld
w = GodotWorld(seed=3, res=128)    # same interface as World3D
frame = w.step(1)                  # (128, 128, 3) uint8
w.pose(), w.collected, w.clone()
```

Each Python process opens one connection; each connection gets its own offscreen
renderer, so the recorder's worker processes render in parallel.

No Godot at hand? `python -m flashmind.godot_env --port 7777` serves `World3D` over the
same protocol, which is what the tests use (`tests/test_godot_client.py`).

## Protocol

One line of JSON per request, answered in order with one line of JSON, then the frame
as raw RGB8 bytes (`res × res × 3`, top row first).

```text
-> {"op": "step", "seed": 3, "res": 64, "pose": [142.5, 15.2, 12], "collected": [4, 9], "action": 1}
<- {"ok": true, "pose": [146.4, 14.4, 12], "collected": [4, 9], "n_gems": 40, "bytes": 12288}
<- <12288 bytes>
```

| op | needs | does |
|---|---|---|
| `hello` | | protocol version and engine |
| `reset` | `seed`, `res` | the world's start pose and crystals |
| `step` | + `pose`, `collected`, `action` | applies one action |
| `render` | + `pose`, `collected` | the frame at that state |
| `bye` | | closes the connection |

`"frame": false` skips the image. The server keeps no per-client state: the client sends
the whole state each time, which is what makes `clone()` free.

## Files

| File | What |
|---|---|
| `scripts/world_data.gd` | layout from the seed and the rules (the ground truth) |
| `scripts/world_scene.gd` | the look: terrain, lake, grass, pines, crystals, mountains |
| `scripts/renderer.gd` | camera, sun, sky, environment; offscreen frames on demand |
| `scripts/session.gd`, `server.gd` | the TCP server |
| `scripts/play.gd` | play mode with the debug HUD |
| `scripts/selftest.gd` | checks |
| `shaders/sky.gdshader` | sky gradient, sun and clouds |
| `docs/` | concept image, diagrams, `layouts.png` (`python scripts/draw_godot_docs.py`) |

Note: the Godot world has the same rules as `World3D` but its own layout generator, so
seed 3 in Godot is a different meadow from seed 3 in `World3D`. Compare models within
one backend.
