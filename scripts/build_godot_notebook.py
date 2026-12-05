"""Build notebooks/flashmind_godot_colab.ipynb: train FlashMind on frames recorded in Godot 4.

Godot needs a real GPU renderer and a display, which Colab does not have, so the work is split:
record on your own machine (Godot running), train on a Colab A100 from Google Drive.

Run after changing anything in flashmind/ or tests/:  python scripts/build_godot_notebook.py
"""
import base64
import io
import tarfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "claude/godot4-backend"


def main():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in ("pyproject.toml", "flashmind", "tests"):
            tar.add(ROOT / path, arcname=path, filter=lambda t: None if "__pycache__" in t.name else t)
    payload = base64.b64encode(buf.getvalue()).decode()
    nb = nbformat.v4.new_notebook()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# FlashMind on Colab: Godot 4 worlds\n\n"
           f"Trains the FlashMind world models on frames rendered by the **Godot 4 backend** (branch `{BRANCH}`): "
           "low-poly pines, crystals, reflecting lakes, real-time shadows, with the same rules and five actions as World3D.\n\n"
           "**Two places, one dataset.** Godot needs a GPU with a display, which Colab doesn't have, so:\n\n"
           "1. **Record on your machine** (Godot 4.3+ installed):\n"
           "   ```bash\n"
           f"   git clone -b {BRANCH} https://github.com/AaronGrace978/FlashMind && cd FlashMind\n"
           "   pip install -e .\n"
           "   godot --path godot -- --selftest                 # rules + deterministic rendering\n"
           "   scripts/godot_server.sh 7777 &                   # or: godot --path godot -- --server --port 7777\n"
           "   python -m flashmind.cli data --world godot --preset a100 --res 128 --data godot_128\n"
           "   ```\n"
           "   That writes `godot_128/train.npz` and `godot_128/val.npz` (val = held-out worlds).\n"
           "2. **Upload** the `godot_128` folder to Google Drive as `MyDrive/FlashMind/datasets/godot_128`.\n"
           "3. Here: **Runtime → Change runtime type → A100 GPU, High-RAM**, check the settings below, **Runtime → Run all**.\n\n"
           "Checkpoints and results are saved to Drive; if Colab disconnects, Run all again and training resumes.\n\n"
           "The full probe gates (control, position, round trips, look-back) re-create worlds, so they run where Godot runs: "
           "`python -m flashmind.cli evaluate --world godot --runs <runs folder>`. Here you get the engine-free scores: "
           "frame error vs the recording, how much the models use the actions, and cost."),
        code("DATASET = '/content/drive/MyDrive/FlashMind/datasets/godot_128'   # folder with train.npz and val.npz\n"
             "PRESET = 'a100'       # training length: 'quick' (minutes, checks it runs), 'full' (T4) or 'a100'\n"
             "COPY_TO_LOCAL = True  # copy the dataset to the Colab disk first (much faster reads than Drive)"),
        code("import base64, io, os, tarfile\n"
             f"CODE = '{payload}'\n"
             "os.makedirs('/content/FlashMind', exist_ok=True)\n"
             "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/FlashMind', filter='data')\n"
             "%cd /content/FlashMind\n"
             "!pip install -q -e .[dev]\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
             "!python -m pytest -q"),
        code("import shutil\n"
             "from google.colab import drive\n"
             "drive.mount('/content/drive')\n"
             "assert os.path.exists(f'{DATASET}/train.npz'), f'no train.npz in {DATASET}: record it with Godot and upload it first (see the top)'\n"
             "DATA = DATASET\n"
             "if COPY_TO_LOCAL:\n"
             "    DATA = '/content/data/' + os.path.basename(DATASET.rstrip('/'))\n"
             "    os.makedirs(DATA, exist_ok=True)\n"
             "    for f in ('train.npz', 'val.npz', 'test.npz'):\n"
             "        if os.path.exists(f'{DATASET}/{f}') and not os.path.exists(f'{DATA}/{f}'):\n"
             "            print('copying', f, '...', flush=True)\n"
             "            shutil.copy(f'{DATASET}/{f}', f'{DATA}/{f}')\n"
             "RUNS = f\"/content/drive/MyDrive/FlashMind/runs/{os.path.basename(DATASET.rstrip('/'))}_{PRESET}\"\n"
             "os.makedirs(RUNS, exist_ok=True)\n"
             "print('data ->', DATA)\nprint('runs ->', RUNS)"),
        md("## The recorded data\n\nA few held-out Godot episodes, frame by frame, before any training."),
        code("import numpy as np\n"
             "from PIL import Image\n"
             "from IPython.display import Image as Img, Markdown, display\n"
             "with np.load(f'{DATA}/val.npz') as f:\n"
             "    frames, actions = f['frames'], f['actions']\n"
             "    world = str(f['world']) if 'world' in f.files else '?'\n"
             "E, T, R = frames.shape[0], frames.shape[1] - 1, frames.shape[2]\n"
             "with np.load(f'{DATA}/train.npz', mmap_mode='r') as f:\n"
             "    n_train = f['actions'].shape[0]\n"
             "print(f'world: {world} · {R}x{R} px · train: {n_train} episodes · val: {E} episodes · {T} steps each')\n"
             "print('actions (stay, fwd, back, left, right):', np.bincount(actions.ravel(), minlength=5))\n"
             "scale = max(1, 128 // R)\n"
             "rows = [np.concatenate([np.kron(frames[e, t], np.ones((scale, scale, 1), np.uint8)) for t in range(0, min(T, 48), 6)], 1)\n"
             "        for e in range(min(3, E))]\n"
             "Image.fromarray(np.concatenate(rows, 0)).save('/content/samples.png')\n"
             "display(Img('/content/samples.png'))"),
        md("## Train\n\nVAE → latent GRU → action-shuffled GRU (the control experiment) → diffusion baseline. "
           "Each stage resumes from its last checkpoint after a disconnect."),
        code("ARGS = f'--world godot --preset {PRESET} --data {DATA} --runs {RUNS}'\n"
             "for stage, ckpt in (('train-vae', 'vae.pt'), ('train-core', 'core.pt'),\n"
             "                    ('train-core-shuffled', 'core_shuffled.pt'), ('train-diffusion', 'diffusion.pt')):\n"
             "    if os.path.exists(f'{RUNS}/{ckpt}'):                      # finished (a running stage keeps a .partial)\n"
             "        print(f'skip {stage}: {ckpt} exists'); continue\n"
             "    !python -m flashmind.cli {stage} {ARGS}"),
        md("## Scores on held-out worlds (from the recordings)\n\n"
           "* **PSNR @k**: how close the dream is to the real recording after k steps (higher is better).\n"
           "* **Action gap**: how much worse the dream gets when fed another episode's key presses. "
           "Above zero means the model follows the controls; `latent-gru-shuffled` and `copy-last` should sit near zero."),
        code("!python -m flashmind.cli evaluate-recorded {ARGS}\n"
             "display(Markdown(open(f'{RUNS}/results_recorded.md').read()))"),
        md("## What the models imagine\n\nTop row: the Godot recording. Below: each model's dream from the same key presses."),
        code("display(Img(f'{RUNS}/dreams_recorded.png'))\ndisplay(Img(f'{RUNS}/dreams_recorded.gif'))"),
    ]
    nb.metadata = {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    out = ROOT / "notebooks" / "flashmind_godot_colab.ipynb"
    nbformat.write(nb, out)
    print(f"wrote {out.relative_to(ROOT)}: packed {len(payload):,} bytes of code")


if __name__ == "__main__":
    main()
