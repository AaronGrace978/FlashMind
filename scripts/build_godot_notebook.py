"""Build notebooks/flashmind_godot_colab.ipynb: Godot 4 worlds, recorded and trained inside Colab.

Run all does everything: installs Godot 4.3 and a virtual display, starts the Godot server
(Forward+ if Vulkan works, else the OpenGL Compatibility renderer), records the training data,
trains the models on the GPU, scores them, and saves everything to Google Drive.

Run after changing anything in flashmind/, tests/ or godot/:  python scripts/build_godot_notebook.py
"""
import base64
import io
import tarfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "main"
GODOT_VERSION = "4.3-stable"


def _skip(t):
    name = t.name
    if "__pycache__" in name or "/.godot" in name or name.startswith("godot/docs") or name.endswith(".import"):
        return None
    return t


def main():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in ("pyproject.toml", "flashmind", "tests", "godot"):
            tar.add(ROOT / path, arcname=path, filter=_skip)
    payload = base64.b64encode(buf.getvalue()).decode()
    nb = nbformat.v4.new_notebook()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# FlashMind on Colab: Godot 4 worlds\n\n"
           "**Runtime → Change runtime type → a GPU** (T4 is fine, A100 is faster), then **Runtime → Run all**. Nothing else to do: "
           "the settings adapt to the GPU and memory you get.\n\n"
           "What Run all does:\n"
           "1. installs Godot 4.3 and a virtual display, and starts the FlashMind Godot server "
           "(the Godot project is packed inside this notebook),\n"
           "2. records training worlds in Godot: low-poly pines, crystals, lakes, mountains, real shadows, "
           "the same rules and five actions as World3D,\n"
           "3. trains the models on the GPU: VAE → latent GRU → action-shuffled GRU (control experiment) → diffusion baseline,\n"
           "4. scores them on held-out Godot worlds and draws what each model imagines.\n\n"
           "Everything is saved to Google Drive (`MyDrive/FlashMind`). If Colab disconnects, **Run all** again: "
           "the recorded data is reused and training resumes from its last checkpoint.\n\n"
           "Colab has no screen, so Godot draws on a virtual one. Colab's GPU is kept for training, and Godot "
           "renders on the CPU. That makes recording the slow part, so the notebook measures its speed first and "
           "records as many worlds as fit in `RECORD_MINUTES`. If Godot cannot start, the notebook stops and prints "
           "Godot's errors (set `ALLOW_FALLBACK = True` to train on the built-in Python 3D world instead)."),
        code("# 'auto' picks for the GPU you get: A100 -> 128 px, long training; T4 and others -> 64 px, shorter\n"
             "RES = 'auto'            # or 64 / 128\n"
             "PRESET = 'auto'         # or 'quick' (minutes, checks it runs), 'full' (T4-sized) or 'a100'\n"
             "TRAIN_WORLDS = 1500     # at most this many training worlds (96 steps each) ...\n"
             "RECORD_MINUTES = 'auto' # ... and at most this long recording them (auto: 75 on A100, 45 otherwise)\n"
             "VAL_WORLDS = 64         # held-out worlds for scoring\n"
             "FULL_GATES = True       # also run the probe gates (control, position, round trips) against Godot\n"
             "ALLOW_FALLBACK = False  # if Godot cannot start: False stops with the error, True trains on the Python 3D world"),
        code("import base64, io, os, tarfile\n"
             f"CODE = '{payload}'\n"
             "os.makedirs('/content/FlashMind', exist_ok=True)\n"
             "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/FlashMind', filter='data')\n"
             "%cd /content/FlashMind\n"
             "!pip install -q -e .[dev]\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
             "!python -m pytest -q"),
        code("import torch\n"
             "gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else 'none'\n"
             "big = 'A100' in gpu or 'H100' in gpu or 'L4' in gpu\n"
             "if RES == 'auto': RES = 128 if big else 64\n"
             "if PRESET == 'auto': PRESET = 'a100' if 'A100' in gpu or 'H100' in gpu else 'full'\n"
             "if RECORD_MINUTES == 'auto': RECORD_MINUTES = 75 if big else 45\n"
             "RAM = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')\n"
             "MAX_WORLDS = int(0.3 * RAM / (97 * RES * RES * 3))     # keep the dataset to ~30% of RAM\n"
             "TRAIN_WORLDS = min(TRAIN_WORLDS, MAX_WORLDS)\n"
             "if gpu == 'none':\n"
             "    print('No GPU! Runtime -> Change runtime type -> T4 GPU, then Run all again.')\n"
             "print(f'GPU: {gpu} · RAM: {RAM / 1e9:.0f} GB -> RES {RES}, PRESET {PRESET}, '\n"
             "      f'up to {TRAIN_WORLDS} training worlds, up to {RECORD_MINUTES} min recording')"),
        md("## Install Godot and start the server"),
        code("%%bash\n"
             "set -e\n"
             "apt-get -qq update > /dev/null\n"
             "DEBIAN_FRONTEND=noninteractive apt-get -qq install -y xvfb libgl1-mesa-dri mesa-vulkan-drivers libvulkan1 "
             "libxcursor1 libxinerama1 libxrandr2 libxi6 > /dev/null\n"
             "if [ ! -x /content/godot/godot ]; then\n"
             f"  wget -q https://github.com/godotengine/godot/releases/download/{GODOT_VERSION}/Godot_v{GODOT_VERSION}_linux.x86_64.zip -O /tmp/godot.zip\n"
             "  mkdir -p /content/godot && unzip -oq /tmp/godot.zip -d /content/godot\n"
             f"  mv /content/godot/Godot_v{GODOT_VERSION}_linux.x86_64 /content/godot/godot && chmod +x /content/godot/godot\n"
             "fi\n"
             "/content/godot/godot --version\n"
             "# first open: let Godot index the project (scripts, shader)\n"
             "timeout 300 /content/godot/godot --headless --path /content/FlashMind/godot --editor --quit > /content/godot_import.log 2>&1 || true\n"
             "echo 'Godot installed'"),
        code("import os, signal, subprocess, time\n"
             "import numpy as np\n"
             "from PIL import Image\n"
             "from IPython.display import Image as Img, Markdown, display\n"
             "from flashmind.godot_env import GodotClient, GodotWorld\n"
             "GODOT, PROJECT, ADDR = '/content/godot/godot', '/content/FlashMind/godot', '127.0.0.1:7777'\n"
             "os.environ['FLASHMIND_GODOT'] = ADDR\n"
             "RENDERERS = {'Forward+ (Vulkan)': [],\n"
             "             'Compatibility (OpenGL)': ['--rendering-method', 'gl_compatibility', '--rendering-driver', 'opengl3']}\n"
             "\n"
             "def stop_godot():\n"
             "    global godot_proc\n"
             "    if globals().get('godot_proc') and godot_proc.poll() is None:\n"
             "        os.killpg(godot_proc.pid, signal.SIGTERM)\n"
             "        godot_proc.wait(20)\n"
             "    godot_proc = None\n"
             "\n"
             "def start_godot(name):\n"
             "    global godot_proc\n"
             "    stop_godot()\n"
             "    log = f'/content/godot_server_{name.split()[0]}.log'\n"
             "    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x720x24', GODOT, '--path', PROJECT, *RENDERERS[name],\n"
             "           '--', '--server', '--port', '7777']\n"
             "    godot_proc = subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
             "    for _ in range(180):\n"
             "        time.sleep(1)\n"
             "        if 'listening' in open(log).read() or godot_proc.poll() is not None:\n"
             "            break\n"
             "    if 'listening' not in open(log).read():\n"
             "        return None, open(log).read()[-3000:]\n"
             "    try:\n"
             "        c = GodotClient(ADDR, timeout=180)\n"
             "        w = GodotWorld(2_000_000, res=128, client=c)\n"
             "        a, b = w.render(), w.render()\n"
             "        c.close()\n"
             "    except Exception as e:\n"
             "        return None, f'{e}\\n' + open(log).read()[-3000:]\n"
             "    if a.std() < 4:\n"
             "        return None, 'Godot drew a blank frame\\n' + open(log).read()[-2000:]\n"
             "    if not np.array_equal(a, b):\n"
             "        print('note: the same pose gave slightly different frames on this renderer')\n"
             "    return a, ''\n"
             "\n"
             "WORLD, RENDERER = '3d', None\n"
             "for name in RENDERERS:\n"
             "    print(f'starting Godot with {name} ...', flush=True)\n"
             "    frame, err = start_godot(name)\n"
             "    if frame is not None:\n"
             "        WORLD, RENDERER = 'godot', name\n"
             "        break\n"
             "    print(f'{name} did not work:\\n{err}\\n')\n"
             "if WORLD == 'godot':\n"
             "    print(f'Godot is serving frames with the {RENDERER} renderer')\n"
             "    Image.fromarray(np.kron(frame, np.ones((3, 3, 1), np.uint8))).save('/content/first_frame.png')\n"
             "    display(Img('/content/first_frame.png'))\n"
             "elif ALLOW_FALLBACK:\n"
             "    stop_godot()\n"
             "    display(Markdown('## ⚠️ Godot could not start: continuing with the built-in Python 3D world\\n'\n"
             "                     '(ball-shaped trees, simpler look). The errors are printed above.'))\n"
             "else:\n"
             "    stop_godot()\n"
             "    raise RuntimeError('Godot could not start, so the run stops here instead of training on the wrong world. '\n"
             "                       'Copy the error text printed above and send it over. '\n"
             "                       '(Set ALLOW_FALLBACK = True in the settings cell to train on the Python 3D world instead.)')"),
        md("## A walk through a held-out world\n\nRendered by the engine, before any training."),
        code("from flashmind.viz import world_tour\n"
             "from pathlib import Path\n"
             "gif, png = world_tour(Path('/content/tour'), world=WORLD, res=128, seeds=(2_000_000,), steps=60)\n"
             "display(Img(str(png)))\ndisplay(Img(str(gif)))"),
        md("## Record the training data\n\nMeasures recording speed first, then records as many worlds as fit. "
           "Recorded data is kept in Drive and reused on the next Run all."),
        code("import shutil\n"
             "from google.colab import drive\n"
             "from flashmind.data import record\n"
             "drive.mount('/content/drive')\n"
             "BASE = '/content/drive/MyDrive/FlashMind'\n"
             "STEPS = 96\n"
             "if WORLD == 'godot':\n"
             "    t0 = time.time()\n"
             "    record(range(5_000_000, 5_000_008), 12, world=WORLD, res=RES, workers=8)\n"
             "    fps = 8 * 13 / (time.time() - t0)\n"
             "    fit = int(RECORD_MINUTES * 60 * fps / (STEPS + 1)) - VAL_WORLDS\n"
             "    n_train = max(64, min(TRAIN_WORLDS, fit))\n"
             "    print(f'Godot records {fps:.1f} frames/s -> {n_train} training worlds '\n"
             "          f'(about {(n_train + VAL_WORLDS) * (STEPS + 1) / fps / 60:.0f} min)')\n"
             "else:\n"
             "    n_train = TRAIN_WORLDS\n"
             "TAG = f'{WORLD}_{RES}_v3' if WORLD == 'godot' else f'{WORLD}_{RES}'   # v3: true colours, clear of branches\n"
             "DATA, SAVED = f'/content/data/{TAG}', f'{BASE}/datasets/{TAG}'\n"
             "RUNS = f'{BASE}/runs/{TAG}_{PRESET}'\n"
             "os.makedirs(DATA, exist_ok=True); os.makedirs(RUNS, exist_ok=True)\n"
             "if os.path.exists(f'{SAVED}/train.npz') and os.path.exists(f'{SAVED}/val.npz'):\n"
             "    print('reusing the dataset saved in Drive:', SAVED)\n"
             "    for f in ('train.npz', 'val.npz'):\n"
             "        if not os.path.exists(f'{DATA}/{f}'):\n"
             "            shutil.copy(f'{SAVED}/{f}', f'{DATA}/{f}')\n"
             "else:\n"
             "    !python -m flashmind.cli data --world {WORLD} --preset {PRESET} --res {RES} --data {DATA} --runs {RUNS} --train-worlds {n_train} --val-worlds {VAL_WORLDS}\n"
             "    os.makedirs(SAVED, exist_ok=True)\n"
             "    for f in ('train.npz', 'val.npz'):\n"
             "        shutil.copy(f'{DATA}/{f}', f'{SAVED}/{f}')\n"
             "    print('dataset saved to Drive:', SAVED)\n"
             "with np.load(f'{DATA}/val.npz') as f:\n"
             "    frames = f['frames']\n"
             "up = max(1, 128 // RES)\n"
             "rows = [np.concatenate([np.kron(frames[e, t], np.ones((up, up, 1), np.uint8)) for t in range(0, 48, 6)], 1)\n"
             "        for e in range(3)]\n"
             "Image.fromarray(np.concatenate(rows, 0)).save('/content/samples.png')\n"
             "print('held-out episodes, every 6th frame:')\n"
             "display(Img('/content/samples.png'))\n"
             "print('data ->', DATA)\nprint('runs ->', RUNS)"),
        md("## Train\n\nEach stage resumes from its last checkpoint after a disconnect."),
        code("ARGS = f'--world {WORLD} --preset {PRESET} --res {RES} --data {DATA} --runs {RUNS} --test-worlds {VAL_WORLDS}'\n"
             "for stage, ckpt in (('train-vae', 'vae.pt'), ('train-core', 'core.pt'),\n"
             "                    ('train-core-shuffled', 'core_shuffled.pt'), ('train-diffusion', 'diffusion.pt')):\n"
             "    if os.path.exists(f'{RUNS}/{ckpt}'):                      # finished (a running stage keeps a .partial)\n"
             "        print(f'skip {stage}: {ckpt} exists'); continue\n"
             "    !python -m flashmind.cli {stage} {ARGS}"),
        md("## Scores on held-out worlds\n\n"
           "* **PSNR @k**: how close the dream is to the real recording after k steps (higher is better).\n"
           "* **Action gap**: how much worse the dream gets when fed another episode's key presses. "
           "Above zero means the model follows the controls; `latent-gru-shuffled` and `copy-last` should sit near zero."),
        code("!python -m flashmind.cli evaluate-recorded {ARGS}\n"
             "display(Markdown(open(f'{RUNS}/results_recorded.md').read()))\n"
             "display(Img(f'{RUNS}/dreams_recorded.png'))\ndisplay(Img(f'{RUNS}/dreams_recorded.gif'))"),
        md("## The full gates\n\nThe probe re-renders every pose the camera could be at and asks which one each dream "
           "matches: control (does the right action win?), position after 1 to 64 steps, round trips and look-backs. "
           "This asks Godot for many frames, so it uses 16 held-out worlds."),
        code("if FULL_GATES:\n"
             "    if WORLD == 'godot' and (not globals().get('godot_proc') or godot_proc.poll() is not None):\n"
             "        start_godot(RENDERER)\n"
             "    !python -m flashmind.cli evaluate --world {WORLD} --preset {PRESET} --res {RES} --data {DATA} --runs {RUNS} --test-worlds 16\n"
             "    !python -m flashmind.cli visualize --world {WORLD} --preset {PRESET} --res {RES} --data {DATA} --runs {RUNS}\n"
             "    display(Markdown(open(f'{RUNS}/results.md').read()))\n"
             "    display(Img(f'{RUNS}/dreams.png'))\n"
             "    display(Img(f'{RUNS}/dreams.gif'))"),
    ]
    nb.metadata = {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    out = ROOT / "notebooks" / "flashmind_godot_colab.ipynb"
    nbformat.write(nb, out)
    print(f"wrote {out.relative_to(ROOT)}: packed {len(payload):,} bytes of code")


if __name__ == "__main__":
    main()
