"""Rebuild notebooks/flashmind_colab.ipynb with the current code packed inside it.

Run after changing anything in flashmind/ or tests/:  python scripts/build_colab_notebook.py
"""
import base64
import io
import tarfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in ("pyproject.toml", "flashmind", "tests", "web"):
            tar.add(ROOT / path, arcname=path, filter=lambda t: None if "__pycache__" in t.name else t)
    payload = base64.b64encode(buf.getvalue()).decode()
    nb = nbformat.v4.new_notebook()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# FlashMind on Colab: train on the WebGL worlds\n\n"
           "1. **Runtime → Change runtime type → A100 GPU, High-RAM on.**\n"
           "2. Pick the settings in the next cell, then **Runtime → Run all**.\n\n"
           "The models learn from **FlashMind Worlds**, the same WebGL2 engine as `web/world.html`: "
           "eight biomes (jungle, desert, neon city, snow, volcano, autumn, alien, island), drawn by headless Chrome "
           "in the look you choose. The code is packed inside this notebook, so no GitHub token is needed.\n\n"
           "* `LOOK`: `'hd'` (grass, soft shadows, bloom), `'paper'`, `'comic'`, `'cel'` or `'lowpoly'`.\n"
           "* `BIOMES`: `'all'`, or a list such as `'jungle,snow,city'`.\n"
           "* `PRESET`: `'quick'` checks everything runs (minutes); `'full'` is the real run (2,000 worlds, ~6 h on an A100); "
           "`'a100'` is bigger (4,000 worlds, longer).\n"
           "* `RES`: `64` or `128` (128 costs about four times as much).\n"
           "* `SAVE_TO_DRIVE`: keeps the data, checkpoints and results in Google Drive. If Colab disconnects, "
           "**Run all** again: finished stages are skipped and training resumes from its last checkpoint. "
           "When Google asks for permission, tick **every** box. If Drive won't mount, the notebook carries on without it "
           "and offers the results as a download at the end.\n\n"
           "Worlds are drawn on the GPU when it works. Every chunk of data is checked as it is saved: if the GPU "
           "draws blank (black) frames, that chunk is redrawn on the CPU and the run carries on there. If data saved "
           "by an earlier run is blank, the run stops and says which folder to delete.\n\n"
           "*`WORLD = '3d'` or `'2d'` still trains on the older numpy worlds.*"),
        code("WORLD = 'webgl'       # 'webgl' (the beautiful worlds), or '3d' / '2d' (older numpy worlds)\n"
             "LOOK = 'hd'           # 'hd', 'paper', 'comic', 'cel' or 'lowpoly'   (webgl only)\n"
             "BIOMES = 'all'        # 'all' or e.g. 'jungle,snow,city'          (webgl only)\n"
             "PRESET = 'full'       # 'quick', 'full' or 'a100'\n"
             "RES = 64              # 64 or 128\n"
             "SAVE_TO_DRIVE = True"),
        code("import os\nROOT = '/content'\n"
             "if SAVE_TO_DRIVE:\n"
             "    # Drive never stops the run: if it won't mount, everything is kept on this machine instead\n"
             "    # a Google sign-in popup appears now: pick your account, click Continue, tick EVERY box, then Continue\n"
             "    from google.colab import drive\n"
             "    for attempt in (1, 2, 3):\n"
             "        try:\n"
             "            if not os.path.ismount('/content/drive'):\n"
             "                drive.mount('/content/drive', force_remount=attempt > 1)\n"
             "            ROOT = '/content/drive/MyDrive/FlashMind'\n"
             "            print('Google Drive mounted: progress is saved if Colab disconnects')\n"
             "            break\n"
             "        except Exception as e:\n"
             "            err = e\n"
             "            print(f'Drive attempt {attempt} failed ({e}). Allow pop-ups for colab.research.google.com, '\n"
             "                  'use the same Google account as Colab, and tick every permission box.')\n"
             "    else:\n"
             "        e = err\n"
             "        print(f'Google Drive did not mount ({e}).\\n'\n"
             "              'Carrying on WITHOUT Drive: results are kept on this Colab machine and offered as a download at the end.\\n'\n"
             "              'If Colab disconnects before then, progress is lost. To use Drive next time: click the folder icon on the left,\\n'\n"
             "              'then the Drive icon, allow every permission, and run all again.')\n"
             "WEB = WORLD == 'webgl'\n"
             "TAG = f\"webgl_{LOOK}_{BIOMES.replace(',', '-')}_{RES}_{PRESET}\" if WEB else f'{WORLD}_{RES}_{PRESET}'\n"
             "FLAGS = f'--world {WORLD}' + (f' --look {LOOK} --biomes {BIOMES}' if WEB else '')\n"
             "# webgl data takes a while to render, so it is kept on Drive too; numpy data is rebuilt locally in minutes\n"
             "DATA = f'{ROOT}/data/{TAG}' if WEB else f'/content/data/{TAG}'\n"
             "RUNS = f'{ROOT}/runs/{TAG}'\n"
             "os.makedirs(RUNS, exist_ok=True)\n"
             "print('data ->', DATA)\nprint('runs ->', RUNS)"),
        code("import base64, io, os, tarfile\n"
             f"CODE = '{payload}'\n"
             "os.makedirs('/content/FlashMind', exist_ok=True)\n"
             "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/FlashMind', filter='data')\n"
             "%cd /content/FlashMind\n"
             "!pip install -q -e .[dev] playwright\n"
             "!python -m playwright install --with-deps chromium > /dev/null 2>&1 && echo 'headless Chrome ready'\n"
             "!apt-get install -y -qq libvulkan1 libegl1 > /dev/null 2>&1   # lets Chrome reach the GPU\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
             "!python -m pytest -q --ignore=tests/test_webworld.py\n"
             "# headless Chrome check: draws on the GPU when it really works there, else on the CPU; reports the speed\n"
             "!timeout 600 python -m flashmind.webworld || echo 'CHROME CHECK FAILED: paste this output to Claude'"),
        md("## A walk through the worlds (before any training)\n\nHeld-out worlds the models never see, one per biome."),
        code("from IPython.display import Image as Img, Markdown, display\n"
             "!python -m flashmind.cli tour {FLAGS} --res {RES} --runs {RUNS}\n"
             "display(Img(f'{RUNS}/tour.png'))\ndisplay(Img(f'{RUNS}/tour.gif'))"),
        md("## Train and evaluate\n\nRender the data → VAE → latent GRU → action-shuffled GRU (control experiment) → diffusion → gates → pictures."),
        code("!python -m flashmind.cli all {FLAGS} --preset {PRESET} --res {RES} --data {DATA} --runs {RUNS}"),
        md("## Results\n\nScored on held-out worlds. `latent-gru-shuffled` was trained with scrambled actions: "
           "a model that really follows the controls must beat it on Control, Walls and the round trips."),
        code("display(Markdown(open(f'{RUNS}/results.md').read()))"),
        md("## What the models imagine\n\nTop row: the real world. Below it: each model's dream from the same key presses."),
        code("display(Img(f'{RUNS}/dreams.png'))\ndisplay(Img(f'{RUNS}/dreams.gif'))"),
        md("## Play inside the dream\n\n"
           "Press the buttons to walk a world the models never saw. The first panel is the real world; "
           "the others are what each model imagines after the same keys. Try **turn around** twice: "
           "does the starting view come back?\n\n"
           "**To play without training again:** set `PRESET` to a run you already finished (for example `'a100'`), "
           "run the first three code cells (settings, Drive, code), then skip straight to this cell. "
           "Any GPU works, and even the CPU is fine for the GRU."),
        code("try:\n"
             "    from google.colab import output\n"
             "    output.enable_custom_widget_manager()\n"
             "except ImportError:\n"
             "    pass\n"
             "from flashmind.play import play\n"
             "game = play(RUNS, 'webgl:' + LOOK + ':' + BIOMES if WEB else WORLD, res=RES)"),
        md("## Keep the results\n\nZips the checkpoints and results. Without Drive, the zip is downloaded to your computer."),
        code("import shutil\n"
             "zip_path = shutil.make_archive(f'/content/flashmind_{TAG}', 'zip', RUNS)\n"
             "print('saved', zip_path)\n"
             "if not RUNS.startswith('/content/drive'):\n"
             "    from google.colab import files\n"
             "    files.download(zip_path)"),
    ]
    nb.metadata = {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    nbformat.write(nb, ROOT / "notebooks" / "flashmind_colab.ipynb")
    print(f"packed {len(payload):,} bytes of code")


if __name__ == "__main__":
    main()
