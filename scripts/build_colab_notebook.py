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
        for path in ("pyproject.toml", "flashmind", "tests"):
            tar.add(ROOT / path, arcname=path, filter=lambda t: None if "__pycache__" in t.name else t)
    payload = base64.b64encode(buf.getvalue()).decode()
    nb = nbformat.v4.new_notebook()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# FlashMind on Colab: 3D worlds\n\n"
           "1. **Runtime → Change runtime type → A100 GPU, High-RAM on** (a T4 works too, slower).\n"
           "2. Pick the settings in the next cell, then **Runtime → Run all**.\n\n"
           "The code is packed inside this notebook, so no GitHub token is needed.\n\n"
           "* `WORLD = '3d'`: first-person 3D world: ray-traced sun shadows, lit trees, lakes, gems, sky and mountains.\n"
           "  `'2d'` is the original top-down world.\n"
           "* `PRESET`: `'quick'` checks everything runs (minutes); `'a100'` is the real experiment "
           "(4,000 worlds, bf16); `'full'` is the smaller T4-sized run.\n"
           "* `RES`: `64` or `128` (3D only). 128 shows four times the detail and costs roughly four times as much.\n"
           "* `SAVE_TO_DRIVE`: keeps checkpoints and results in Google Drive (the training data is rebuilt locally). "
           "If Colab disconnects, **Run all** again: finished stages are skipped and training resumes from its last checkpoint. "
           "When Google asks for permission, tick **every** box. If Drive won't mount, the notebook carries on without it "
           "and offers the results as a download at the end."),
        code("WORLD = '3d'          # '3d' or '2d'\n"
             "PRESET = 'a100'       # 'quick', 'full' or 'a100'\n"
             "RES = 64              # 64 or 128 (128: 3D only)\n"
             "SAVE_TO_DRIVE = True"),
        code("import base64, io, os, tarfile\n"
             f"CODE = '{payload}'\n"
             "os.makedirs('/content/FlashMind', exist_ok=True)\n"
             "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/FlashMind', filter='data')\n"
             "%cd /content/FlashMind\n"
             "!pip install -q -e .[dev]\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
             "!python -m pytest -q"),
        code("ROOT = '/content'\n"
             "if SAVE_TO_DRIVE:\n"
             "    # Drive never stops the run: if it won't mount, everything is kept on this machine instead\n"
             "    try:\n"
             "        if not os.path.ismount('/content/drive'):     # already mounted from the sidebar? use it\n"
             "            from google.colab import drive\n"
             "            drive.mount('/content/drive')\n"
             "        ROOT = '/content/drive/MyDrive/FlashMind'\n"
             "    except Exception as e:\n"
             "        print(f'Google Drive did not mount ({e}).\\n'\n"
             "              'Carrying on WITHOUT Drive: results are kept on this Colab machine and offered as a download at the end.\\n'\n"
             "              'If Colab disconnects before then, progress is lost. To use Drive next time: click the folder icon on the left,\\n'\n"
             "              'then the Drive icon, allow every permission, and run all again.')\n"
             "TAG = f'{WORLD}_{RES}_{PRESET}'\n"
             "# data stays on the Colab disk (it is rebuilt in minutes and can reach ~19 GB at 128 px);\n"
             "# checkpoints and results go to Drive\n"
             "DATA, RUNS = f'/content/data/{TAG}', f'{ROOT}/runs/{TAG}'\n"
             "os.makedirs(RUNS, exist_ok=True)\n"
             "print('data ->', DATA)\nprint('runs ->', RUNS)"),
        md("## A walk through the world (before any training)\n\nHeld-out worlds the models never see, rendered by the simulator itself."),
        code("from pathlib import Path\n"
             "from IPython.display import Image as Img, Markdown, display\n"
             "from flashmind.viz import world_tour\n"
             "gif, png = world_tour(Path(RUNS), world=WORLD, res=128 if WORLD == '3d' else 64)\n"
             "display(Img(str(png)))\ndisplay(Img(str(gif)))"),
        md("## Train and evaluate\n\nData → VAE → latent GRU → action-shuffled GRU (control experiment) → diffusion → gates → pictures."),
        code("!python -m flashmind.cli all --world {WORLD} --preset {PRESET} --res {RES} --data {DATA} --runs {RUNS}"),
        md("## Results\n\nScored on held-out worlds. `latent-gru-shuffled` was trained with scrambled actions: "
           "a model that really follows the controls must beat it on Control, Walls and the round trips."),
        code("display(Markdown(open(f'{RUNS}/results.md').read()))"),
        md("## What the models imagine\n\nTop row: the real world. Below it: each model's dream from the same key presses."),
        code("display(Img(f'{RUNS}/dreams.png'))\ndisplay(Img(f'{RUNS}/dreams.gif'))"),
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
