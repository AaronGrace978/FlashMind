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
        md("# FlashMind on Colab\n\n1. **Runtime → Change runtime type → T4 GPU** (or better).\n2. **Runtime → Run all.**\n\n"
           "That's it: the FlashMind code is packed inside this notebook, so no GitHub token is needed.\n\n"
           "`QUICK = True` checks the pipeline in a few minutes; `False` runs the real experiment (a few hours on a T4)."),
        code("QUICK = False\n"
             "import base64, io, os, tarfile\n"
             f"CODE = '{payload}'\n"
             "os.makedirs('/content/FlashMind', exist_ok=True)\n"
             "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/FlashMind', filter='data')\n"
             "%cd /content/FlashMind\n"
             "!pip install -q -e .[dev]\n"
             "!python -m pytest -q"),
        code("flag = '--quick' if QUICK else ''\n!python -m flashmind.cli all {flag}"),
        code("from IPython.display import Markdown, display\ndisplay(Markdown(open('runs/results.md').read()))"),
        md("## What the models imagine\n\nTop row: the real world. Below it: each model's dream from the same key presses. The GIF plays the whole walk."),
        code("from IPython.display import Image as Img\ndisplay(Img('runs/dreams.png'))\ndisplay(Img('runs/dreams.gif'))"),
    ]
    nb.metadata = {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    nbformat.write(nb, ROOT / "notebooks" / "flashmind_colab.ipynb")
    print(f"packed {len(payload):,} bytes of code")


if __name__ == "__main__":
    main()
