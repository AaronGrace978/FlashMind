"""The Colab notebooks carry the code packed inside: it must match the repo, or Colab runs stale code."""
import base64
import io
import json
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["flashmind_colab.ipynb", "flashmind_godot_colab.ipynb"])
def test_packed_code_matches_the_repo(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if "CODE = '" in "".join(c["source"]))
    packed = tarfile.open(fileobj=io.BytesIO(base64.b64decode(src.split("CODE = '")[1].split("'")[0])))
    checked = 0
    for m in packed.getmembers():
        if m.isfile() and m.name.endswith(".py") and "flashmind/" in m.name:
            rel = m.name[m.name.index("flashmind/"):]
            assert packed.extractfile(m).read() == (ROOT / rel).read_bytes(), (
                f"{name} packs an old {rel}: run python scripts/build_colab_notebook.py "
                "and scripts/build_godot_notebook.py")
            checked += 1
    assert checked > 5
