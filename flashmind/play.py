"""Play inside the trained world models.

Press a key and every model dreams its next frame, shown next to the real world after the same key.
In a notebook (Colab), `play(runs, world)` shows buttons; elsewhere use `Session` directly:

    s = Session(runs, "webgl:hd:all")
    s.press("forward"); s.picture().save("now.png")
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import TEST_SEED0, make_world, to_tensor, to_uint8
from .sim import StickyPolicy

CTX = 4                                   # the models were trained to start from 4 real frames
KEYS = {"forward": 1, "back": 2, "turn left": 3, "turn right": 4, "stay": 0}
PLAY_SEED0 = TEST_SEED0 + 500_000         # held-out worlds the models never trained on
SIZE = 256                                # each panel is drawn at this size


class Session:
    """One world, the real version and each model's dream of it, driven by the same key presses."""

    def __init__(self, runs: Path, world: str, res: int = 64, models=None, device=None, seed: int | None = None):
        from .cli import load_models
        self.kind, self.res = world, res
        # The WebGL worlds drive headless Chrome through Playwright's sync API, which refuses to run inside
        # a notebook's event loop. Every world call goes through one worker thread that has no loop.
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="flashmind-world")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        every = load_models(Path(runs), self.device)
        wanted = models if models is not None else [m.name for m in every if m.name != "copy-last"]
        self.models = [m for m in every if m.name in wanted]
        if not self.models:
            raise FileNotFoundError(f"no trained models in {runs} (looked for {wanted})")
        self.reset(seed)

    def _w(self, fn, *args):
        return self._pool.submit(fn, *args).result()

    def reset(self, seed: int | None = None) -> None:
        """Start a fresh held-out world; every model is warmed up on its first real frames."""
        self.seed = PLAY_SEED0 if seed is None else int(seed)
        self.world = self._w(make_world, self.kind, self.seed, self.res)
        policy = StickyPolicy(np.random.default_rng(self.seed))
        frames, acts = [self._w(self.world.render)], []
        for _ in range(CTX - 1):
            acts.append(policy())
            frames.append(self._w(self.world.step, acts[-1]))
        ctx = to_tensor(np.stack(frames)[None], self.device)
        ctx_acts = torch.tensor([acts], device=self.device)
        for m in self.models:
            m.start(ctx, ctx_acts)
        self.real = frames[-1]
        self.dreams = {m.name: frames[-1] for m in self.models}
        self.steps = 0

    def next_world(self) -> None:
        self.reset(self.seed + 1)

    @torch.no_grad()
    def press(self, key) -> None:
        a = KEYS[key] if isinstance(key, str) else int(key)
        self.real = self._w(self.world.step, a)
        act = torch.tensor([a], device=self.device)
        for m in self.models:
            self.dreams[m.name] = to_uint8(m.step(act))[0]
        self.steps += 1

    def picture(self) -> Image.Image:
        panels = [("real world", self.real)] + list(self.dreams.items())
        pad, top = 8, 26
        out = Image.new("RGB", (len(panels) * (SIZE + pad) + pad, SIZE + top + pad), "white")
        draw = ImageDraw.Draw(out)
        for i, (label, frame) in enumerate(panels):
            x = pad + i * (SIZE + pad)
            out.paste(Image.fromarray(frame).resize((SIZE, SIZE), Image.NEAREST), (x, top))
            draw.text((x, 7), label, fill="black")
        return out


def play(runs, world: str, res: int = 64, models=None, seed: int | None = None):
    """Buttons for a notebook: forward, back, turn, stay, new world, restart."""
    import ipywidgets as w
    from IPython.display import display

    s = Session(runs, world, res, models=models, seed=seed)
    screen = w.Image(format="png")
    status = w.HTML()

    def show():
        buf = io.BytesIO()
        s.picture().save(buf, "PNG")
        screen.value = buf.getvalue()
        status.value = (f"<b>world {s.seed - PLAY_SEED0 + 1}</b> · {s.steps} steps since the start · "
                        "the first picture is the real world; the rest are each model's dream after the same keys")

    def button(label, on_click, style=""):
        b = w.Button(description=label, button_style=style, layout=w.Layout(width="120px"))
        b.on_click(lambda _: (on_click(), show()))
        return b

    keys = w.GridBox(
        [w.Label(), button("forward", lambda: s.press("forward"), "primary"), w.Label(),
         button("turn left", lambda: s.press("turn left"), "primary"), button("stay", lambda: s.press("stay")),
         button("turn right", lambda: s.press("turn right"), "primary"),
         w.Label(), button("back", lambda: s.press("back"), "primary"), w.Label()],
        layout=w.Layout(grid_template_columns="repeat(3, 124px)"))
    extra = w.VBox([button("turn around", lambda: [s.press("turn right") for _ in range(8)]),
                    button("walk 5", lambda: [s.press("forward") for _ in range(5)]),
                    button("restart world", s.reset, "warning"),
                    button("next world", s.next_world, "info")])
    show()
    display(w.VBox([screen, status, w.HBox([keys, extra])]))
    return s
