"""Draws the README banner and the GitHub social preview from the committed result files.

The three IBM Plex Sans files (SIL Open Font License 1.1) are not part of the repository. Download
IBMPlexSans-Regular.ttf, IBMPlexSans-Medium.ttf and IBMPlexSans-SemiBold.ttf from
https://github.com/IBM/plex/tree/master/packages/plex-sans/fonts/complete/ttf and run:

    python assets/make_banner.py --fonts path/to/fonts

Text is converted to outlines, so the SVG files look the same on every machine, and the output is deterministic.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2025)
MODELS = (
    ("CoAtNet-0", "coatnet", "coatnet_0"),
    ("ConvNeXt V2, no mixing", "multiseed", "no_mix"),
    ("ConvNeXt V2 + FocusAugMix + stain augmentation", "multiseed", "focusmix_stain"),
)
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
        "gap": "#84b9f3", "seed": "#257de0", "mean": "#0e3d7e",
    },
    "dark": {
        "surface": "#0d1117", "ink": "#e6edf3", "muted": "#9198a1", "grid": "#21262d", "axis": "#3d444d",
        "gap": "#1757ac", "seed": "#338ced", "mean": "#b6d5f8",
    },
}
W, H = 1280, 440
Runs = list[tuple[str, np.ndarray, float]]
ALT = (
    "Macro-F1 on C-NMC 2019 for three models trained on ALL-IDB, three seeds each: CoAtNet-0 {0:.4f}, "
    "ConvNeXt V2 without mixing {1:.4f}, ConvNeXt V2 with FocusAugMix and stain augmentation {2:.4f}. "
    "All three score 1.000 on the ALL-IDB validation split."
)


def load_runs() -> Runs:
    """Reads the per-seed macro-F1 on C-NMC and the validation macro-F1 of every model.

    Returns:
        One tuple per model: label, C-NMC macro-F1 per seed, mean validation macro-F1.
    """
    runs = []
    for label, folder, exp in MODELS:
        files = [ROOT / "results" / folder / f"{exp}_seed{seed}.json" for seed in SEEDS]
        data = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        seeds = np.array([d["cnmc_no_norm"]["f1_macro"] for d in data])
        val = float(np.mean([d["in_domain_val"]["f1_macro"] for d in data]))
        if not np.isclose(val, 1.0):
            raise ValueError(f"The banner text assumes a validation macro-F1 of 1.000, got {val:.4f} for {label}")
        runs.append((label, seeds, val))
    return runs


def draw(theme: dict[str, str], fonts: dict[str, Path], runs: Runs, height: int) -> Figure:
    """Draws one banner.

    Args:
        theme: Colors of the light or the dark variant.
        fonts: Path of the font file for each weight.
        runs: Output of `load_runs`.
        height: Canvas height in pixels. The artwork is centered when it is taller than `H`.

    Returns:
        The finished figure, one data unit per pixel.
    """
    surface, ink, muted = theme["surface"], theme["ink"], theme["muted"]
    fig = Figure(figsize=(W / 72, height / 72), dpi=72, facecolor=surface)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    dy = (height - H) / 2
    renderer = fig.canvas.get_renderer()

    def put(x: float, y: float, text: str, weight: str, size: float, color: str, ha: str = "left") -> float:
        prop = FontProperties(fname=str(fonts[weight]), size=size)
        t = ax.text(x, y + dy, text, fontproperties=prop, color=color, ha=ha, va="baseline")
        return t.get_window_extent(renderer).width

    def dot(x: float, y: float, r: float, color: str) -> None:
        ax.add_patch(Circle((x, y + dy), r + 2, facecolor=surface, linewidth=0, zorder=4))
        ax.add_patch(Circle((x, y + dy), r, facecolor=color, linewidth=0, zorder=5))

    def tick(x: float, y: float, h: float = 30) -> None:
        ax.add_patch(Rectangle((x - 1.5, y + dy - h / 2), 3, h, facecolor=theme["mean"], linewidth=0, zorder=7))

    def ring(x: float, y: float) -> None:
        ax.add_patch(Circle((x, y + dy), 6, facecolor=surface, edgecolor=muted, linewidth=2, zorder=3))

    left, x0, x1, right = 56, 700, 1130, 1224

    def px(value: float) -> float:
        return x0 + value * (x1 - x0)

    put(left, 66, "Code and results \u00b7 IBITeC 2026", "Medium", 19, muted)
    put(left, 142, "Cross-site generalization", "SemiBold", 48, ink)
    put(left, 200, "of ALL cell classification", "SemiBold", 48, ink)
    put(left, 256, "ConvNeXt V2 with train-time stain augmentation", "Regular", 23, muted)
    put(left, 388, "Trained on ALL-IDB, tested without fine-tuning on C-NMC 2019", "Regular", 19, muted)

    put(x0, 66, "Macro-F1 on C-NMC 2019", "Medium", 22, ink)
    dot(x0 + 6, 90, 5, theme["seed"])
    w = put(x0 + 20, 96, "one seed", "Regular", 18, muted)
    tick(x0 + 20 + w + 28, 90, 16)
    put(x0 + 20 + w + 42, 96, "mean of three seeds", "Regular", 18, muted)
    ring(x0 + 6, 116)
    put(x0 + 20, 122, "validation on ALL-IDB: 1.000 for every model", "Regular", 18, muted)

    top, pitch, axis_y = 190, 72, 362
    for v, s in ((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")):
        ax.plot([px(v)] * 2, [top - 34 + dy, axis_y + dy], color=theme["grid"], linewidth=1, zorder=1)
        ax.plot([px(v)] * 2, [axis_y + dy, axis_y + 6 + dy], color=theme["axis"], linewidth=1, zorder=1)
        put(px(v), axis_y + 26, s, "Regular", 18, muted, ha="center")
    ax.plot([px(0), px(1)], [axis_y + dy] * 2, color=theme["axis"], linewidth=1, zorder=1)

    for i, (label, seeds, val) in enumerate(runs):
        y = top + i * pitch
        mean = float(seeds.mean())
        put(x0, y - 26, label, "Regular", 18, ink)
        put(right, y + 8, f"{mean:.4f}", "Medium", 23, ink, ha="right")
        ax.plot([px(mean), px(val)], [y + dy] * 2, color=theme["gap"], linewidth=3, solid_capstyle="round", zorder=2)
        ring(px(val), y)
        for seed_value in seeds:
            dot(px(seed_value), y, 5, theme["seed"])
        tick(px(mean), y)
    return fig


def save_svg(fig: Figure, path: Path, title: str) -> None:
    """Writes the figure as SVG with sizes in pixels and no trailing newline."""
    rcParams["svg.fonttype"] = "path"
    rcParams["svg.hashsalt"] = "banner"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, format="svg", facecolor=fig.get_facecolor(), metadata={"Title": title, "Date": None})
    text = tmp.read_text(encoding="utf-8")
    tmp.unlink()
    text = re.sub(r'(<svg [^>]*?width=")([\d.]+)pt(" height=")([\d.]+)pt"', r'\g<1>\g<2>\g<3>\g<4>"', text, count=1)
    path.write_text(text.rstrip("\n"), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fonts", type=Path, required=True, help="Folder with the three IBM Plex Sans .ttf files.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent, help="Output folder.")
    args = parser.parse_args()
    fonts = {w: args.fonts / f"IBMPlexSans-{w}.ttf" for w in ("Regular", "Medium", "SemiBold")}
    for path in fonts.values():
        if not path.is_file():
            raise FileNotFoundError(f"Font file not found: {path}")

    runs = load_runs()
    title = "Macro-F1 on C-NMC 2019, three seeds per model, against the ALL-IDB validation score of 1.000"
    for name, theme in THEMES.items():
        save_svg(draw(theme, fonts, runs, H), args.out / f"banner-{name}.svg", title)
    social = draw(THEMES["light"], fonts, runs, 640)
    social.savefig(
        args.out / "social-preview.png", dpi=72, facecolor=social.get_facecolor(), metadata={"Software": None}
    )
    print(ALT.format(*(seeds.mean() for _, seeds, _ in runs)))


if __name__ == "__main__":
    main()