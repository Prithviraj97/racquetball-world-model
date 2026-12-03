"""Figures for the final report that are not produced by report/make_figures.py.

    python report_final/make_final_figures.py

pipeline.pdf: system diagram with verification status. sim_views.png: rendered ZED view (Blender),
MuJoCo rally at contact and the racquet model (images exported by scripts/record_interception.py and
sim/blender/render_court.py, copied into figures/).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
GREEN, ORANGE, GRAY = ("#2E6F60", "#E3EEEA"), ("#B4572D", "#F7E9E1"), ("0.45", "0.94")


def pipeline():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.set_xlim(0, 10.4); ax.set_ylim(-0.3, 4.6); ax.axis("off")

    def box(x, y, text, style, w=1.9, h=0.95, dashed=False):
        ec, fc = style
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", ec=ec, fc=fc,
                                    lw=1.0, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    def arrow(p, q, ls="-"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.25", ls=ls,
                                                        shrinkA=0, shrinkB=0))

    box(0.0, 3.4, "Camera\nZED 2i | Blender", GRAY)
    box(2.6, 3.4, "Ball detection\npixel (+ depth)", GREEN)
    box(5.2, 3.4, "Calibration\nPnP / Kabsch", GREEN)
    box(7.8, 3.4, "Court model\n6 planes, inset box", GREEN)
    box(0.0, 1.7, "EKF\npixels + depth", GREEN)
    box(2.6, 1.7, "Impact predictor\nevent-driven", GREEN)
    box(5.2, 1.7, "Interception\nplanner", GREEN)
    box(7.8, 1.7, "Racquet / robot\n(MuJoCo)", GREEN)
    box(0.0, 0.0, "Drag, e(v),\nfriction + spin", ORANGE, dashed=True)
    box(2.6, 0.0, "IMM / particle\nfilter", ORANGE, dashed=True)
    box(5.2, 0.0, "Arm + mobile base;\nhumanoid + RL", ORANGE, dashed=True)
    box(7.8, 0.0, "Real-court\nvalidation H1-H6", ORANGE, dashed=True)
    arrow((1.9, 3.87), (2.6, 3.87))
    for x in (1.9, 4.5, 7.1):
        arrow((x, 2.17), (x + 0.7, 2.17))
    arrow((3.55, 3.4), (0.95, 2.65))
    arrow((8.75, 3.4), (3.55, 2.65))
    arrow((6.15, 3.4), (1.6, 2.65))
    fig.savefig(os.path.join(OUT, "pipeline.pdf"), bbox_inches="tight")


def sim_views():
    ims = [Image.open(os.path.join(OUT, f)).convert("RGB")
           for f in ("blender_zed.png", "mujoco_overview.png", "mujoco_racquet.png")]
    h = 540
    ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
    canvas = Image.new("RGB", (sum(im.width for im in ims) + 20 * (len(ims) - 1), h), "white")
    x = 0
    for im in ims:
        canvas.paste(im, (x, 0))
        x += im.width + 20
    canvas.save(os.path.join(OUT, "sim_views.png"))


if __name__ == "__main__":
    pipeline()
    sim_views()
