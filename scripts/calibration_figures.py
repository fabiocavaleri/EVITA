"""
The two calibration figures of the paper (Section "Calibrating the Interaction Detection"), from the calibration
experiment's data (analysis/replans.csv, read directly from the zip):

  calibration_th_ed.pdf    Th_ED: share of replannings with ED at least x, against x, for AVs driving alone (routine
                           replanning) and AVs with another vehicle closer than D_safe (traffic); the chosen Th_ED marked.
  calibration_d_safe.pdf   D_safe: estimated share of the reactions to other vehicles that each candidate distance
                           covers, with Th_ED fixed; the chosen D_safe marked.

    python scripts/calibration_figures.py [<calibration folder, zip or replans.csv>] [--out <folder>] [--th-ed 2.5] [--d-safe 12.5]

By default, the data is calibration/analysis/replans.csv, the calibration folder being next to scripts/ (the repository
root), and the figures go to calibration/analysis/plots.

ED is the C1 distance (max_dev); traffic uses the distance to the nearest vehicle, outline to outline (nearest_distance).
D_safe's estimate: with Th_ED fixed, the replannings flagged within a distance D are the multi-AV replannings with ED >=
Th_ED and a vehicle closer than D; the routine ones among them are estimated as the multi-AV replannings within D times
the share of routine replannings (AVs alone) reaching Th_ED; the rest are reactions. The share covered is the reactions
within D over the reactions at any distance. The script also prints the numbers the paper quotes.
"""
import argparse
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCENARIOS = 99          # multi-AV scenarios of the calibration experiment (for the per-scenario numbers printed)
CALIBRATION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")


def read_replans(path: str) -> pd.DataFrame:
    columns = ["map", "kind", "max_dev", "nearest_distance"]
    if os.path.isdir(path):
        path = os.path.join(path, "analysis", "replans.csv")
        if not os.path.exists(path):
            sys.exit(f"No {path}")
    if path.endswith(".csv"):
        return pd.read_csv(path, usecols = columns)
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("replans.csv") and "__MACOSX" not in n]
        if not names:
            sys.exit(f"No replans.csv in {path}")
        with archive.open(names[0]) as f:
            return pd.read_csv(io.TextIOWrapper(f), usecols = columns)


def style():
    """
    The style of the paper's other plots (scripts/generate_plots.py): seaborn "ticks", matplotlib's default font and
    size, 7 x 4 inches, tab10 colours
    """
    plt.rcdefaults()
    fig, ax = plt.subplots(figsize = (7, 4))
    sns.set_style("ticks")
    return fig, ax


def save(fig, out: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    fig.savefig(os.path.join(out, f"{name}.png"), dpi = 800)
    plt.close(fig)


def th_ed_figure(noise, traffic, th_ed: float, d_safe: float, out: str) -> None:
    grid = np.logspace(np.log10(0.1), np.log10(20), 200)
    fig, ax = style()
    ax.plot(grid, [100 * (noise >= x).mean() for x in grid], color = "tab:gray", label = "AV alone (routine replanning)")
    ax.plot(grid, [100 * (traffic >= x).mean() for x in grid], color = "tab:blue",
            label = f"Another vehicle closer than {d_safe:g} m")
    ax.axvline(th_ed, ls = "--", color = "0.25", lw = 1)
    ax.text(th_ed * 1.07, 50, rf"$Th_{{ED}}$ = {th_ed:g} m")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.1", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel(r"$ED$ between consecutive planned trajectories (m)")
    ax.set_ylabel(r"Replannings with $ED \geq x$ (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    ax.legend(loc = "upper left")
    save(fig, out, "calibration_th_ed")


def d_safe_figure(noise, multi, th_ed: float, d_safe: float, out: str):
    rate = (noise.max_dev >= th_ed).mean()                     # routine replannings reaching Th_ED
    reactions_all = (multi.max_dev >= th_ed).sum() - len(multi) * rate
    grid = np.arange(0.5, 50.01, 0.5)

    def covered(d):
        near = multi[multi.nearest_distance < d]
        return 100 * ((near.max_dev >= th_ed).sum() - len(near) * rate) / reactions_all

    shares = [covered(d) for d in grid]
    chosen = covered(d_safe)
    fig, ax = style()
    ax.plot(grid, shares, color = "tab:blue")
    ax.axvline(d_safe, ls = "--", color = "0.25", lw = 1)
    ax.plot([d_safe], [chosen], "o", color = "tab:blue", ms = 5)
    ax.text(d_safe + 1.0, chosen - 12, rf"$D_{{safe}}$ = {d_safe:g} m: {chosen:.0f}%")
    ax.set_xlabel(r"Candidate safety distance $D_{safe}$ (m)")
    ax.set_ylabel("Reactions covered (%)")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    save(fig, out, "calibration_d_safe")
    return rate, chosen


def main(argv) -> int:
    parser = argparse.ArgumentParser(description = "The paper's calibration figures, from the calibration experiment's data")
    parser.add_argument("data", nargs = "?", default = CALIBRATION, help = f"the calibration folder, its zip, or its replans.csv (default: {CALIBRATION})")
    parser.add_argument("--out", help = "output folder (default: <calibration folder>/analysis/plots)")
    parser.add_argument("--th-ed", type = float, default = 2.5, help = "chosen Th_ED in m (default 2.5)")
    parser.add_argument("--d-safe", type = float, default = 12.5, help = "chosen D_safe in m (default 12.5)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = os.path.join(args.data if os.path.isdir(args.data) else CALIBRATION, "analysis", "plots")
    os.makedirs(args.out, exist_ok = True)

    df = read_replans(args.data)
    noise = df[df.kind == "single"]
    # Every multi-AV replanning, also those with no other vehicle left (nearest_distance empty): they belong to the
    # total of reactions "at any distance"; only the comparisons with a distance leave them out
    multi = df[df.kind == "multi"]
    traffic = multi[multi.nearest_distance < args.d_safe]

    th_ed_figure(noise.max_dev.values, traffic.max_dev.values, args.th_ed, args.d_safe, args.out)
    rate, covered = d_safe_figure(noise, multi, args.th_ed, args.d_safe, args.out)

    p95 = {m: np.percentile(g.max_dev, 95) for m, g in noise.groupby("map")}
    print(f"Th_ED = {args.th_ed:g} m: reached by {100 * rate:.1f}% of the routine replannings (covers {100 * (1 - rate):.1f}%), "
          f"by {100 * (traffic.max_dev >= args.th_ed).mean():.1f}% of the replannings with another vehicle closer than {args.d_safe:g} m")
    print(f"  routine 95th percentile: {np.percentile(noise.max_dev, 95):.2f} m overall, "
          f"{min(p95.values()):.2f}-{max(p95.values()):.2f} m per road network")
    print(f"D_safe = {args.d_safe:g} m: {(traffic.max_dev >= args.th_ed).sum() / SCENARIOS:.1f} interactions per scenario, "
          f"an estimated {covered:.1f}% of the reactions covered")
    print(f"Figures in {os.path.abspath(args.out)}: calibration_th_ed.pdf/.png, calibration_d_safe.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))