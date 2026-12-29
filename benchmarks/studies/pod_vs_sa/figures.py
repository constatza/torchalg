"""Figures of the POD-2G / learned local prolongator / SA report (``report.md``, same folder).

Reads the benchmark records as they were written (JSONL and the text logs of the scratch
scripts) and draws static PNGs. Every point is a held-out member (seeds 100-104) unless the
record has none; summaries are median and min-max over members, never a mean.

Inputs: ``data/`` of this study and of the ``baseline_audit`` and ``route_a`` studies, all
tracked by DVC. Output: ``figures/``. Run ``dvc repro pod_vs_sa_figures`` or
``uv run python -m benchmarks.studies.pod_vs_sa.figures``.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

# Validated default categorical slots (dataviz palette), used in fixed order.
SLOT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
SEQ_BLUE = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
MAXITER = 2000
DPI = 150

STUDY = Path(__file__).parent
DATA = STUDY / "data"
FIGURES = STUDY / "figures"
AUDIT = STUDY.parent / "baseline_audit" / "data" / "baseline_audit.jsonl"
LADDER = STUDY.parent / "route_a" / "data" / "ladder.jsonl"

TEXT_LINE = re.compile(
    r"^(?P<family>\S+) (?P<size>\d+)k (?P<arm>\S+)\s+m(?P<member>\d+) its=\s*(?P<its>\d+)"
    r" setup=\s*(?P<setup>[\d.]+) solve=\s*(?P<solve>[\d.]+) total=\s*(?P<total>[\d.]+)"
)


@dataclass(frozen=True, slots=True)
class Run:
    """One held-out solve: iterations and wall time of setup plus solve."""

    family: str
    arm: str
    n: int
    member: int
    its: int
    total_ms: float


@dataclass(frozen=True, slots=True)
class Spread:
    """Median and range over held-out members."""

    median: float
    low: float
    high: float

    @staticmethod
    def of(values: Iterable[float]) -> Spread:
        xs = list(values)
        return Spread(statistics.median(xs), min(xs), max(xs))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def runs_from_jsonl(rows: Iterable[dict], arm_key: str = "arm") -> list[Run]:
    return [
        Run(
            family=str(r["family"]),
            arm=str(r[arm_key]),
            n=int(r["n"]),
            member=int(r["member"]),
            its=int(r["its"]),
            total_ms=float(r["setup_ms"]) + float(r["solve_ms"]),
        )
        for r in rows
        if arm_key in r and "its" in r and "n" in r
    ]


def runs_from_text(path: Path) -> list[Run]:
    """Parse the scratch logs; ``n`` is the nominal size (16k = 16384 rows) for these logs."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = TEXT_LINE.match(line)
        if m is None:
            continue
        out.append(
            Run(
                family=m["family"],
                arm=m["arm"],
                n=int(m["size"]) * 1024,
                member=int(m["member"]),
                its=int(m["its"]),
                total_ms=float(m["total"]),
            )
        )
    return out


def by_n(runs: Iterable[Run], family: str, arm: str) -> dict[int, list[Run]]:
    groups: dict[int, list[Run]] = defaultdict(list)
    for r in runs:
        if r.family == family and r.arm == arm:
            groups[r.n].append(r)
    return dict(sorted(groups.items()))


def style(ax: Axes, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT_2)


def series(
    ax: Axes,
    groups: dict[int, list[Run]],
    color: str,
    label: str,
    metric: str = "its",
    *,
    direct_label: bool = True,
) -> None:
    """Median line with a min-max band over members; labelled at its right end."""
    if not groups:
        return
    ns = list(groups)
    spreads = [Spread.of(getattr(r, metric) for r in g) for g in groups.values()]
    ax.fill_between(
        ns, [s.low for s in spreads], [s.high for s in spreads], color=color, alpha=0.15, lw=0
    )
    ax.plot(ns, [s.median for s in spreads], color=color, lw=2, marker="o", ms=6, label=label)
    if direct_label:
        ax.annotate(
            label,
            (ns[-1], spreads[-1].median),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )


def kdofs(ax: Axes) -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1024:.0f}k"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=DPI, facecolor="white")
    plt.close(fig)


# --- figures -----------------------------------------------------------------------------


def fig_sa_theta(data: Path, out: Path) -> None:
    rows = read_jsonl(data / "rebaseline.jsonl")
    runs = [
        Run(r["case"], r["arm"], r["n"], r["member"], r["its"], r["setup_ms"] + r["solve_ms"])
        for r in rows
    ]
    cases = ("eps=0.001 angle=rand", "nu=0.3", "smooth 1e4")
    titles = (
        "Rotated anisotropy, eps 1e-3",
        "Plane-stress elasticity, nu 0.3",
        "Smooth field, contrast 1e4",
    )
    arms = ("SA-theta0.0", "SA-theta0.02", "SA-theta0.08", "SA-theta0.25")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, case, title in zip(axes, cases, titles, strict=True):
        for color, arm in zip(SLOT, arms, strict=False):
            series(
                ax,
                by_n(runs, case, arm),
                color,
                "θ " + arm.removeprefix("SA-theta"),
                direct_label=False,
            )
        style(ax, "n (dofs)", "PCG iterations (log)" if ax is axes[0] else "", title)
        ax.set_yscale("log")
        kdofs(ax)
    axes[0].legend(frameon=False, fontsize=8, title="SA strength threshold", title_fontsize=8)
    fig.suptitle(
        "SA depends on θ: θ 0.25 breaks elasticity and smooth fields, θ 0 is weak, θ 0.08 is the only safe choice",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    save(fig, out, "fig1_sa_theta.png")


def fig_safail(data: Path, out: Path) -> None:
    learned = runs_from_jsonl(read_jsonl(data / "learned_safail.jsonl"))
    base = runs_from_jsonl(
        r for r in read_jsonl(data / "baselines_safail.jsonl") if r.get("stage") == "test"
    )
    runs = learned + base
    arms = (
        ("SA", "SA θ 0.08"),
        ("CG-pod-k50-r512", "POD-2G, CG snapshots, r 512"),
        ("JP-ritz-r512", "Ritz-2G, Jacobi probes, r 512"),
        ("CG-lsa-k50-q8", "local prolongator, q 8"),
    )
    fig, (ax_its, ax_mpi) = plt.subplots(1, 2, figsize=(12, 4.2))
    for color, (arm, label) in zip(SLOT, arms, strict=False):
        groups = by_n(runs, "F-PLATE", arm)
        series(ax_its, groups, color, label, direct_label=False)
        per_it = {
            n: [Run(r.family, r.arm, r.n, r.member, r.its, r.total_ms / max(r.its, 1)) for r in g]
            for n, g in groups.items()
        }
        series(ax_mpi, per_it, color, label, metric="total_ms", direct_label=False)
    ax_its.axhline(MAXITER, color=NEUTRAL, ls="--", lw=1)
    ax_its.annotate(
        "maxiter (not converged)",
        (16129, MAXITER),
        xytext=(0, -12),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    style(ax_its, "n (dofs)", "PCG iterations (log)", "F-PLATE held-out iterations")
    ax_its.set_yscale("log")
    style(ax_mpi, "n (dofs)", "(setup + solve) / iterations, ms", "Time per iteration")
    for ax in (ax_its, ax_mpi):
        kdofs(ax)
    ax_its.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "F-PLATE (an SA-failure family): every learned arm degrades faster with n than SA",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    save(fig, out, "fig2_safail_plate.png")


def dot_range(
    ax: Axes, rows: Sequence[tuple[str, list[float], bool]], xlabel: str, title: str
) -> None:
    """One row per arm: member dots, a min-max bar and the median tick; highlight SA."""
    for y, (_, values, highlight) in enumerate(rows):
        color = SLOT[0] if highlight else TEXT_2
        s = Spread.of(values)
        ax.plot([s.low, s.high], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.scatter(
            values,
            [y] * len(values),
            s=36,
            color="white",
            edgecolors=color,
            linewidths=1.5,
            zorder=3,
        )
        ax.plot([s.median], [y], marker="|", ms=14, mew=2.5, color=color, zorder=4)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    style(ax, xlabel, "", title)


def fig_ani_64k(data: Path, out: Path) -> None:
    text = runs_from_text(data / "asa_rest.txt")
    gate_runs = runs_from_jsonl(read_jsonl(data / "gate_new.jsonl"))
    n64 = 64 * 1024

    def pick(runs: list[Run], arm: str) -> list[Run]:
        return [r for r in runs if r.arm == arm and r.n == n64 and r.family == "ANI-narrow"]

    arms = [
        ("SA θ 0.08", pick(text, "SA"), True),
        ("aSA, 1 candidate", pick(text, "aSA-k1"), False),
        ("aSA, 2 candidates", pick(text, "aSA-k2"), False),
        ("aSA, 4 candidates", pick(text, "aSA-k4"), False),
        ("learned, offline P0, η 0.9", pick(text, "eta0.9"), False),
        ("learned, offline P0, η 0.3", pick(text, "eta0.3"), False),
        ("torchalg 0.5.0 local, r 16, η 0.3", pick(gate_runs, "repro-eta0.3"), False),
        ("torchalg 0.5.0 local, r 1, η 0.3", pick(gate_runs, "cg-r1-eta0.3"), False),
    ]
    fig, (ax_its, ax_ms) = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    dot_range(
        ax_its,
        [(lab, [r.its for r in rs], h) for lab, rs, h in arms],
        "PCG iterations",
        "Iterations, 64k",
    )
    dot_range(
        ax_ms,
        [(lab, [r.total_ms for r in rs], h) for lab, rs, h in arms],
        "setup + solve, ms (log)",
        "Online time per member, 64k",
    )
    ax_its.invert_yaxis()
    ax_ms.set_xscale("log")
    ax_ms.set_xticks([150, 300, 600, 1200, 2400])
    ax_ms.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_ms.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.suptitle(
        "Rotated anisotropy 64k: learned arms cut iterations; only SA is fast",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    save(fig, out, "fig3_ani_64k.png")


def fig_ritz_grid(data: Path, out: Path) -> None:
    rows = [r for r in read_jsonl(data / "grid_ritz_members.jsonl") if r.get("eta") == 0.3]
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in rows:
        cells[(int(r["r"]), int(r["M"]))].append(int(r["its"]))
    rs, ms = sorted({k[0] for k in cells}), sorted({k[1] for k in cells})
    grid = [[statistics.median(cells[(r, m)]) for m in ms] for r in rs]
    lo, hi = min(map(min, grid)), max(map(max, grid))
    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    ax.imshow(grid, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
    for i, r in enumerate(rs):
        for j, m in enumerate(ms):
            v = grid[i][j]
            ink = "white" if (v - lo) / (hi - lo) > 0.55 else TEXT
            c = cells[(r, m)]
            ax.text(
                j, i, f"{v:.0f}\n{min(c)}-{max(c)}", ha="center", va="center", fontsize=8, color=ink
            )
    ax.set_xticks(range(len(ms)), [str(m) for m in ms])
    ax.set_yticks(range(len(rs)), [str(r) for r in rs])
    ax.set_xlabel("construction members M", color=TEXT_2)
    ax.set_ylabel("Ritz vectors per member r", color=TEXT_2)
    ax.set_title(
        "Median held-out iterations, 16k, η 0.3 (SA: 31)", color=TEXT, loc="left", fontsize=11
    )
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out, "fig4_ritz_grid.png")


def fig_elasticity(data: Path, out: Path) -> None:
    runs = runs_from_text(data / "elast_16_32.txt") + runs_from_text(data / "elast_64.txt")
    arms = (
        ("rbm-SA", "SA + rigid-body modes"),
        ("aSA-k4", "aSA, 4 candidates"),
        ("mag-r2-q3", "learned local, r 2, q 3"),
        ("SA", "SA, constant only"),
    )
    fig, (ax_its, ax_ms) = plt.subplots(1, 2, figsize=(12, 4.2))
    for color, (arm, label) in zip(SLOT, arms, strict=False):
        groups = by_n(runs, "ELP0.3", arm)
        series(ax_its, groups, color, label, direct_label=False)
        series(ax_ms, groups, color, label, metric="total_ms", direct_label=False)
    style(ax_its, "n (dofs)", "PCG iterations (log)", "Iterations")
    style(ax_ms, "n (dofs)", "setup + solve, ms (log)", "Online time per member")
    for ax in (ax_its, ax_ms):
        ax.set_yscale("log")
        kdofs(ax)
    ax_ms.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Plane-strain elasticity ν 0.3: the learned arm grows with n; rbm-SA is flat",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    save(fig, out, "fig5_elasticity.png")


def fig_audit(audit: Path, out: Path) -> None:
    """Left: torchalg against PyAMG iterations per member; right two: PyAMG / torchalg time."""
    rows = [r for r in read_jsonl(audit) if r.get("kind") == "arm"]
    index = {
        (r["family"], r["arm"], r["num_candidates"], r["size_kdofs"], r["member"]): r for r in rows
    }
    families = (("rotated_anisotropy", "anisotropy"), ("plane_strain_discs", "elasticity"))
    arms = ("asa", "sa", "sa_rbm")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ax_its, ax_setup, ax_it = axes
    ratios: dict[tuple[str, str], dict[str, dict[float, list[float]]]] = defaultdict(
        lambda: {"setup": defaultdict(list), "per_it": defaultdict(list)}
    )
    for color, (fam, fam_label) in zip(SLOT, families, strict=False):
        for marker, arm in zip(("o", "s", "^"), arms, strict=True):
            xs, ys = [], []
            for (f, a, k, size, member), r in index.items():
                p = index.get((f, "pyamg_" + a, k, size, member))
                if f != fam or a != arm or p is None:
                    continue
                xs.append(p["iterations"])
                ys.append(r["iterations"])
                ratios[(fam, arm)]["setup"][size].append(p["setup_ms"] / r["setup_ms"])
                ratios[(fam, arm)]["per_it"][size].append(
                    p["ms_per_iteration"] / r["ms_per_iteration"]
                )
            if xs:
                ax_its.scatter(
                    xs,
                    ys,
                    s=30,
                    marker=marker,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.4,
                    label=f"{arm}, {fam_label}",
                )
    ax_its.plot([3, MAXITER], [3, MAXITER], color=NEUTRAL, ls="--", lw=1)
    ax_its.set_xscale("log")
    ax_its.set_yscale("log")
    style(
        ax_its, "PyAMG iterations", "torchalg iterations", "Iterations per member (dashed: equal)"
    )
    ax_its.legend(frameon=False, fontsize=7)
    shown = (
        ("rotated_anisotropy", "asa", "aSA, anisotropy"),
        ("plane_strain_discs", "asa", "aSA, elasticity"),
        ("rotated_anisotropy", "sa", "SA, anisotropy"),
        ("plane_strain_discs", "sa_rbm", "rbm-SA, elasticity"),
    )
    for ax, metric, title in (
        (ax_setup, "setup", "Setup"),
        (ax_it, "per_it", "Time per iteration"),
    ):
        for color, (fam, arm, label) in zip(SLOT, shown, strict=False):
            data = ratios[(fam, arm)][metric]
            sizes = sorted(data)
            sp = [Spread.of(data[s]) for s in sizes]
            ax.fill_between(
                sizes, [s.low for s in sp], [s.high for s in sp], color=color, alpha=0.15, lw=0
            )
            ax.plot(sizes, [s.median for s in sp], color=color, lw=2, marker="o", ms=6, label=label)
        ax.axhline(1, color=NEUTRAL, ls="--", lw=1)
        style(ax, "size (kdofs)", "PyAMG time / torchalg time", title)
        ax.set_xticks([16, 32, 64])
    ax_setup.legend(frameon=False, fontsize=7)
    fig.suptitle(
        "S1 audit: torchalg against PyAMG at equal settings (above 1: torchalg faster)",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    save(fig, out, "fig6_audit.png")


def online_ms(row: dict) -> float:
    """Online time of one ladder row: setup of the preconditioner that solves, plus the solve.

    Snapshot generation and Ritz selection are offline and left out. ``tl_setup_ms`` already
    holds the composite's own setup of ``M``, so a ``B_TL`` row does not add ``m_setup_ms``;
    ``SA`` counts its one ``M`` setup.
    """
    setup = row["tl_setup_ms"] if "tl_setup_ms" in row else row["m_setup_ms"]
    return setup + row["solve_ms"]


def fig_route_a(ladder: Path, out: Path) -> None:
    rows = read_jsonl(ladder)
    runs = [
        Run(
            r["family"],
            r["arm"],
            r["n"],
            0,
            r["iterations"],
            online_ms(r),
        )
        for r in rows
    ]
    arms = (
        ("SA", "SA (M)"),
        ("TL16", "B_TL r 16, damped snapshots"),
        ("TL16-pcgerr", "B_TL r 16, PCG-error snapshots"),
    )
    fams = (
        ("elast-plain", "elasticity, SA without modes"),
        ("elast-rbm", "elasticity, SA with rigid-body modes"),
    )
    sa_online = {(r.family, r.n): r.total_ms for r in runs if r.arm == "SA"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for col, (fam, title) in enumerate(fams):
        for color, (arm, label) in zip(SLOT, arms, strict=False):
            groups = by_n(runs, fam, arm)
            series(axes[0][col], groups, color, label, direct_label=False)
            relative = {
                n: [
                    Run(r.family, r.arm, r.n, 0, r.its, r.total_ms / sa_online[(fam, n)]) for r in g
                ]
                for n, g in groups.items()
            }
            series(axes[1][col], relative, color, label, metric="total_ms", direct_label=False)
        style(axes[0][col], "n (dofs)", "PCG iterations", title)
        style(axes[1][col], "n (dofs)", "online time / SA online time", "")
        axes[1][col].axhline(1, color=NEUTRAL, ls="--", lw=1)
        for row in (0, 1):
            ax = axes[row][col]
            ax.set_xscale("log")
            ticks = sorted({r.n for r in runs if r.family == fam})
            ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Route A ladder (single matrix, online time only): B_TL gains shrink with n; SA is fastest from 14k",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    save(fig, out, "fig7_route_a.png")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold"})
    fig_sa_theta(DATA, FIGURES)
    fig_safail(DATA, FIGURES)
    fig_ani_64k(DATA, FIGURES)
    fig_ritz_grid(DATA, FIGURES)
    fig_elasticity(DATA, FIGURES)
    fig_audit(AUDIT, FIGURES)
    fig_route_a(LADDER, FIGURES)


if __name__ == "__main__":
    main()
