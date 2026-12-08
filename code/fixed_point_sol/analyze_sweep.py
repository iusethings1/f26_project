#!/usr/bin/env python
"""Plots and metrics for paper.tex sec. 4.1 (points 1-3) from two DMFT sweeps
(fixed_point_sol/sweep.py): a tiny-beta run (stand-in for untrained) and a big-beta run (trained).

Example:
    python fixed_point_sol/analyze_sweep.py --results results/dmft_sweep_p1 --out "plots/dmft_sweep_p=1"

Expects <results>/tiny_beta/*.pt and <results>/big_beta/*.pt. Writes per-beta figures to
<out>/{tiny_beta,big_beta}/, comparison figures and metrics.csv to <out>/.

Chat convention: the solver stores the real field Lam = -i dt^2 Chat, so Chat = i Lam / dt^2 is
purely imaginary; we analyse the real symmetric -i Chat = Lam / dt^2 (eigenvalues of either sign,
ranked by magnitude). Only "good" points (converged, PSD C) enter the line plots and comparisons;
bad points are drawn as grey "not converged" panels.
"""

import argparse
import csv
import glob
import math
import os
import sys
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))

from sweep import is_good, make_problem

BETAS = ("tiny_beta", "big_beta")
G_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]                       # categorical slots 1-4
GAMMA_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]         # sequential blue
EIG_COLORS = G_COLORS[:3]
INK, INK2, GRID, BAD = "#191919", "#666666", "#e7e7e7", "#efefef"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#e76624"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#519ced", "#0e3d7e"])

plt.rcParams.update({"axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "lines.linewidth": 1.5, "axes.spines.top": False, "axes.spines.right": False})


def load(results_dir):
    """(g, gamma) -> record with state, derived spectra and metrics."""
    recs = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*.pt"))):
        d = torch.load(f, weights_only=False)
        a = types.SimpleNamespace(**d["args"])
        C, Lam, mu = d["C"].double(), d["Lam"], d["mu"].double()
        s = types.SimpleNamespace(C=C, Lam=Lam, mu=mu)
        Y = make_problem(d["g"], d["gamma"], a).Ystar.double()
        trC = torch.trace(C)
        evC, vecC = torch.linalg.eigh(C)
        evC, vecC = evC.flip(0), vecC.flip(1)                         # descending
        Chat = evL = vecL = None                                      # sims: Lam may be absent/failed
        if Lam is not None and d["info"].get("lam_status", "converged") == "converged":
            Chat = Lam.double() / a.dt**2                             # -i Chat (real)
            evL, vecL = torch.linalg.eigh(Chat)
            order = evL.abs().argsort(descending=True)
            evL, vecL = evL[order], vecL[:, order]
        for V in (vecC, vecL):                                        # fix eigenvector sign
            if V is not None:
                V *= torch.sign(V.gather(0, V.abs().argmax(0, keepdim=True)))
        recs[(d["g"], d["gamma"])] = dict(
            g=d["g"], gamma=d["gamma"], beta=a.beta, dt=a.dt, d=a.d, C=C, Lam=Lam, Chat=Chat, mu=mu, Y=Y,
            t=torch.arange(C.shape[0]) * a.dt, good=is_good(s, d["info"]), status=d["info"]["status"],
            action=d["action"], evC=evC, vecC=vecC, evL=evL, vecL=vecL,
            align=(torch.trace(Y.T @ C @ Y) / (Y.pow(2).sum() * trC)).item(),
            PR=(trC**2 / torch.trace(C @ C)).item(),
            active=(mu[1:] > 0).double().mean().item(), mu_mean=mu[1:].mean().item(),
            mu_max=mu[1:].max().item(), slack=(mu * (C.diagonal() - a.d**2)).abs().max().item(),
            min_eig=evC[-1].item())
    gs = sorted({k[0] for k in recs})
    gams = sorted({k[1] for k in recs})
    return recs, gs, gams


def bad_panel(ax, r, msg=None):
    ax.set_facecolor(BAD)
    ax.text(0.5, 0.5, msg or (f"not converged\n({r['status']}, min eig C={r['min_eig']:.1e})" if r else "missing"),
            ha="center", va="center", transform=ax.transAxes, fontsize=7, color=INK2)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


def grid_fig(recs, gs, gams, draw, title, path, sharey=False, need=None):
    fig, axes = plt.subplots(len(gs), len(gams), figsize=(3.1 * len(gams), 2.5 * len(gs)),
                             squeeze=False, sharey=sharey)
    for i, g in enumerate(gs):
        for j, gm in enumerate(gams):
            ax, r = axes[i, j], recs.get((g, gm))
            ax.set_title(f"g={g}, γ={gm}", color=INK)
            if r is None or not r["good"]:
                bad_panel(ax, r)
            elif need and r[need] is None:
                bad_panel(ax, r, "Ĉ not computed\n(Λ solve failed)")
            else:
                draw(ax, r)
    handles = next((ax.get_legend_handles_labels() for ax in axes.flat if ax.lines), None)
    if handles:                                                  # one shared legend for line panels
        fig.legend(*handles, loc="lower center", ncol=len(handles[0]), frameon=False, fontsize=9)
    fig.suptitle(title, color=INK)
    fig.tight_layout(rect=(0, 0.03 if handles else 0, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def heatmap(key, label):
    def draw(ax, r):
        M = r[key]
        lim = M.abs().max().item() or 1.0
        T = r["t"][-1].item()
        im = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), origin="lower",
                       extent=[0, T, 0, T])
        ax.set_xlabel("t'"), ax.set_ylabel("t")
        ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.046, label=label)
    return draw


def eigvecs(vkey, ekey, show_target):
    def draw(ax, r):
        t = r["t"]
        if show_target:
            Y = r["Y"] / r["Y"].norm(dim=0)
            ax.plot(t, Y[:, 0], color="#9c9c9c", ls="--", lw=1, label="cos target")
            ax.plot(t, Y[:, 1], color="#9c9c9c", ls=":", lw=1, label="sin target")
        for k in range(3):
            ax.plot(t, r[vkey][:, k], color=EIG_COLORS[k], label=f"v{k + 1}")
        ax.set_title(ax.get_title() + "\nλ₁,₂,₃ = " + ", ".join(f"{v:.2g}" for v in r[ekey][:3].tolist()),
                     color=INK)
        ax.set_xlabel("t")
    return draw


def per_g_lines(recs, gs, gams, ydata, ylabel, title, path, yscale="linear", hline=None, xdata=None,
                xlabel="t", need=None):
    """One panel per g, one line per gamma (good points only)."""
    fig, axes = plt.subplots(1, len(gs), figsize=(3.6 * len(gs), 3.0), squeeze=False)
    for i, g in enumerate(gs):
        ax = axes[0, i]
        for j, gm in enumerate(gams):
            r = recs.get((g, gm))
            if r is None or not r["good"] or (need and r[need] is None):
                continue
            y = ydata(r)
            x = xdata(r) if xdata else r["t"]
            ax.plot(x, y, color=GAMMA_COLORS[j], marker="o", ms=3, label=f"γ={gm}")
        if hline is not None:
            ax.axhline(hline, color=INK2, lw=1, ls="--")
        ax.set_yscale(yscale)
        ax.set_title(f"g={g}", color=INK), ax.set_xlabel(xlabel), ax.set_ylabel(ylabel)
        if ax.lines:
            ax.legend(frameon=False)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def per_beta_figures(recs, gs, gams, out, beta):
    os.makedirs(out, exist_ok=True)
    tag = f"β={beta:g}"
    grid_fig(recs, gs, gams, heatmap("C", "C"), f"C(t,t') — {tag}", os.path.join(out, "C_heatmaps.png"))
    has_chat = any(r["Chat"] is not None for r in recs.values())
    if has_chat:
        grid_fig(recs, gs, gams, heatmap("Chat", "−iĈ"), f"−iĈ(t,t') = Λ/Δt² — {tag}",
                 os.path.join(out, "Chat_heatmaps.png"), need="Chat")
    grid_fig(recs, gs, gams, eigvecs("vecC", "evC", True),
             f"Top-3 eigenvectors of C (targets unit-normalised) — {tag}", os.path.join(out, "C_top_eigvecs.png"))
    if has_chat:
        grid_fig(recs, gs, gams, eigvecs("vecL", "evL", False),
                 f"Top-3 eigenvectors of −iĈ (by |λ|) — {tag}", os.path.join(out, "Chat_top_eigvecs.png"),
                 need="Chat")
    rank = lambda r: torch.arange(1, len(r["evC"]) + 1)
    per_g_lines(recs, gs, gams, lambda r: r["evC"].clamp(min=1e-16), "eigenvalue of C",
                f"Spectrum of C — {tag}", os.path.join(out, "C_spectrum.png"), yscale="log",
                xdata=rank, xlabel="rank")
    if has_chat:
        per_g_lines(recs, gs, gams, lambda r: r["evL"], "eigenvalue of −iĈ (signed)",
                    f"Spectrum of −iĈ, ordered by |λ| (dashed: 0) — {tag}", os.path.join(out, "Chat_spectrum.png"),
                    hline=0.0, xdata=rank, xlabel="rank", need="Chat")
    per_g_lines(recs, gs, gams, lambda r: r["mu"], "μ(t)", f"Cap multiplier μ(t) — {tag}",
                os.path.join(out, "mu_t.png"))
    per_g_lines(recs, gs, gams, lambda r: r["C"].diagonal(), "C(t,t)", f"C(t,t) vs cap d² (dashed) — {tag}",
                os.path.join(out, "Ctt_t.png"), hline=1.0)


def comparison_figures(R, gs, gams, out):
    # Spectrum of C: trained solid, untrained dashed.
    fig, axes = plt.subplots(1, len(gs), figsize=(3.6 * len(gs), 3.0), squeeze=False)
    for i, g in enumerate(gs):
        ax = axes[0, i]
        for j, gm in enumerate(gams):
            for b, ls in (("big_beta", "-"), ("tiny_beta", "--")):
                r = R[b][0].get((g, gm))
                if r and r["good"]:
                    ax.plot(range(1, len(r["evC"]) + 1), r["evC"].clamp(min=1e-16), ls=ls,
                            color=GAMMA_COLORS[j], label=f"γ={gm}" if b == "big_beta" else None)
        ax.set_yscale("log"), ax.set_title(f"g={g}", color=INK), ax.set_xlabel("rank")
        ax.set_ylabel("eigenvalue of C")
        if ax.lines:
            ax.legend(frameon=False, title="solid: β=2000, dashed: β=1e-3", title_fontsize=7)
    fig.suptitle("Spectrum of C, trained vs untrained", color=INK)
    fig.tight_layout(), fig.savefig(os.path.join(out, "compare_C_spectrum.png"), dpi=130), plt.close(fig)

    def vs_gamma(ax, val, ylabel):
        for i, g in enumerate(gs):
            for b, ls, mk in (("big_beta", "-", "o"), ("tiny_beta", "--", "s")):
                y = [val(R[b][0].get((g, gm)), g, gm) for gm in gams]
                ax.plot(gams, y, ls=ls, marker=mk, ms=4, color=G_COLORS[i],
                        label=f"g={g}, {'β=2000' if b == 'big_beta' else 'β=1e-3'}")
        ax.set_xlabel("γ"), ax.set_ylabel(ylabel)

    nan = float("nan")
    ok = lambda r: r is not None and r["good"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    vs_gamma(axes[0], lambda r, g, gm: r["align"] if ok(r) else nan, "alignment a")
    vs_gamma(axes[1], lambda r, g, gm: r["PR"] if ok(r) else nan, "participation ratio")
    axes[0].set_title("a = Tr(Y*ᵀCY*) / (‖Y*‖² Tr C)", color=INK)
    axes[1].set_title("PR = (Tr C)² / Tr C²", color=INK)
    axes[1].legend(frameon=False, ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout(), fig.savefig(os.path.join(out, "alignment_PR.png"), dpi=130), plt.close(fig)

    if not all(any(r["Chat"] is not None for r in R[b][0].values()) for b in BETAS):
        return cap_activity(R, gs, gams, out)                    # Ĉ missing for a beta: no compare_Chat
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    vs_gamma(axes[0], lambda r, g, gm: r["Chat"].norm().item() if ok(r) and r["Chat"] is not None else nan,
             "‖−iĈ‖_F")
    axes[0].set_yscale("log"), axes[0].set_title("Size of Ĉ", color=INK)
    for i, g in enumerate(gs):
        y = []
        for gm in gams:
            rb, rt = R["big_beta"][0].get((g, gm)), R["tiny_beta"][0].get((g, gm))
            y.append((rb["Chat"] - rt["Chat"]).norm().item()
                     if ok(rb) and ok(rt) and rb["Chat"] is not None and rt["Chat"] is not None else nan)
        axes[1].plot(gams, y, marker="o", ms=4, color=G_COLORS[i], label=f"g={g}")
    axes[1].set_yscale("log"), axes[1].set_xlabel("γ"), axes[1].set_ylabel("‖Ĉ_trained − Ĉ_untrained‖_F")
    axes[1].set_title("How far training moves Ĉ", color=INK)
    axes[0].legend(frameon=False, ncol=2, fontsize=6), axes[1].legend(frameon=False)
    fig.tight_layout(), fig.savefig(os.path.join(out, "compare_Chat.png"), dpi=130), plt.close(fig)
    cap_activity(R, gs, gams, out)


def cap_activity(R, gs, gams, out):
    nan = float("nan")
    ok = lambda r: r is not None and r["good"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, b in enumerate(BETAS):
        recs = R[b][0]
        for j, (key, label) in enumerate((("active", "fraction of t>0 with cap active"), ("mu_mean", "mean μ over t>0"))):
            ax = axes[i, j]
            M = torch.full((len(gs), len(gams)), nan)
            for a_, g in enumerate(gs):
                for c, gm in enumerate(gams):
                    r = recs.get((g, gm))
                    if ok(r):
                        M[a_, c] = r[key]
            cmap = SEQUENTIAL.copy()
            cmap.set_bad(BAD)
            im = ax.imshow(M, cmap=cmap, origin="lower", aspect="auto",
                           vmin=0, vmax=1 if key == "active" else None)
            for a_ in range(len(gs)):
                for c in range(len(gams)):
                    v = M[a_, c].item()
                    txt, col = ("×", INK2) if math.isnan(v) else (f"{v:.2f}", "#ffffff" if v > 0.6 * (im.norm.vmax or 1) else INK)
                    ax.text(c, a_, txt, ha="center", va="center", fontsize=7, color=col)
            ax.set_xticks(range(len(gams)), gams), ax.set_yticks(range(len(gs)), gs)
            ax.set_xlabel("γ"), ax.set_ylabel("g"), ax.grid(False)
            ax.set_title(f"{label} — {'β=2000' if b == 'big_beta' else 'β=1e-3'}", color=INK)
            plt.colorbar(im, ax=ax)
    fig.suptitle("Cap activity (× = not converged)", color=INK)
    fig.tight_layout(), fig.savefig(os.path.join(out, "cap_activity.png"), dpi=130), plt.close(fig)


def dmft_diff_figure(R, D, gs, gams, out):
    """C_DMFT - C_RNN heatmaps (rows beta, columns g), one figure per gamma; titles give
    the normalised Frobenius norm |C_DMFT - C_RNN|_F / |C_DMFT|_F."""
    for gm in gams:
        fig, axes = plt.subplots(len(BETAS), len(gs), figsize=(3.6 * len(gs), 3.0 * len(BETAS)), squeeze=False)
        for j, b in enumerate(BETAS):
            for i, g in enumerate(gs):
                ax, r, rd = axes[j, i], R[b][0].get((g, gm)), D[b][0].get((g, gm))
                ax.set_title(f"g={g}, {'β=2000' if b == 'big_beta' else 'β=1e-3'}", color=INK)
                if r is None or rd is None or not rd["good"]:
                    bad_panel(ax, rd)
                    continue
                M = rd["C"] - r["C"]
                rel = (M.norm() / rd["C"].norm()).item()
                ax.set_title(ax.get_title() + f"\n‖ΔC‖_F/‖C_DMFT‖_F = {rel:.3f}", color=INK)
                lim = M.abs().max().item() or 1.0
                T = r["t"][-1].item()
                im = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), origin="lower",
                               extent=[0, T, 0, T])
                ax.set_xlabel("t'"), ax.set_ylabel("t"), ax.grid(False)
                plt.colorbar(im, ax=ax, fraction=0.046, label="C_DMFT − C_RNN")
        fig.suptitle(f"C_DMFT − C_RNN, γ={gm}", color=INK)
        fig.tight_layout(), fig.savefig(os.path.join(out, f"C_DMFT_minus_RNN_gamma{gm}.png"), dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/dmft_sweep_p1")
    ap.add_argument("--out", default="plots/dmft_sweep_p=1")
    ap.add_argument("--dmft", default=None,
                    help="DMFT results dir (same layout): also plot C_DMFT - C_RNN for --results")
    a = ap.parse_args()

    R = {b: load(os.path.join(a.results, b)) for b in BETAS}
    gs, gams = R["big_beta"][1], R["big_beta"][2]
    rows = []
    for b in BETAS:
        recs = R[b][0]
        per_beta_figures(recs, gs, gams, os.path.join(a.out, b), next(iter(recs.values()))["beta"])
        for (g, gm), r in sorted(recs.items()):
            rows.append(dict(run=b, beta=r["beta"], g=g, gamma=gm, good=int(r["good"]), status=r["status"],
                             min_eig_C=f"{r['min_eig']:.3e}", align=f"{r['align']:.4f}", PR=f"{r['PR']:.4f}",
                             evC1=f"{r['evC'][0]:.4g}", evC2=f"{r['evC'][1]:.4g}", evC3=f"{r['evC'][2]:.4g}",
                             evChat1=f"{r['evL'][0]:.4g}" if r["Chat"] is not None else "",
                             norm_Chat=f"{r['Chat'].norm():.4g}" if r["Chat"] is not None else "",
                             cap_active_frac=f"{r['active']:.3f}", mu_mean=f"{r['mu_mean']:.4g}",
                             mu_max=f"{r['mu_max']:.4g}", slackness=f"{r['slack']:.1e}",
                             action=f"{r['action']:.6f}"))
    comparison_figures(R, gs, gams, a.out)
    if a.dmft:
        dmft_diff_figure(R, {b: load(os.path.join(a.dmft, b)) for b in BETAS}, gs, gams, a.out)
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)

    # Sanity checks (good points only).
    print("sanity checks:")
    for b in BETAS:
        good = [r for r in R[b][0].values() if r["good"]]
        print(f"  {b}: {len(good)}/{len(R[b][0])} good; max complementary slackness "
              f"{max((r['slack'] for r in good), default='n/a')}; min eig C over good "
              f"{min((r['min_eig'] for r in good), default='n/a')}")
    tiny = R["tiny_beta"][0]
    for g in gs:
        Cs = [tiny[(g, gm)]["C"] for gm in gams if (g, gm) in tiny and tiny[(g, gm)]["good"]]
        if len(Cs) > 1:
            spread = max((C - Cs[0]).abs().max().item() for C in Cs)
            print(f"  tiny_beta g={g}: max |C(γ) - C(γ0)| across γ = {spread:.2e} (should be ~0)")
    print(f"figures + metrics.csv -> {a.out}")


if __name__ == "__main__":
    main()
