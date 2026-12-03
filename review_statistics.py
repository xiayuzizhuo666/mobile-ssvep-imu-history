"""Reproduce the running contrast family, mixed-model inference and Figures 2(d) and 3."""

from pathlib import Path
from itertools import combinations
import argparse, csv
import numpy as np
from scipy import stats, linalg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def contrasts(data):
    methods = ["rls", "ols96", "nlms96", "rls6", "ols"]
    cols = {m: np.array([float(r[m]) for r in data]) for m in methods}
    assert len(data) == 15 and len({r["subject"] for r in data}) == 15
    deltas = {a + "-" + b: cols[a] - cols[b] for a, b in combinations(methods, 2)}
    deltas["interaction"] = (cols["rls"] - cols["rls6"]) - (cols["ols96"] - cols["ols"])
    results = []
    for name, d in deltas.items():
        test = stats.ttest_1samp(d, 0)
        ci = test.confidence_interval()
        results.append(
            dict(
                contrast=name,
                n=len(d),
                mean=d.mean(),
                lower=ci.low,
                upper=ci.high,
                t=test.statistic,
                df=len(d) - 1,
                p=test.pvalue,
                dz=d.mean() / d.std(ddof=1),
            )
        )
    order = np.argsort([r["p"] for r in results])
    adjusted = np.minimum(
        1,
        np.maximum.accumulate(
            [results[j]["p"] * (len(order) - i) for i, j in enumerate(order)]
        ),
    )
    for i, j in enumerate(order):
        results[j]["holm"] = adjusted[i]
    return results


def mixed(data, fits):
    data = [r for r in data if r["primary"] == "True"]
    out = []
    for link in ["sub-05", "sub-18"]:
        ref = [r for r in fits if r["linked_running_id"] == link]
        ids = [
            link
            if r["session"] == "ses-05" and r["subject"] == "sub-05"
            else r["subject"]
            for r in data
        ]
        speed = np.array([r["session"] for r in data])
        x = (speed[:, None] == np.unique(speed)).astype(float)
        y = np.array([float(r["rls_pct"]) - float(r["ols_pct"]) for r in data])
        vi = float(ref[0]["random_intercept_variance"])
        ve = float(ref[0]["residual_variance"])
        v = vi * np.equal.outer(ids, ids) + ve * np.eye(len(ids))
        wx = linalg.solve(v, x, assume_a="pos")
        cov = linalg.inv(wx.T @ x)
        beta = cov @ wx.T @ y
        np.testing.assert_allclose(
            beta, [float(r["estimate_rls_minus_ols_pp"]) for r in ref]
        )
        C = np.eye(4)[1:] - np.eye(4)[0]
        delta = C @ beta
        w = delta @ linalg.solve(C @ cov @ C.T, delta)
        for r, b, se in zip(ref, beta, np.sqrt(np.diag(cov))):
            h = stats.norm.ppf(0.975) * se
            out.append(
                dict(
                    link=link,
                    session=r["session"],
                    estimate=b,
                    se=se,
                    lower=b - h,
                    upper=b + h,
                    wald_chi2=w,
                    df=3,
                    p_speed=stats.chi2.sf(w, 3),
                    intercept_var=vi,
                    residual_var=ve,
                )
            )
    return out


def forest(results, path):
    labels = {
        "rls-ols96": "RLS-96 vs OLS-96",
        "rls-nlms96": "RLS-96 vs NLMS-96",
        "rls-rls6": "RLS-96 vs RLS-6",
        "ols96-ols": "OLS-96 vs OLS-6",
        "rls6-ols": "RLS-6 vs OLS-6",
        "interaction": "Estimator × history",
    }
    fig, ax = plt.subplots(figsize=(7.1, 1.62))
    fig.subplots_adjust(left=0.195, right=0.55, bottom=0.25, top=0.84)
    ax.axvline(0, color=".6", ls="--", lw=0.7)
    ax.set_xlim(-13, 21)
    ax.set_ylim(-0.6, 5.7)
    ax.set_yticks(range(5, -1, -1), labels.values(), fontsize=6.8)
    ax.tick_params(length=2, labelsize=7)
    ax.set_xlabel("Paired difference (percentage points)", fontsize=7, labelpad=1)
    for spine in ["top", "left", "right"]:
        ax.spines[spine].set_visible(False)

    def cell(x, y, val, bold=False):
        ax.text(
            x,
            y,
            val,
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold" if bold else "normal",
            clip_on=False,
        )

    headers = [
        (1.25, "Mean [95% CI]"),
        (1.67, "Raw p"),
        (1.94, "Holm p"),
        (2.17, "d$_z$"),
    ]
    for x, val in headers:
        cell(x, 6.25, val, True)
    for y, name in zip(range(5, -1, -1), labels):
        r = next(r for r in results if r["contrast"] == name)
        ax.plot([r["lower"], r["upper"]], [y, y], lw=1.2, color="#276171")
        ax.plot(r["mean"], y, "D", ms=3.6, color="#183642")
        vals = [
            f"{r['mean']:+.2f} [{r['lower']:.2f}, {r['upper']:.2f}]",
            format(r["p"], ".3g"),
            format(r["holm"], ".3g"),
            format(r["dz"], "+.2f"),
        ]
        for (x, _), val in zip(headers, vals):
            cell(x, y, val)
    fig.text(0.02, 0.96, "(d) Running contrasts", fontsize=8, weight="bold")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def duration_figure(rows, path):
    duration = np.array([float(row["seconds"]) for row in rows])
    fig, (accuracy, paired) = plt.subplots(
        2,
        1,
        figsize=(3.45, 2.85),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1]},
    )
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.98, hspace=0.28)
    for method, label, marker, color in [
        ("ols", "OLS-6", "s", "#665346"),
        ("rls", "RLS-96", "o", "#176273"),
    ]:
        accuracy.plot(
            duration,
            [float(r[method]) for r in rows],
            marker=marker,
            color=color,
            lw=1.15,
            ms=4,
            label=label,
        )
    accuracy.set_ylabel("Accuracy (%)", fontsize=8)
    accuracy.set_yticks([30, 40, 50, 60])
    accuracy.legend(frameon=False, loc="upper left", fontsize=7)
    mean, low, high = [
        [float(row[key]) for row in rows] for key in ("diff", "low", "high")
    ]
    paired.axhline(0, color=".55", lw=0.75, ls="--")
    paired.errorbar(
        duration,
        mean,
        yerr=[np.subtract(mean, low), np.subtract(high, mean)],
        fmt="D",
        color="#194856",
        ms=3,
        lw=1.1,
        capsize=3,
    )
    paired.set_ylabel("Difference (pp)", fontsize=8)
    paired.set_xlabel("Decision window (s)", fontsize=8)
    paired.set_xticks(duration, ["0.5", "1.0", "1.5", "2.0"])
    for axis in (accuracy, paired):
        axis.set_xlim(0.37, 2.13)
        axis.tick_params(labelsize=7, length=3)
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archived", action="store_true")
    args = ap.parse_args()
    source = ROOT / "reference_outputs" if args.archived else ROOT
    dest = ROOT / "review_outputs"
    dest.mkdir(exist_ok=True)
    comparisons = contrasts(read(source / "running_reanalysis/ablation/recordings.csv"))
    model = mixed(
        read(source / "all_speeds/participant_accuracy.csv"),
        read(source / "reviewer_revision/mixed_sensitivity.csv"),
    )
    save(dest / "all_running_contrasts.csv", comparisons)
    save(dest / "mixed_inference.csv", model)
    forest(comparisons, dest / "contrast_forest.pdf")
    duration_figure(
        read(source / "running_reanalysis/window_sensitivity.csv"),
        dest / "duration_sensitivity.pdf",
    )
