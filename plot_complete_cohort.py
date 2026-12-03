"""Plot the observed RLS-96 minus OLS-6 differences for primary complete cases."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SPEEDS = (0.0, 0.8, 1.6, 2.0)


def paired_differences(path):
    by_subject = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["primary"] != "True":
                continue
            speed = float(row["speed_m_s"])
            values = by_subject[row["subject"]]
            if speed in values:
                raise ValueError(f"Duplicate primary row: {row['subject']}, {speed}")
            values[speed] = 100 * (int(row["rls_hits"]) - int(row["ols_hits"])) / int(row["windows"])
    complete = {key: [v[s] for s in SPEEDS] for key, v in sorted(by_subject.items()) if set(v) == set(SPEEDS)}
    if len(complete) != 14:
        raise ValueError(f"Unexpected complete cohort size: {len(complete)}")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", action="store_true", help="Use the shipped reference outputs")
    args = parser.parse_args()
    source = ROOT / "reference_outputs" if args.archived else ROOT
    dest = ROOT / "review_outputs"
    dest.mkdir(exist_ok=True)
    paired = paired_differences(source / "all_speeds/participant_accuracy.csv")
    with (dest / "complete_cohort_differences.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", *[f"rls_minus_ols_pp_at_{s:.1f}_m_s" for s in SPEEDS]])
        writer.writerows([sub, *values] for sub, values in paired.items())

    values = np.array(list(paired.values()))
    means = values.mean(axis=0)
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(3.42, 2.55))
    fig.subplots_adjust(left=.16, bottom=.19, top=.96, right=.96)
    ax.axhline(0, color=".45", linestyle="--", linewidth=.7)
    individual, = ax.plot(SPEEDS, values[0], color=".68", marker=".", markersize=3, linewidth=.65)
    for row in values[1:]:
        ax.plot(SPEEDS, row, color=".68", marker=".", markersize=3, linewidth=.65)
    mean, = ax.plot(SPEEDS, means, color="#155964", marker="D", markersize=4, linewidth=1.7)
    ax.legend([individual, mean], ["Participant", "Mean"], loc="upper left", frameon=False, fontsize=7)
    ax.set_xticks(SPEEDS, ["0", "0.8", "1.6", "2.0"])
    ax.set_xlabel("Treadmill speed (m/s)", fontsize=8)
    ax.set_ylabel("RLS-96 minus OLS-6 (pp)", fontsize=8)
    ax.tick_params(labelsize=7, length=3)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(dest / "complete_cohort.pdf")
    plt.close(fig)
    print("Means (pp):", means, "positive differences:", (values > 0).sum(axis=0))


if __name__ == "__main__":
    main()

