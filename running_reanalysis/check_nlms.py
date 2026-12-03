"""Compare pre-update NLMS residuals against an independent block solve on real inputs."""

import argparse, csv
from pathlib import Path
import numpy as np
from scipy import linalg, signal
from threadpoolctl import threadpool_limits
from ablation import adaptive
from analyze import read_source, align, band, FS, HEAD, SCALP, ROOT, save_csv


def check(eeg, imu):
    e = adaptive(eeg, imu, True)
    design = np.column_stack(
        [np.pad(imu, ((lag, 0), (0, 0)))[: len(imu)] for lag in range(16)]
    )
    weights = np.zeros((96, eeg.shape[1]))
    chunks = []
    for i in range(0, len(eeg), 64):
        x = design[i : i + 64]
        step = 0.5 / (1e-8 + (x * x).sum(axis=1))
        lower = np.eye(len(x)) + np.tril((x @ x.T) * step[None, :], -1)
        innovation = linalg.solve_triangular(
            lower, eeg[i : i + 64] - x @ weights, lower=True, unit_diagonal=True
        )
        weights += x.T @ (step[:, None] * innovation)
        chunks.append(innovation)
    assert np.isfinite(e).all()
    return linalg.norm(e - np.vstack(chunks)) / linalg.norm(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    file = ROOT / "ablation/recordings.csv"
    if not file.exists():
        file = (
            ROOT.parent / "reference_outputs/running_reanalysis/ablation/recordings.csv"
        )
    with file.open() as f:
        members = list(csv.DictReader(f))
    rows = []
    with threadpool_limits(limits=1):
        for row in members:
            folder = args.data / row["subject"]
            eeg, em, _ = read_source(folder, "eeg", SCALP, FS)
            imu, im, _ = read_source(folder, "imu", HEAD, 128)
            x, _ = align(len(eeg), imu, em, im)
            y, x = [signal.sosfiltfilt(band(0.5), v, axis=0)[:1024] for v in (eeg, x)]
            err = check(y, x)
            assert err < 1e-10
            rows.append(
                dict(subject=row["subject"], samples=len(x), relative_error=err)
            )
    dest = ROOT.parent / "review_outputs"
    dest.mkdir(exist_ok=True)
    save_csv(dest / "nlms_check.csv", rows)
    print("Maximum relative error:", max(r["relative_error"] for r in rows))
