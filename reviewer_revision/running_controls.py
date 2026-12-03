"""Offline running controls using the matched windows from the four-speed analysis."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import linalg, signal, stats
from threadpoolctl import threadpool_limits

DEST = Path(__file__).resolve().parent
SOURCE = DEST.parent / "all_speeds"
sys.path.insert(0, str(SOURCE))
from evaluate import (FS, HEAD, SCALP, WINDOW, align, band, check_rls, decode,
                      make_references, paths, read_source, rls_residual, save_csv)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate_subject(subject):
    with threadpool_limits(limits=1):
        source, baseline = paths("ses-05", subject)
        rows = read(DEST.parent / "running_reanalysis" / "subjects" / subject / "predictions.csv")
        eeg, em, _ = read_source(source, "eeg", SCALP, FS)
        imu, im, _ = read_source(source, "imu", HEAD, 128)
        x, _ = align(len(eeg), imu, em, im)
        x = signal.sosfiltfilt(band(.5), x, axis=0)
        eeg = signal.sosfiltfilt(band(.5), eeg, axis=0)
        forward = rls_residual(eeg, x)
        backward = rls_residual(eeg[::-1], x[::-1])
        check_rls(eeg[::-1], x[::-1], backward)
        both = (forward + backward[::-1]) / 2
        refs = make_references()
        bank = [band(lo) for lo in (4, 8, 12, 16, 20)]
        output = []
        for i, row in enumerate(rows):
            start = int(row["eeg_sample_0based"])
            sl = slice(start, start + WINDOW)
            y = eeg[sl]
            inputs = x[sl]
            rms = np.sqrt(np.mean(inputs**2, axis=0))
            z = inputs / np.where(rms > 0, rms, 1.0)
            penalty = 0.1 * WINDOW * np.eye(z.shape[1])
            beta = linalg.solve(z.T @ z + penalty, z.T @ y, assume_a="pos")
            if i in (0, len(rows)-1):
                augmented = np.vstack((z, np.sqrt(0.1 * WINDOW) * np.eye(z.shape[1])))
                reference = linalg.lstsq(augmented, np.vstack((y, np.zeros((z.shape[1], y.shape[1])))))[0]
                np.testing.assert_allclose(beta, reference, atol=1e-9, rtol=1e-9)
                assert decode(forward[sl], bank, refs) == int(row["rls"])
                assert decode(y-inputs@linalg.lstsq(inputs,y)[0], bank, refs) == int(row["ols"])
            row.update(ridge=int(decode(y-z@beta, bank, refs)),
                       bidirectional=int(decode(both[sl], bank, refs)))
            output.append(row)
        return output


if __name__ == "__main__":
    subjects = [r["subject"] for r in read(DEST.parent/"running_reanalysis"/"cohort.csv")
                if r["primary"] == "True"]
    all_rows, participants = [], []
    with ProcessPoolExecutor(2) as pool:
        for subject, rows in zip(subjects, pool.map(evaluate_subject, subjects)):
            all_rows.extend(rows)
            record = dict(subject=subject, windows=len(rows))
            for method in ("ols", "rls", "ridge", "bidirectional"):
                record[method] = 100 * sum(int(r[method]) == int(r["target"]) for r in rows) / len(rows)
            participants.append(record)
            print(subject, len(rows), flush=True)
    assert len(participants) == 15 and len(all_rows) == 4435
    save_csv(DEST/"control_predictions.csv", all_rows)
    save_csv(DEST/"control_participants.csv", participants)
    summary = []
    for method, comparator in (("ridge","ols"), ("bidirectional","rls"), ("bidirectional","ols")):
        a = np.array([r[method] for r in participants])
        delta = a - [r[comparator] for r in participants]
        half = stats.t.ppf(.975,len(a)-1)*stats.sem(delta)
        summary.append(dict(method=method, comparator=comparator, n=len(a), mean=a.mean(),
                            sd=a.std(ddof=1), diff=delta.mean(), lo=delta.mean()-half,
                            hi=delta.mean()+half, higher=sum(delta>0), tied=sum(delta==0),
                            lower=sum(delta<0)))
    save_csv(DEST/"control_summary.csv", summary)
