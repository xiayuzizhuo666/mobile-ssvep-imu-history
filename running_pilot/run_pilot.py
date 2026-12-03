"""Offline reconstruction on Lee et al. OSF r7s9b, sourcedata/sub-01/ses-05.

Dependencies: numpy, scipy, threadpoolctl. Input copies are prefixed eeg_ / imu_.
Common filter: fourth-order Chebyshev-I prototype, 1 dB ripple, 0.5-40 Hz.
Same filter design for FBCCA (8 poles per band), offline forward/backward,
default SciPy odd padding. Use all 32 scalp channels, including flagged ones,
with no rereferencing or bad-channel interpolation. New implementation choices.
"""
from pathlib import Path
import configparser
import csv
import re

import numpy as np
from scipy import linalg, signal
from threadpoolctl import threadpool_limits
from stable_rls import rls_residual


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sub-01"
FS = 500
TARGETS = (60 / 11, 60 / 7, 12)
LABELS = np.array([11, 12, 13])
WINDOW = 750
HOP = 375
SCALP = "Fp1 Fp2 AFz F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 C3 Cz C4 CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split()
HEAD = "HaccX HaccY HaccZ HgyroX HgyroY HgyroZ".split()


def load_recording(modality, channels, rate, extension):
    base = f"{modality}_sub-01_ses-05_task-SSVEP_"
    header = (DATA / (base + modality + ".vhdr")).read_text(encoding="latin1")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(header[header.index("[Common Infos]"):])
    info = cfg["Common Infos"]
    assert info["DataOrientation"] == "MULTIPLEXED"
    assert cfg["Binary Infos"]["BinaryFormat"] == "INT_16"
    assert cfg["Binary Infos"]["UseBigEndianOrder"] == "NO"
    assert 1e6 / float(info["SamplingInterval"]) == rate
    entries = [entry.split(",") for entry in cfg["Channel Infos"].values()]
    names = [entry[0] for entry in entries]
    indices = [names.index(name) for name in channels]
    data = np.fromfile(DATA / (base + modality + extension), dtype="<i2")
    data = data.reshape(int(info["DataPoints"]), int(info["NumberOfChannels"]))
    samples = data[:, indices] * np.array([float(entries[i][2]) for i in indices])
    markers = (DATA / (base + modality + ".vmrk")).read_text(encoding="latin1")
    events = [(int(pos) - 1, int(code)) for code, pos in re.findall(
        r"=Stimulus,S\s*(\d+),(\d+),", markers)]
    with (DATA / (base + "events.tsv")).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    # The EEG TSV differs from its native acquisition marker by one sample
    # on trials 53 and 54. Use the BrainVision marker as the onset.
    assert len(events) == len(rows)
    for (position, label), row in zip(events, rows):
        assert int(row["value"]) == label
        assert abs(int(row["onset"]) - 1 - position) <= 1
    assert all(float(row["duration"]) == 5 for row in rows)
    return samples, np.array(events)


def band(low):
    return signal.cheby1(4, 1, [low, 40], fs=FS, btype="bandpass", output="sos")


def make_references():
    time = np.arange(WINDOW) / FS
    bases = []
    for frequency in TARGETS:
        phases = 2 * np.pi * frequency * time[:, None] * np.arange(1, 6)
        ref = np.column_stack([np.sin(phases), np.cos(phases)])
        bases.append(linalg.orth(ref - ref.mean(axis=0)))
    return bases


def decode(window, bands, refs):
    scores = np.zeros(len(TARGETS))
    for j, sos in enumerate(bands, start=1):
        filtered = signal.sosfiltfilt(sos, window, axis=0)
        basis = linalg.orth(filtered - filtered.mean(axis=0))
        for k, ref in enumerate(refs):
            rho = linalg.svdvals(basis.T @ ref)[0]
            scores[k] += (j ** -1.25 + 0.25) * rho ** 2
    return LABELS[np.argmax(scores)]


def main():
    eeg, em = load_recording("eeg", SCALP, FS, ".eeg")
    imu, im = load_recording("imu", HEAD, 128, ".dat")
    assert np.array_equal(em[:, 1], im[:, 1])
    assert np.array_equal(np.unique(em[:, 1], return_counts=True)[1], [20]*3)
    # Report the mismatch with nominal rates after first-trigger alignment.
    eeg_seconds = (np.arange(len(eeg)) - em[0, 0]) / FS
    imu_seconds = (np.arange(len(imu)) - im[0, 0]) / 128
    skew = np.max(np.abs(eeg_seconds[em[:, 0]] - imu_seconds[im[:, 0]]))
    assert np.all(np.diff(im[:, 0]) > 0) and np.all(np.diff(em[:, 0]) > 0)
    # Piecewise-linear clock mapping between paired hardware triggers;
    # extend outside them using the nominal sample-rate ratio.
    target_clock = np.interp(imu_seconds, imu_seconds[im[:, 0]], eeg_seconds[em[:, 0]])
    before = imu_seconds < imu_seconds[im[0, 0]]
    after = imu_seconds > imu_seconds[im[-1, 0]]
    target_clock[before] = imu_seconds[before]
    target_clock[after] = eeg_seconds[em[-1, 0]] + imu_seconds[after] - imu_seconds[im[-1, 0]]
    assert np.all(np.diff(target_clock) > 0)
    aligned = np.column_stack([np.interp(eeg_seconds, target_clock, axis) for axis in imu.T])
    eeg = signal.sosfiltfilt(band(.5), eeg, axis=0)
    aligned = signal.sosfiltfilt(band(.5), aligned, axis=0)
    rls = rls_residual(eeg, aligned)
    refs = make_references()
    bands = [band(low) for low in [4, 8, 12, 16, 20]]
    rows = []
    for trial, (onset, label) in enumerate(em, start=1):
        assert onset + 5 * FS <= len(eeg)
        for offset in range(0, 5 * FS - WINDOW + 1, HOP):
            start = onset + offset
            block = slice(start, start + WINDOW)
            y, x = eeg[block], aligned[block]
            clean = y - x @ linalg.lstsq(x, y)[0]
            predictions = [decode(w, bands, refs) for w in [y, clean, rls[block]]]
            rows.append((trial, offset / FS, start, label, *predictions))
    assert len(rows) == 300
    with (ROOT / "sub-01_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", "offset_s", "eeg_sample_0based", "target", "fbcca", "ols", "rls"])
        writer.writerows(rows)
    results = np.array(rows)
    print(f"trial_count={len(em)}, max_clock_skew_ms={1000*skew:.3f}")
    for col, method in enumerate(["FBCCA", "OLS", "RLS"], start=4):
        print(method, np.sum(results[:, col] == results[:, 3]), "/", len(rows))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
