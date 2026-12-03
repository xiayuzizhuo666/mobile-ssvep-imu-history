"""Running reanalysis. Run fetch.py first, then this script in the pilot environment."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import configparser
import csv
import json
import re
import sys

import numpy as np
from scipy import linalg, signal
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "running_pilot"))
from stable_rls import lag_differences, rls_residual, tap_basis
from run_pilot import (SCALP, HEAD, FS, WINDOW, HOP, LABELS, TARGETS, band,
                       decode, make_references)

LENGTH = 5 * FS
OFFSETS = tuple(range(0, LENGTH - WINDOW + 1, HOP))
USED = OFFSETS[-1] + WINDOW
METHODS = ("fbcca", "ols", "rls", "trial_fbcca", "trial_ols", "trial_frozen")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_source(directory, name, channels, rate):
    files = {p.suffix: p for p in directory.glob(name + "_*") if p.suffix != ".tsv"}
    header = files[".vhdr"].read_text(encoding="latin1")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(header[header.index("[Common Infos]"):])
    meta, binary = cfg["Common Infos"], cfg["Binary Infos"]
    assert meta["DataOrientation"] == "MULTIPLEXED" and binary["BinaryFormat"] == "INT_16"
    assert binary["UseBigEndianOrder"] == "NO" and 1e6 / float(meta["SamplingInterval"]) == rate
    entries = [entry.split(",") for entry in cfg["Channel Infos"].values()]
    names = [entry[0] for entry in entries]
    ix = [names.index(ch) for ch in channels]
    with next(directory.glob(name + "_*channels.tsv")).open() as stream:
        channel_rows = {r["name"]: r for r in csv.DictReader(stream, delimiter="\t")}
    if name == "imu":
        assert [channel_rows[ch]["units"] for ch in HEAD] == ["m/s^2"]*3 + ["rad/s"]*3
    path = files[".dat"] if ".dat" in files else files[".eeg"]
    shape = (int(meta["DataPoints"]), int(meta["NumberOfChannels"]))
    assert path.stat().st_size == np.prod(shape) * 2
    raw = np.memmap(path, dtype="<i2", mode="r", shape=shape)
    samples = raw[:, ix] * np.array([float(entries[i][2]) for i in ix])
    markers = files[".vmrk"].read_text(encoding="latin1")
    events = np.array([(int(p)-1, int(c)) for c, p in re.findall(r"=Stimulus,S\s*(\d+),(\d+),", markers)])
    with next(directory.glob(name + "_*events.tsv")).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert np.array_equal(events[:, 1], [int(r["value"]) for r in rows])
    assert all(float(r["duration"]) == 5 for r in rows)
    assert np.max(np.abs(events[:,0] - [int(r["onset"])-1 for r in rows])) <= 1
    return samples, events, [ch for ch in channels if channel_rows[ch]["status"] == "bad"]


def align(eeg_len, imu, em, im):
    assert np.array_equal(em[:, 1], im[:, 1])
    assert np.all(np.diff(im[:, 0]) > 0) and np.all(np.diff(em[:, 0]) >= LENGTH)
    et = (np.arange(eeg_len)-em[0,0])/FS
    it = (np.arange(len(imu))-im[0,0])/128
    etrig, itrig = et[em[:,0]], it[im[:,0]]
    target = np.interp(it, itrig, etrig)
    target[it < itrig[0]] = it[it < itrig[0]]
    target[it > itrig[-1]] = etrig[-1] + it[it > itrig[-1]] - itrig[-1]
    assert np.all(np.diff(target) > 0)
    assert et[em[0,0]] >= target[0] and et[em[-1,0]+LENGTH-1] <= target[-1]
    return np.column_stack([np.interp(et, target, a) for a in imu.T]), max(abs(etrig-itrig))*1000


def check_rls(eeg, imu, cleaned):
    """Check pre-update errors against direct exponentially weighted ridge fits.

    Forty thousand previous samples span 80 seconds; older weights < 5e-18.
    Fit by least squares on the weighted design (no inverse covariance updates).
    """
    taps, decay, delta = 16, .999, .01
    padded = np.pad(imu, ((taps-1,0),(0,0)))
    design = np.lib.stride_tricks.sliding_window_view(padded, taps, axis=0)
    errors = []
    for t in [127, len(eeg)//2, len(eeg)-1]:
        start = max(0,t-40000)
        if t == 127:
            x = design[start:t+1,:,::-1].transpose(0,2,1).reshape(t+1-start,-1)
            penalty = np.eye(x.shape[1])
        else:
            x = lag_differences(padded,start,t+1)
            penalty = tap_basis()
        scale = decay ** (np.arange(t-start-1,-1,-1)/2)
        reg = penalty * np.sqrt(delta * decay**t)
        a = np.vstack((x[:-1]*scale[:,None], reg))
        b = np.vstack((eeg[start:t]*scale[:,None], np.zeros((x.shape[1],eeg.shape[1]))))
        expected = eeg[t] - x[-1] @ linalg.lstsq(a,b)[0]
        err = np.linalg.norm(expected-cleaned[t]) / max(1,np.linalg.norm(expected))
        errors.append(float(err))
    assert max(errors) < 1e-4, errors
    return errors


def stratified_folds(labels):
    gen = np.random.default_rng(20261120)
    folds = np.full(len(labels),-1)
    for label in LABELS:
        indices = gen.permutation(np.flatnonzero(labels == label))
        for fold, ii in enumerate(np.array_split(indices,5)):
            folds[ii] = fold
    assert min(folds) == 0
    return folds


def run_subject(directory):
    subject = directory.name
    eeg, em, bad_eeg = read_source(directory,"eeg",SCALP,FS)
    imu, im, bad_imu = read_source(directory,"imu",HEAD,128)
    assert np.array_equal(np.unique(em[:,1]), LABELS)
    aligned, skew = align(len(eeg),imu,em,im)
    assert em[-1,0]+LENGTH <= len(eeg)
    labels = em[:,1]
    folds = stratified_folds(labels)
    sos = band(.5)
    trial_y = np.array([signal.sosfiltfilt(sos,eeg[s:s+LENGTH],axis=0) for s in em[:,0]])
    trial_x = np.array([signal.sosfiltfilt(sos,aligned[s:s+LENGTH],axis=0) for s in em[:,0]])
    eeg = signal.sosfiltfilt(sos,eeg,axis=0)
    aligned = signal.sosfiltfilt(sos,aligned,axis=0)
    rls = rls_residual(eeg,aligned)
    errors = check_rls(eeg,aligned,rls)
    weights = []
    for fold in range(5):
        train = folds != fold
        weights.append(linalg.lstsq(trial_x[train].reshape(-1,len(HEAD)),trial_y[train].reshape(-1,len(SCALP)))[0])
    refs = make_references()
    bands = [band(lo) for lo in [4,8,12,16,20]]
    rows = []
    oz = SCALP.index("Oz")
    amplitude_methods = METHODS[3:]
    traces = np.zeros((len(em),len(amplitude_methods),USED))
    overlap = np.zeros(USED)
    for offset in OFFSETS:
        overlap[offset:offset+WINDOW] += 1
    for i,(onset,label) in enumerate(em):
        for offset in OFFSETS:
            sl = slice(offset,offset+WINDOW)
            cont = slice(onset+offset,onset+offset+WINDOW)
            y, x = eeg[cont], aligned[cont]
            ty, tx = trial_y[i,sl], trial_x[i,sl]
            blocks = [y, y-x@linalg.lstsq(x,y)[0],rls[cont],ty,
                      ty-tx@linalg.lstsq(tx,ty)[0],ty-tx@weights[folds[i]]]
            for j,w in enumerate(blocks[3:]):
                traces[i,j,sl] += w[:,oz]/overlap[sl]
            row = dict(subject=subject, trial=i+1, fold=folds[i]+1, offset_s=offset/FS,
                       eeg_sample_0based=onset+offset, target=label)
            row.update({m:decode(w,bands,refs) for m,w in zip(METHODS,blocks)})
            rows.append(row)
    amplitudes = []
    time = np.arange(USED)/FS
    for label,f in zip(LABELS,TARGETS):
        basis = np.column_stack((np.ones(USED),np.sin(2*np.pi*f*time),np.cos(2*np.pi*f*time)))
        coeff = linalg.lstsq(basis,traces[labels==label].mean(axis=0).T)[0]
        amplitudes.append(dict(subject=subject,label=label,frequency_hz=f,
                               **dict(zip(amplitude_methods,np.hypot(coeff[1],coeff[2])))))
    dest = ROOT / "subjects" / subject
    dest.mkdir(parents=True,exist_ok=True)
    save_csv(dest/"predictions.csv",rows)
    save_csv(dest/"oz_amplitude_uv.csv",amplitudes)
    audit = dict(subject=subject, trial_counts={str(k):int(sum(labels==k)) for k in LABELS},
                 windows=len(rows), bad_scalp=bad_eeg,bad_head_imu=bad_imu,
                 pre_alignment_max_skew_ms=skew, rls_direct_relative_errors=errors)
    (dest/"audit.json").write_text(json.dumps(audit,indent=2))
    return subject, [sum(r[m]==r["target"] for r in rows) for m in METHODS]


def worker(path):
    with threadpool_limits(limits=1):
        return run_subject(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subjects", nargs="*")
    parser.add_argument("--workers",default=2,type=int)
    args = parser.parse_args()
    directories = sorted((ROOT/"data").glob("sub-*"))
    inputs = [d for d in directories if (not args.subjects or d.name in args.subjects)
              and (d/"manifest.json").is_file() and json.loads((d/"manifest.json").read_text())["files"]]
    assert inputs
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(worker,d):d for d in inputs}
        failures = {}
        for task in as_completed(tasks):
            try:
                print(task.result(),flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                failures[tasks[task].name] = repr(e)
        if failures:
            sys.exit(str(failures))
