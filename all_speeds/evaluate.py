"""Fixed offline comparators. Reuse verified running predictions on the same windows."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import csv
import json
import sys
import time
import traceback
import warnings

import numpy as np
from scipy import linalg, signal
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from download import ROOT, RUN
from analyze import (FS, HEAD, LABELS, LENGTH, OFFSETS, SCALP, WINDOW, align, band,
                     check_rls, decode, make_references, read_source, rls_residual, save_csv)

METHODS = ("fbcca","bp","fastica","ols","rls")
SPEEDS = {"ses-02":0.0,"ses-03":0.8,"ses-04":1.6,"ses-05":2.0}
BP = signal.cheby1(4,1,[2,30],btype="bandpass",fs=FS,output="sos")


def ica_channels(eeg, calibration=False):
    # Fixed-size unlabeled fit distributed across the recording; spectral rejection
    # uses full-rate components. Keep the numerical rank of the fit data.
    rng=np.random.default_rng(20261120)
    subset=eeg[np.sort(rng.choice(len(eeg),8192,replace=False))]
    rank=np.linalg.matrix_rank(subset-subset.mean(axis=0))
    for seed,limit in [(0,300),(1,600)]:
        model=FastICA(n_components=int(rank),algorithm="parallel",fun="logcosh",
                      whiten="unit-variance",random_state=seed,tol=.001,max_iter=limit)
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always",ConvergenceWarning)
            model.fit(subset)
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in messages)
        if converged:
            break
    src=model.transform(eeg)
    ratios=[]
    for trace in src.T:
        freq,power=signal.welch(trace,fs=FS,nperseg=1000,noverlap=500)
        ratios.append(float(power[(freq>=1)&(freq<=10)].sum()/power[(freq>=1)&(freq<=40)].sum()))
    keep=np.array(ratios)<=.70
    assert np.isfinite(ratios).all()
    # CCA is invariant to a full-column-rank spatial back-projection of the
    # retained components. Decoding these coordinates preserves the reduced rank.
    assert np.linalg.matrix_rank(model.mixing_[:,keep])==keep.sum() if keep.any() else True
    audit=dict(ica_rank=int(rank),ica_removed=int(sum(~keep)),
               ica_iterations=int(model.n_iter_),ica_converged=converged,
               ica_seed=seed,ica_ratios=ratios)
    if calibration:
        return model,keep,audit
    return src[:,keep],audit


def paths(session,subject):
    data=(RUN/"data"/subject if session=="ses-05" else ROOT/"data"/session/subject)
    return data,ROOT/"sessions"/session/subject


def run(session,subject):
    directory,dest=paths(session,subject)
    eeg,em,bad=read_source(directory,"eeg",SCALP,FS)
    bp=signal.sosfiltfilt(BP,eeg,axis=0)
    eeg=signal.sosfiltfilt(band(.5),eeg,axis=0)
    assert np.array_equal(np.unique(em[:,1]),LABELS) and em[-1,0]+LENGTH<=len(eeg)
    ica,qa=ica_channels(eeg)
    if session=="ses-05":
        with (RUN/"subjects"/subject/"predictions.csv").open() as stream:
            old={int(r["eeg_sample_0based"]):r for r in csv.DictReader(stream)}
        oldqa=json.loads((RUN/"subjects"/subject/"audit.json").read_text())
        qa.update({k:oldqa[k] for k in ("pre_alignment_max_skew_ms","rls_direct_relative_errors")})
    else:
        imu,im,_=read_source(directory,"imu",HEAD,128)
        x,skew=align(len(eeg),imu,em,im)
        x=signal.sosfiltfilt(band(.5),x,axis=0)
        rls=rls_residual(eeg,x)
        qa.update(pre_alignment_max_skew_ms=float(skew),rls_direct_relative_errors=check_rls(eeg,x,rls))
    filters=[band(lo) for lo in [4,8,12,16,20]]
    refs=make_references()
    rows=[]
    for trial,(onset,label) in enumerate(em,1):
        for offset in OFFSETS:
            start=int(onset+offset)
            sl=slice(start,start+WINDOW)
            row=dict(session=session,subject=subject,trial=trial,target=int(label),eeg_sample_0based=start)
            row["bp"]=int(decode(bp[sl],filters,refs))
            row["fastica"]=int(decode(ica[sl],filters,refs)) if ica.shape[1] else 0
            if session=="ses-05":
                prev=old[start]
                assert int(prev["target"])==label and int(prev["trial"])==trial
                row.update({m:int(prev[m]) for m in ("fbcca","ols","rls")})
            else:
                y,ix=eeg[sl],x[sl]
                for m,data in [("fbcca",y),("ols",y-ix@linalg.lstsq(ix,y)[0]),("rls",rls[sl])]:
                    row[m]=int(decode(data,filters,refs))
            rows.append(row)
    qa.update(subject=subject,session=session,trial_count=len(em),windows=len(rows),flagged_eeg=bad)
    dest.mkdir(parents=True,exist_ok=True)
    save_csv(dest/"predictions.csv",rows)
    (dest/"audit.json").write_text(json.dumps(qa,indent=2))
    return session,subject,len(rows),qa["ica_converged"]


def worker(key):
    with threadpool_limits(limits=1):
        return run(*key)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    attempted=set()
    failures={}
    with ProcessPoolExecutor(args.workers) as pool:
        active={}
        while True:
            manifests=list((ROOT/"data").glob("ses-*/sub-*/manifest.json"))+list((RUN/"data").glob("sub-*/manifest.json"))
            queue=[]
            for file in sorted(manifests):
                doc=json.loads(file.read_text())
                key=(doc["session"],doc["subject"])
                if key in attempted or len(doc["files"])!=10 or (paths(*key)[1]/"audit.json").exists():
                    continue
                queue.append(key)
            for key in queue[:args.workers-len(active)]:
                attempted.add(key)
                active[pool.submit(worker,key)]=key
            if active:
                done,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                for task in done:
                    key=active.pop(task)
                    try:
                        print(task.result(),flush=True)
                    except Exception as exc:
                        failures[key]=repr(exc)
                        traceback.print_exc()
            elif (ROOT/"manifest.json").exists():
                break
            else:
                time.sleep(3)
    if failures:
        sys.exit(str(failures))
