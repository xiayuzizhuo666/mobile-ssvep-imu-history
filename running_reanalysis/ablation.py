"""Exploratory reference-history ablation on each distinct running recording."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import linalg, signal, stats
from threadpoolctl import threadpool_limits
from analyze import (ROOT, HEAD, SCALP, FS, OFFSETS, WINDOW, read_source, align,
                     band, make_references, decode, save_csv)


def adaptive(eeg, imu, lagged):
    """Pre-update errors. RLS on six axes or NLMS on 16 taps of six axes."""
    errors = np.empty_like(eeg)
    taps = 16 if lagged else 1
    padded = np.pad(imu, ((taps-1, 0), (0, 0)))
    weights = np.zeros((6*taps, eeg.shape[1]))
    covariance = 100*np.eye(6)
    for i, y in enumerate(eeg):
        x = padded[i:i+taps][::-1].reshape(-1)
        errors[i] = y - x @ weights
        if lagged:
            gain = 0.5*x / (1e-8+x@x)
        else:
            px = covariance @ x
            gain = px / (.999+x@px)
            covariance = (covariance - np.outer(gain, px))/.999
            covariance = (covariance + covariance.T)*.5
        weights += np.outer(gain, errors[i])
    return errors


def run(subject):
    with threadpool_limits(limits=1):
        folder = ROOT/'data'/subject
        eeg, em, _ = read_source(folder,'eeg',SCALP,FS)
        imu, im, _ = read_source(folder,'imu',HEAD,128)
        x,_ = align(len(eeg),imu,em,im)
        x = signal.sosfiltfilt(band(.5),x,axis=0)
        eeg = signal.sosfiltfilt(band(.5),eeg,axis=0)
        rls = adaptive(eeg,x,False)
        for i in (127,len(eeg)//2,len(eeg)-1):
            start=max(0,i-40000)
            wt=.999**(np.arange(i-start-1,-1,-1)/2)
            design=np.vstack((x[start:i]*wt[:,None], .1*.999**(i/2)*np.eye(6)))
            response=np.vstack((eeg[start:i]*wt[:,None], np.zeros((6,32))))
            np.testing.assert_allclose(rls[i],eeg[i]-x[i]@linalg.lstsq(design,response)[0],atol=1e-6,rtol=1e-6)
        nlms = adaptive(eeg,x,True)
        lag = np.lib.stride_tricks.sliding_window_view(np.pad(x,((15,0),(0,0))),16,axis=0)
        refs=make_references()
        bank=[band(f) for f in (4,8,12,16,20)]
        rows=[]
        for trial,(onset,target) in enumerate(em,1):
            for offset in OFFSETS:
                start=onset+offset
                sl=slice(start,start+WINDOW)
                design=lag[sl,:,::-1].transpose(0,2,1).reshape(WINDOW,96)
                # Fit by projection onto the left singular vectors: avoids forming
                # unstable coefficients for near-dependent interpolated lag traces.
                u,s,_=linalg.svd(design,full_matrices=False)
                rank=int(np.sum(s > s[0]*WINDOW*np.finfo(float).eps))
                basis=u[:,:rank]
                residual=eeg[sl]-basis@(basis.T@eeg[sl])
                rows.append(dict(subject=subject,trial=trial,start=start,target=target,
                    rank=rank,ols96=decode(residual,bank,refs),rls6=decode(rls[sl],bank,refs),
                    nlms96=decode(nlms[sl],bank,refs)))
        dest=ROOT/'ablation'/subject
        dest.mkdir(parents=True,exist_ok=True)
        save_csv(dest/'windows.csv',rows)
        return subject,len(rows)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize():
    records=[]
    ranks=[]
    for r in load(ROOT/'cohort.csv'):
        if r['primary']!='True':
            continue
        subject=r['subject']
        new=load(ROOT/'ablation'/subject/'windows.csv')
        old=load(ROOT/'subjects'/subject/'predictions.csv')
        assert len(old)==len(new)
        hits=dict.fromkeys(['ols','ols96','rls6','rls','nlms96'],0)
        for x,y in zip(old,new):
            assert x['eeg_sample_0based']==y['start'] and x['target']==y['target'] and x['trial']==y['trial']
            for method in hits:
                hits[method]+=(x|y)[method]==x['target']
            ranks.append(int(y['rank']))
        records.append(dict(subject=subject,windows=len(old),**{k:100*v/len(old) for k,v in hits.items()}))
    assert len(records)==15 and len(ranks)==4435
    save_csv(ROOT/'ablation'/'recordings.csv',records)
    contrasts=[]
    for a,b in [('ols96','ols'),('rls','rls6'),('rls6','ols'),('rls','ols96'),('nlms96','rls')]:
        delta=np.array([r[a]-r[b] for r in records])
        half=stats.t.ppf(.975,len(delta)-1)*stats.sem(delta)
        contrasts.append(dict(first=a,second=b,mean=delta.mean(),low=delta.mean()-half,
                              high=delta.mean()+half,improved=int(sum(delta>0))))
    delta = np.array([(r['rls'] - r['rls6']) - (r['ols96'] - r['ols']) for r in records])
    half = stats.t.ppf(.975, len(delta)-1)*stats.sem(delta)
    contrasts.append(dict(first='RLS lag effect', second='OLS lag effect',
                          mean=delta.mean(), low=delta.mean()-half, high=delta.mean()+half,
                          improved=int(sum(delta>0))))
    save_csv(ROOT/'ablation'/'contrasts.csv',contrasts)
    print({k: np.mean([r[k] for r in records]) for k in hits},'rank',min(ranks),np.median(ranks),max(ranks))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--summary',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.summary:
        summarize()
    else:
        manifest=json.loads((ROOT/'osf_manifest.json').read_text())
        seen=set()
        subjects=[]
        for r in sorted(manifest,key=lambda x:x['subject']):
            signature=tuple(sorted(f['sha256'] for f in r['files'] if f['local'].endswith(('.eeg','.dat','events.tsv'))))
            if signature and signature not in seen:
                subjects.append(r['subject'])
                seen.add(signature)
        assert len(subjects)==15
        with ProcessPoolExecutor(args.workers) as pool:
            for result in pool.map(run,subjects):
                print(result,flush=True)

