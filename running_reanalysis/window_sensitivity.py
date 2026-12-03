"""Four fixed candidate durations with the same five starts per trial, running only."""
import csv
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from scipy import linalg, signal, stats
from threadpoolctl import threadpool_limits
from analyze import ROOT, FS, HEAD, SCALP, TARGETS, OFFSETS, align, read_source, band, decode, rls_residual, save_csv


def ref_bases(n):
    phase=2*np.pi*np.arange(n)[:,None]/FS*np.arange(1,6)
    bases=[]
    for f in TARGETS:
        r=np.column_stack((np.sin(f*phase),np.cos(f*phase)))
        bases.append(linalg.orth(r-r.mean(axis=0)))
    return bases


def process(subject):
    with threadpool_limits(limits=1):
        folder=ROOT/'data'/subject
        eeg,em,_=read_source(folder,'eeg',SCALP,FS)
        imu,im,_=read_source(folder,'imu',HEAD,128)
        x,_=align(len(eeg),imu,em,im)
        eeg,x=[signal.sosfiltfilt(band(.5),v,axis=0) for v in (eeg,x)]
        residual=rls_residual(eeg,x)
        bank=[band(lo) for lo in (4,8,12,16,20)]
        with (ROOT/'subjects'/subject/'predictions.csv').open() as f:
            reference=list(csv.DictReader(f))
        records=[]
        for n in [250,500,750,1000]:
            refs=ref_bases(n)
            hits=np.zeros(2,dtype=int)
            for row in reference:
                start=int(row['eeg_sample_0based'])
                sl=slice(start,start+n)
                y,z=eeg[sl],x[sl]
                if n==750 and float(row['offset_s'])!=0:
                    predictions=[int(row[k]) for k in ('ols','rls')]
                else:
                    ols=y-z@linalg.lstsq(z,y)[0]
                    predictions=[decode(w,bank,refs) for w in (ols,residual[sl])]
                    if n==750:
                        assert predictions==[int(row[k]) for k in ('ols','rls')]
                hits+=np.equal(predictions,int(row['target']))
            records.append(dict(subject=subject,samples=n,windows=len(reference),ols_hits=hits[0],rls_hits=hits[1]))
        return records


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    with (ROOT/'cohort.csv').open() as f:
        ids=[r['subject'] for r in csv.DictReader(f) if r['primary']=='True']
    records=[]
    with ProcessPoolExecutor(args.workers) as ex:
        for group in ex.map(process,ids):
            records.extend(group)
            print(group[0]['subject'],flush=True)
    save_csv(ROOT/'window_sensitivity_recordings.csv',records)
    summary=[]
    for n in (250,500,750,1000):
        sub=[r for r in records if r['samples']==n]
        assert len(sub)==15 and sum(r['windows'] for r in sub)==4435
        ols,rls=[np.array([100*r[k]/r['windows'] for r in sub]) for k in ('ols_hits','rls_hits')]
        diff=rls-ols
        half=stats.t.ppf(.975,len(diff)-1)*stats.sem(diff)
        summary.append(dict(seconds=n/FS,ols=ols.mean(),rls=rls.mean(),diff=diff.mean(),low=diff.mean()-half,high=diff.mean()+half))
    save_csv(ROOT/'window_sensitivity.csv',summary)

