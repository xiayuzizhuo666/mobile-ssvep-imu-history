"""Aggregate equally weighted recordings, verify denominators and matched windows."""
from collections import Counter, defaultdict
import csv
import json

import numpy as np
from scipy.stats import t, ttest_1samp

from evaluate import METHODS, ROOT, RUN, SPEEDS, OFFSETS, LABELS, paths, save_csv


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stats(values):
    x=np.array(values,dtype=float)
    mean=x.mean(); sd=x.std(ddof=1); sem=sd/np.sqrt(len(x))
    ci=t.ppf(.975,len(x)-1)*sem
    return dict(n=len(x),mean=mean,sd=sd,sem=sem,lo=mean-ci,hi=mean+ci)


def holm(family):
    previous=0.
    for i,r in enumerate(sorted(family,key=lambda r:r["p_raw"])):
        previous=max(previous,min(1.,r["p_raw"]*(len(family)-i)))
        r["p_holm"]=previous


def main():
    docs=json.loads((ROOT/"manifest.json").read_text())
    assert len(docs)==96
    members=[]; participants=[]; predictions=[]; icainfo=[]
    seen={}; distinct=defaultdict(set)
    for d in sorted(docs,key=lambda r:(r["session"],r["subject"])):
        session=d["session"]; subject=d["subject"]; speed=SPEEDS[session]
        meta=dict(session=session,speed_m_s=speed,subject=subject)
        directory,result=paths(session,subject)
        if len(d["files"])!=10:
            modalities={f["local"].split("_")[0] for f in d["files"]}
            assert len(d["files"]) in (0,5)
            status="+".join(sorted(modalities))+"_only" if modalities else "absent"
            markers=list(directory.glob("eeg_*events.tsv"))
            trials=len(read_tsv(markers[0])) if markers else 0
            members.append(dict(meta,windows=0,trials=trials,status=status,duplicate_of=""))
            continue
        assert len(d["files"])==10
        signature=tuple(next(f["sha256"] for f in d["files"] if f["local"].startswith(m+"_") and f["local"].endswith(s))
                        for m,s in [("eeg","_eeg.eeg"),("imu","_imu.dat"),("eeg","_events.tsv"),("imu","_events.tsv")])
        dup=seen.get(signature)
        if dup:
            assert dup[0]==session
            for mod in ("eeg","imu"):
                other=paths(*dup)[0]
                hdr=next(directory.glob(mod+"*vhdr")).read_bytes().replace(subject.encode(),b"sub-XX")
                assert hdr==next(other.glob(mod+"*vhdr")).read_bytes().replace(dup[1].encode(),b"sub-XX")
        else:
            seen[signature]=(session,subject)
            distinct[session].add(subject)
        markers=read_tsv(next(directory.glob("eeg_*events.tsv")))
        data=read(result/"predictions.csv")
        qa=json.loads((result/"audit.json").read_text())
        trials=len(markers)
        assert len(data)==5*trials==qa["windows"]
        for i,marker in enumerate(markers):
            chunk=data[5*i:5*i+5]
            assert all(r["subject"]==subject and r["session"]==session and int(r["trial"])==i+1 and r["target"]==marker["value"] for r in chunk)
            starts=np.array([int(r["eeg_sample_0based"]) for r in chunk])
            assert abs(starts[0]-(int(marker["onset"])-1))<=1 and np.array_equal(starts-starts[0],OFFSETS)
            assert all(int(r[m]) in LABELS or (m=="fastica" and qa["ica_rank"]==qa["ica_removed"] and int(r[m])==0) for r in chunk for m in METHODS)
        counts={m:sum(r[m]==r["target"] for r in data) for m in METHODS}
        members.append(dict(meta,windows=len(data),trials=trials,status="duplicate" if dup else "primary",duplicate_of=dup[1] if dup else ""))
        row=dict(meta,windows=len(data),trials=trials,primary=not bool(dup))
        for m in METHODS:
            row[m+"_hits"]=counts[m]
            row[m+"_pct"]=counts[m]*100/len(data)
        participants.append(row)
        predictions.extend(data)
        icainfo.append(dict(meta,rank=qa["ica_rank"],removed=qa["ica_removed"],iterations=qa["ica_iterations"],
                            converged=qa["ica_converged"],seed=qa["ica_seed"],primary=not bool(dup),
                            max_rls_check=max(qa["rls_direct_relative_errors"])))
    save_csv(ROOT/"cohort.csv",members)
    save_csv(ROOT/"window_predictions.csv",predictions)
    save_csv(ROOT/"participant_accuracy.csv",participants)
    save_csv(ROOT/"ica_audit.csv",icainfo)
    common=set.intersection(*distinct.values())
    groups=[]; pairs=[]
    for sess,sp in SPEEDS.items():
        rows=[r for r in participants if r["session"]==sess]
        converged={r["subject"] for r in icainfo if r["session"]==sess and r["converged"] and r["primary"]}
        for scope,sample in [("all_ids",rows),("unique",[r for r in rows if r["primary"]]),
                             ("common",[r for r in rows if r["subject"] in common and r["primary"]]),
                             ("ica_converged",[r for r in rows if r["subject"] in converged])]:
            for m in METHODS:
                groups.append(dict(session=sess,speed_m_s=sp,cohort=scope,method=m,
                                   windows=sum(r["windows"] for r in sample),**stats([r[m+"_pct"] for r in sample])))
            if scope=="unique":
                for m in METHODS:
                    if m=="ols":continue
                    delta=np.array([100*(r["ols_hits"]-r[m+"_hits"])/r["windows"] for r in sample])
                    pairs.append(dict(session=sess,speed_m_s=sp,comparison="ols-"+m,**stats(delta),
                                      higher=int(sum(delta>0)),tied=int(sum(delta==0)),lower=int(sum(delta<0)),
                                      p_raw=ttest_1samp(delta,0).pvalue,p_holm=""))
    holm([r for r in pairs if r["speed_m_s"]>0])
    save_csv(ROOT/"group_accuracy.csv",groups)
    save_csv(ROOT/"paired_comparisons.csv",pairs)
    # Original running estimates must match the new aggregation.
    existing=read(RUN/"group_accuracy.csv")
    for m in ("fbcca","ols","rls"):
        a=next(float(r["mean"]) for r in existing if r["cohort"]=="unique_recordings" and r["method"]==m)
        b=next(r["mean"] for r in groups if r["cohort"]=="unique" and r["method"]==m and r["session"]=="ses-05")
        assert abs(a-b)<1e-10
    for r in groups:
        if r["cohort"]=="unique":print(r["session"],r["method"],r["n"],r["windows"],round(r["mean"],2),round(r["sd"],2))


def read_tsv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream,delimiter="\t"))


def timing(name="replay"):
    data=read(ROOT/(name+"_decisions.csv"))
    if name=="replay":
        calibration=json.loads((ROOT/"replay_calibration.json").read_text())
        startup=[]
        for fit in calibration:
            session=fit["session"]
            ready=fit["calibration_span_s"]*1000+fit["calibration_ms"]
            sample=[r for r in data if r["session"]==session and r["method"]=="fastica"]
            startup.append(dict(session=session,subject=fit["subject"],prefix_s=fit["calibration_span_s"],
                                fit_ms=fit["calibration_ms"],converged=fit["ica_converged"],
                                ready_ms_from_first_stimulus=ready,scheduled_windows=len(sample),
                                packets_due_before_ready=sum(float(r["packet_due_ms"])<ready for r in sample)))
        save_csv(ROOT/"ica_startup.csv",startup)
    output=[]
    accuracy=[]
    for m in METHODS:
        selected=[r for r in data if r["method"]==m]
        for session in sorted({r["session"] for r in selected}):
            sample=[r for r in selected if r["session"]==session]
            correct=sum(r["prediction"]==r["target"] for r in sample)
            accuracy.append(dict(session=session,method=m,n=len(sample),correct=correct,
                                 accuracy_pct=correct*100/len(sample)))
        intervals=[]; first=[]
        trials=defaultdict(list)
        for r in selected:
            trials[(r["session"],r["trial"])].append(r)
        for rs in trials.values():
            assert len(rs)==5 and int(rs[0]["first"])==1
            first.append(1500+float(rs[0]["after_window_ms"]))
            intervals.extend(np.diff([float(r["output_ms"]) for r in rs]))
        for field,values in [("final_packet_service_ms",[float(r["service_ms"]) for r in selected]),
                             ("packet_wait_ms",[float(r["packet_wait_ms"]) for r in selected]),
                             ("queue_ms",[float(r["backlog_ms"]) for r in selected]),
                             ("after_window_ms",[float(r["after_window_ms"]) for r in selected]),
                             ("first_output_ms",first),("update_interval_ms",intervals)]:
            output.append(dict(method=m,metric=field,n=len(values),median=np.median(values),
                               p95=np.quantile(values,.95),maximum=max(values)))
    save_csv(ROOT/(name+"_latency.csv"),output)
    save_csv(ROOT/(name+"_accuracy.csv"),accuracy)


if __name__=="__main__":
    main()
    if (ROOT/"replay_decisions.csv").exists():timing()
    if (ROOT/"paced_decisions.csv").exists():timing("paced")
