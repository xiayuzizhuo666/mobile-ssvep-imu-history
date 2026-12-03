"""Rebuild participant-level and group summaries directly from saved held-out predictions."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import t, ttest_1samp
from analyze import ROOT, METHODS, LABELS, OFFSETS, FS, save_csv


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def describe(x):
    x = np.array(x, dtype=float)
    n = len(x)
    mean = np.mean(x)
    sd = np.std(x,ddof=1)
    sem = sd/np.sqrt(n)
    width = t.ppf(.975,n-1)*sem
    return dict(n=n,mean=mean,sd=sd,sem=sem,ci_low=mean-width,ci_high=mean+width)


def paired(x):
    return {**describe(x),"higher":sum(v>0 for v in x),"tied":sum(v==0 for v in x),
            "lower":sum(v<0 for v in x)}


def main():
    planned = [f"sub-{i:02}" for i in [*range(1,16),18]]
    records = json.loads((ROOT/"osf_manifest.json").read_text())
    assert set(planned) <= {r["subject"] for r in records if r["files"]}
    cohort = []
    seen = {}
    kept = []
    for r in records:
        subject = r["subject"]
        duplicate_of = ""
        if subject in planned:
            signature = tuple(next(f["sha256"] for f in r["files"] if f["local"].startswith(prefix)
                                   and f["local"].endswith(suffix)) for prefix,suffix in
                              [("eeg_","_eeg.eeg"),("imu_","_imu.dat"),("eeg_","events.tsv"),("imu_","events.tsv")])
            duplicate_of = seen.get(signature,"")
            if not duplicate_of:
                seen[signature] = subject
                kept.append(subject)
        cohort.append(dict(subject=subject,ssvep_run_source_files=len(r["files"]),
                           table4_run=subject in planned,analyzed=subject in planned,
                           primary=subject in kept,duplicate_of=duplicate_of))
    save_csv(ROOT/"cohort.csv",cohort)
    summary,recall,amplitudes,all_predictions = [],[],[],[]
    for subject in planned:
        directory = ROOT/"subjects"/subject
        pred = rows(directory/"predictions.csv")
        aud = json.loads((directory/"audit.json").read_text())
        assert len(pred) == aud["windows"]
        assert len({(r["trial"],r["offset_s"]) for r in pred}) == len(pred)
        assert all(int(r[m]) in LABELS for r in pred for m in METHODS)
        for trial in {r["trial"] for r in pred}:
            subset = [r for r in pred if r["trial"]==trial]
            assert sorted(float(r["offset_s"]) for r in subset)==[v/FS for v in OFFSETS]
            assert len({(r["target"],r["fold"]) for r in subset}) == 1
        for label in LABELS:
            idx = [r for r in pred if int(r["target"])==label]
            assert len(idx)==5*aud["trial_counts"][str(label)]
            counts = np.bincount([int(r["fold"]) for r in idx],minlength=6)[1:]
            assert max(counts)-min(counts)<=len(OFFSETS) and min(counts)>0
            for m in METHODS:
                hits = sum(r["target"]==r[m] for r in idx)
                recall.append(dict(subject=subject,label=label,method=m,
                                   correct=hits,total=len(idx),recall_pct=100*hits/len(idx)))
        participant = dict(subject=subject,windows=len(pred))
        for m in METHODS:
            hits = sum(r[m]==r["target"] for r in pred)
            participant[m+"_correct"] = hits
            participant[m+"_accuracy_pct"] = 100*hits/len(pred)
        summary.append(participant)
        all_predictions.extend(pred)
        amplitudes.extend(rows(directory/"oz_amplitude_uv.csv"))
    save_csv(ROOT/"participant_accuracy.csv",summary)
    save_csv(ROOT/"window_predictions.csv",all_predictions)
    save_csv(ROOT/"target_recall.csv",recall)
    save_csv(ROOT/"oz_amplitude_uv.csv",amplitudes)
    assert len(kept)==15
    contrasts = [("ols","fbcca"),("ols","rls"),("trial_ols","trial_fbcca"),
                 ("trial_frozen","trial_fbcca"),("trial_ols","trial_frozen")]
    comparisons,group = [],[]
    for cohort_name, ids in [("unique_recordings",kept),("published_ids",planned)]:
        selected = [r for r in summary if r["subject"] in ids]
        for m in METHODS:
            group.append(dict(cohort=cohort_name,method=m,**describe([r[m+"_accuracy_pct"] for r in selected])))
        for a,b in contrasts:
            diff = [100*(r[a+"_correct"]-r[b+"_correct"])/r["windows"] for r in selected]
            comparisons.append(dict(cohort=cohort_name,first=a,second=b,**paired(diff),
                                    p_raw=ttest_1samp(diff,0).pvalue))
        # The paper treats the three trial-filtered sensitivity comparisons as
        # their own exploratory family. Primary moving-speed tests are in
        # all_speeds/paired_comparisons.csv.
        current = [r for r in comparisons if r["cohort"] == cohort_name]
        for r in current:
            r["p_holm_trial_family"] = ""
        family = sorted((r for r in current if r["first"].startswith("trial_")),
                        key=lambda r: r["p_raw"])
        assert len(family) == 3
        previous = 0.
        for rank, r in enumerate(family):
            previous = min(1., max(previous, r["p_raw"] * (len(family) - rank)))
            r["p_holm_trial_family"] = previous
    save_csv(ROOT/"group_accuracy.csv",group)
    save_csv(ROOT/"paired_differences_pp.csv",comparisons)
    recall = [r for r in recall if r["subject"] in kept]
    amplitudes = [r for r in amplitudes if r["subject"] in kept]
    target_summary = []
    for label in LABELS:
        amps = [r for r in amplitudes if int(r["label"])==label]
        for m in METHODS[3:]:
            values = [r["recall_pct"] for r in recall if r["method"]==m and r["label"]==label]
            target_summary.append(dict(label=label,method=m,metric="recall_pct",**describe(values)))
            target_summary.append(dict(label=label,method=m,metric="oz_uv",**describe([r[m] for r in amps])))
        for a,b in contrasts[2:]:
            diffs = [float(r[a])-float(r[b]) for r in amps]
            target_summary.append(dict(label=label,method=a+"-"+b,metric="oz_change_uv",**describe(diffs)))
            keyed = {(r["subject"],r["method"]):r["recall_pct"] for r in recall if r["label"]==label}
            delta = [keyed[s,a]-keyed[s,b] for s in kept]
            target_summary.append(dict(label=label,method=a+"-"+b,metric="recall_change_pp",**describe(delta)))
    save_csv(ROOT/"target_summary.csv",target_summary)
    print("Verified participants and windows",len(planned),len(all_predictions))
    for r in group: print(r["method"],round(r["mean"],3),round(r["sd"],3),round(r["sem"],3))
    for r in comparisons: print(r["first"],r["second"],round(r["mean"],3),round(r["ci_low"],3),round(r["ci_high"],3),r["higher"],r["tied"],r["lower"])


if __name__=="__main__":
    main()
