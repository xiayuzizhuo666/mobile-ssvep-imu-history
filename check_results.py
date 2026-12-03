"""Compare an independent rerun against the supplied reference outputs."""
import csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def compare(folder,name,keys,numeric=()):
    rel=Path(folder)/name
    with (ROOT/rel).open() as f, (ROOT/'reference_outputs'/rel).open() as h:
        a=list(csv.DictReader(f))
        b=list(csv.DictReader(h))
    def index(rows):
        result={tuple(row[k] for k in keys):row for row in rows}
        assert len(result)==len(rows)
        return result
    a,b=index(a),index(b)
    if a.keys()!=b.keys():
        raise ValueError(f'Different recording/window keys in {rel}')
    for key,row in a.items():
        other=b[key]
        for field in row:
            if field in numeric:
                if row[field]==other[field]=='':
                    continue
                if not np.isclose(float(row[field]),float(other[field]),atol=1e-8,rtol=1e-8):
                    raise ValueError((str(rel),key,field,row[field],other[field]))
            elif row[field]!=other[field]:
                raise ValueError((str(rel),key,field,row[field],other[field]))
    print(f'{rel}: {len(a)} rows matched')


if __name__=='__main__':
    compare('all_speeds','window_predictions.csv',['session','subject','eeg_sample_0based'])
    compare('all_speeds','group_accuracy.csv',['session','cohort','method'],['mean','sd','sem','lo','hi'])
    compare('all_speeds','paired_comparisons.csv',['session','comparison'],['mean','sd','sem','lo','hi','p_raw','p_holm'])
    compare('running_reanalysis','window_predictions.csv',['subject','eeg_sample_0based'])
    compare('running_reanalysis','paired_differences_pp.csv',['cohort','first','second'],['mean','sd','sem','ci_low','ci_high','p_raw','p_holm_trial_family'])
    compare('running_reanalysis','target_summary.csv',['label','method','metric'],['mean','sd','sem','ci_low','ci_high'])
    compare('running_reanalysis','window_sensitivity.csv',['seconds'],['ols','rls','diff','low','high'])
    compare('running_reanalysis/ablation','contrasts.csv',['first','second'],['mean','low','high'])
    compare('reviewer_revision','control_summary.csv',['method','comparator'],['mean','sd','diff','lo','hi'])
    compare('reviewer_revision','mixed_sensitivity.csv',['session','linked_running_id'],['estimate_rls_minus_ols_pp','random_intercept_variance','residual_variance'])

