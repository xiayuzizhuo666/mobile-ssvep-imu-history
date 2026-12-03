"""Paired evidence from the same fifteen distinct running recordings."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import sem, t

ROOT=Path(__file__).resolve().parent


def read(filename):
    with (ROOT/filename).open() as stream:
        return list(csv.DictReader(stream))


def paired(ax, differences, labels):
    for i, values in enumerate(differences):
        values=np.asarray(values)
        ax.scatter(i+np.linspace(-.12,.12,len(values)),values,s=9,color='#608397',alpha=.8,linewidths=0)
        ax.errorbar(i+.19,values.mean(),yerr=t.ppf(.975,len(values)-1)*sem(values),
                    fmt='D',ms=3,capsize=2.5,color='#182f3c',linewidth=1)
    ax.set(xticks=range(len(labels)),xticklabels=labels,xlim=(-.36,len(labels)-.59),
           ylabel='Accuracy difference (pp)')


records=read('ablation/recordings.csv')
assert len(records)==15
base={r['subject']:r for r in read('participant_accuracy.csv')}
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig,(a,b,c)=plt.subplots(1,3,figsize=(7.1,2.52),layout='constrained')
for ax in (a,b,c):
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(0,ls='--',lw=.7,color='#69767d')
    ax.tick_params(labelsize=7)
paired(a,[[float(r['ols'])-float(base[r['subject']][m+'_accuracy_pct']) for r in records]
          for m in ('fbcca','rls')],['OLS-6 minus\nEEG-only','OLS-6 minus\nRLS-96'])
a.set_title('(a) Decoding accuracy',loc='left',fontsize=9)
amp=read('target_summary.csv')
for dx,m,label,col,marker in [(-.09,'trial_ols','Window OLS','#99451b','o'),(.09,'trial_frozen','Frozen OLS','#18746e','s')]:
    rows=sorted((r for r in amp if r['metric']=='oz_change_uv' and r['method']==m+'-trial_fbcca'),key=lambda r:int(r['label']))
    assert len(rows)==3
    mean,lo,hi=[np.array([float(r[k]) for r in rows]) for k in ('mean','ci_low','ci_high')]
    b.errorbar(np.arange(3)+dx,mean,yerr=[mean-lo,hi-mean],fmt=marker,ms=3,capsize=2.5,linewidth=1,color=col,label=label)
b.set(xticks=[0,1,2],xticklabels=['5.45','8.57','12'],xlabel='Stimulus frequency (Hz)',ylabel='Oz change from EEG-only (µV)')
b.legend(frameon=False,fontsize=6,loc='lower right')
b.set_title('(b) Stimulus locking',loc='left',fontsize=9)
paired(c,[[float(r[lag])-float(r[current]) for r in records] for lag,current in [('ols96','ols'),('rls','rls6')]],['OLS','RLS'])
c.set_xlabel('16 taps minus 1 tap')
c.set_title('(c) Effect of lag history',loc='left',fontsize=9)
fig.savefig(ROOT/'running_comparisons.pdf',bbox_inches='tight')

