"""Supplementary analysis diagram for the recording-level estimands."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax=plt.subplots(figsize=(8.2,7.4))
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis('off')
ax.text(.05,.95,'Statistical analysis of mobile SSVEP decoding',fontsize=18,weight='bold')
ax.text(.05,.90,'Observations are matched within treadmill speed and recording.',fontsize=10)
def box(x,y,w,h,title,body):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',fc='#eef4f5',ec='#81979e',lw=.8))
    ax.text(x+.014,y+h-.022,title,fontsize=10,weight='bold',va='top')
    ax.text(x+.014,y+h-.064,body,fontsize=9,va='top',linespacing=1.35)
def arrow(x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',color='#526a74'))
box(.065,.73,.86,.095,'Paired EEG and forehead IMU','23 standing, 22 slow walking, 23 fast walking, 15 distinct running recordings.')
arrow(.5,.713,.5,.665)
box(.065,.54,.86,.11,'One accuracy per method and recording','Five overlapping decisions per complete trial. Count correct decisions, divide by\nthe number of windows, then average recording accuracies with equal weights.')
for x in [.27,.73]:arrow(.5,.525,x,.464)
box(.055,.285,.42,.165,'Main comparisons','Within each moving speed: OLS minus\nfour alternative methods. Paired t tests.\nHolm adjustment across all 12 tests.\nStanding results are descriptive.')
box(.525,.285,.42,.165,'Repeated recordings','Model the paired RLS-minus-OLS effect\nwith categorical speed and a participant\nrandom intercept. Repeat after relinking\nthe duplicated running file to s18.')

box(.055,.045,.42,.165,'Trial-split sensitivity','Stratify entire trials into five folds.\nPair recording-level contrasts. Adjust\nthe three sensitivity tests together.\nOz intervals are pointwise.')
box(.525,.045,.42,.165,'Exploratory running contrasts','15 paired recordings. Ten method pairs\nand one estimator-by-history interaction.\nHolm across 11 tests; pointwise 95% CIs\nand standardized paired effects.')
fig.savefig(Path(__file__).parent/'statistical_flow.pdf',bbox_inches='tight')

