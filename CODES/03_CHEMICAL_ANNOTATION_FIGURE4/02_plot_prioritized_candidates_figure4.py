"""Reconstructed manuscript layout for Figure 4, using the reproduced original
candidate table. The exact later layout script was not located; all numerical
values come from the original scan-level data and historical curation.
Run after 01_analyze_prioritized_candidates.py.
"""
from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from importlib import import_module
analysis = import_module('01_analyze_prioritized_candidates')
POLYMERS, GROUPS = analysis.POLYMERS, analysis.GROUPS
LABELS=['PA6','PCL','PE','PET','PP','PS','PVC']
COLORS=['#397FBC','#EDA900','#3CAC65','#956FBB','#EA5858','#85919E']
SHORT=['Plasticizers','Slip agents & lubricants','Organophosphate additives','Stabilizers & antioxidants',
       'Surfactants & antistatics','Building blocks & degradation']
HEADERS=['Plasticizers','Slip agents, lubricants & processing aids','Organophosphate additives','Stabilizers & antioxidants',
         'Surfactants & antistatic agents','Polymer building blocks & degradation chemistry']

def display_name(s):
    s=str(s).strip()
    for k,v in {'.beta.':'β','.alpha.':'α','.gamma.':'γ'}.items(): s=s.replace(k,v)
    if s.upper()==s: s=s.lower().capitalize()
    if s and s[0].islower(): s=s[0].upper()+s[1:]
    if s.casefold()=='triphenylphosphate': return 'Triphenyl phosphate'
    if s.startswith('1-Piperidineethanol'): return '1-Piperidineethanol, 4…tetramethyl'
    return s

def plot(table, output):
    d=pd.read_csv(table).sort_values('plot_order',kind='stable')
    if d.Compound.duplicated().any() or not d[POLYMERS].isin([0,1]).all().all(): raise ValueError('Invalid candidate matrix')
    output.mkdir(parents=True,exist_ok=True)
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(12.4,6.8),facecolor='white')
    ax=fig.add_axes([.255,.575,.22,.35])
    counts=d.groupby('functional_group')[POLYMERS].sum().reindex(GROUPS,fill_value=0)
    x=np.arange(7); bottom=np.zeros(7)
    for g,c in zip(GROUPS,COLORS):
        v=counts.loc[g].to_numpy(); ax.bar(x,v,bottom=bottom,width=.76,color=c,edgecolor='white',linewidth=.35)
        for j,n in enumerate(v):
            if n>=3: ax.text(j,bottom[j]+n/2,str(n),ha='center',va='center',fontsize=9,color='white',fontweight='bold')
        bottom+=v
    for j,n in enumerate(bottom): ax.text(j,n+.45,str(int(n)),ha='center',va='bottom',fontweight='bold')
    ax.set(xticks=x,xticklabels=LABELS,ylabel='Candidate identities',ylim=(0,max(bottom)+3))
    ax.set_yticks(np.arange(0,max(bottom)+3,6)); ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.text(.012,.96,'A',fontsize=23,fontweight='bold',va='top')
    fig.text(.05,.96,f'{len(d)} prioritized candidate identities',fontsize=16,fontweight='bold',va='top')
    fig.text(.012,.90,'Functional group',fontweight='bold',fontsize=10)
    fig.legend([Patch(color=c) for c in COLORS],SHORT,loc='upper left',bbox_to_anchor=(.008,.887),frameon=False,
               fontsize=9,handlelength=1.1,handletextpad=.5,labelspacing=.55)
    fig.text(.012,.552,'B',fontsize=23,fontweight='bold',va='top')
    def section(ax, groups):
        ax.set(xlim=(0,1),ylim=(1,0)); ax.axis('off')
        n=sum(len(d[d.functional_group.eq(g)])+1.35 for g in groups)
        h=1/n; y=0
        for g in groups:
            k=GROUPS.index(g); rows=d[d.functional_group.eq(g)]; c=COLORS[k]
            ax.add_patch(Rectangle((0,y+.20*h),.032,.8*h,color=c))
            ax.text(.043,y+.43*h,HEADERS[k],ha='left',va='center',fontsize=7.5 if len(HEADERS[k])>36 else 9.0,fontweight='bold')
            ax.text(.52,y+.43*h,f'n = {len(rows)}',ha='right',va='center',fontsize=7.5)
            ax.text(.46,y+1.05*h,'MQScore',ha='center',va='center',fontsize=7.8)
            for j,p in enumerate(LABELS): ax.text(.53+(j+.5)*.067,y+1.05*h,p,ha='center',va='center',fontsize=8,fontweight='bold')
            ax.plot([0,1],[y+1.3*h,y+1.3*h],color=c,lw=1.1)
            y+=1.35*h
            for _,r in rows.iterrows():
                ax.text(.028,y+.5*h,display_name(r.Compound),ha='left',va='center',fontsize=8.3)
                ax.text(.46,y+.5*h,f'{r.Best_MQScore:.2f}',ha='center',va='center',fontsize=8.3)
                for j,p in enumerate(POLYMERS):
                    ax.add_patch(Rectangle((.53+j*.067,y+.08*h),.065,.84*h,facecolor=c if r[p] else '#E9ECEF',edgecolor='white',lw=.3))
                y+=h
    section(fig.add_axes([.012,.035,.47,.475]),GROUPS[:2])
    section(fig.add_axes([.51,.035,.48,.89]),GROUPS[2:])
    for ext in ['png','pdf','svg','tiff']:
        fig.savefig(output/f'FIGURE4_PRIORITIZED_CANDIDATES.{ext}',dpi=600,facecolor='white',bbox_inches='tight',
                    **({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--table',type=Path,default=Path(__file__).resolve().parent/'results/FIGURE4_CANDIDATE_TABLE.csv')
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results')
    a=p.parse_args()
    plot(a.table,a.output)
