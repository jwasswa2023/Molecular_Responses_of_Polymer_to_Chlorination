"""Code 9B: descriptive overall toxicity comparison; no feature reprocessing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
try:
    from google.colab import drive
    from pathlib import Path as _DrivePath
    if not _DrivePath("/content/drive/MyDrive").is_dir():
        drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY/TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/06_GLOBAL_TOXICITY_ANALYSIS')
SRC=ROOT/'CODE_09_V2_CORRECTED'
OUT=ROOT/'CODE_09B_OVERALL_COMPARISON'
POLYMERS=['TPU_Ester','TPU_Ether','TPU_Hard','PET','PCL','PA6','PS','PE','PP','PVC']
LABELS=[p.replace('_',' ') for p in POLYMERS]
H,C='Hydrolysis','Chlorination'
BLUE,GREEN,RED,GREY='#4477AA','#228855','#BB4433','#B8BDC4'
LC='predicted_log10_LC50_candidate_mmol_L'
EPS=1e-10

def check(ok,msg):
    if not ok: raise ValueError(msg)

def flag(s):
    z=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    check(z.notna().all(),'Invalid treatment flag'); return z.astype(bool)

def weighted_distribution(d, col):
    x=d.loc[flag(d[col])].copy()
    counts=x.groupby('polymer')[LC].transform('size')
    check(set(x.polymer)==set(POLYMERS),'Missing polymer in treatment')
    v=x[LC].to_numpy(float); w=1/(len(POLYMERS)*counts.to_numpy(float))
    i=np.argsort(v); v,w=v[i],w[i]; cdf=np.cumsum(w); cdf[-1]=1
    q=np.interp([.25,.5,.75],cdf,v)
    return v,cdf,q,float(np.dot(v,w)),len(v)

def directions(x):
    return np.array([(x>EPS).sum(),(np.abs(x)<=EPS).sum(),(x<-EPS).sum()])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=json.loads((SRC/'FINAL_CODE_09_SUMMARY.json').read_text())
    check(report['status'] in ['COMPLETE','COMPLETE_WITH_LINKAGE_GAPS'],'Code 9 incomplete')
    n=report['original_features_with_predictions']
    reg=pd.read_parquet(SRC/'MASTER_DATA/LINKED_REGRESSION.parquet',columns=['polymer','feature_id','dataset_id','hydro_present','chloro_present',LC])
    check(len(reg)==n and not reg.duplicated(['polymer','feature_id']).any(),'Regression linkage mismatch')
    check(reg.dataset_id.nunique()==1 and np.isfinite(reg[LC]).all(),'Invalid regression predictions')
    check(set(reg.polymer)==set(POLYMERS),'Missing polymers')
    r=pd.read_csv(SRC/'TABLES/REGRESSION_SUMMARIES.csv')
    r=r[(r.screen=='all')&r.group.isin([H,C])]
    med=r.pivot(index='polymer',columns='group',values='median').reindex(POLYMERS)
    check(med.notna().all().all(),'Missing regression summaries')
    delta=med[C]-med[H]
    dist={t:weighted_distribution(reg,col) for t,col in [(H,'hydro_present'),(C,'chloro_present')]}
    rs=[]
    for t,(v,cdf,q,mean,count) in dist.items():
        rs.append(dict(treatment=t,n_features=count,weighted_q25=q[0],weighted_median=q[1],weighted_q75=q[2],weighted_mean=mean,mean_polymer_median=med[t].mean()))
    rs=pd.DataFrame(rs); rs.to_csv(OUT/'OVERALL_REGRESSION.csv',index=False)
    med.assign(delta_log10_LC50=delta,LC50_ratio_C_over_H=10**delta).to_csv(OUT/'POLYMER_REGRESSION.csv')
    s=pd.read_csv(SRC/'TABLES/CLASSIFICATION_SUMMARIES.csv')
    s=s[(s.screen=='all')&s.group.isin([H,C])].copy()
    check(s.dataset_id.nunique()==111 and len(s)==111*10*2,'Incomplete classification summaries')
    check(s.active_fraction.between(0,1).all() and (s.n>0).all(),'Invalid activity fractions')
    check(np.allclose(s.active_fraction,s.active_count/s.n),'Activity count mismatch')
    p=s.pivot(index=['dataset_id','polymer'],columns='group',values='active_fraction')*100
    check(p.notna().all().all() and set(p.index.get_level_values('polymer'))==set(POLYMERS),'Incomplete assay/polymer pairs')
    p['delta_pp']=p[C]-p[H]
    assay=p.groupby(level='dataset_id')[[H,C,'delta_pp']].mean()
    names=s[['dataset_id','endpoint_name']].drop_duplicates().set_index('dataset_id')
    check(names.index.is_unique,'Inconsistent assay names')
    assay=assay.join(names); assay.to_csv(OUT/'OVERALL_ASSAY_COMPARISON.csv')
    p.to_csv(OUT/'ALL_ASSAY_POLYMER_COMPARISONS.csv')
    counts=pd.DataFrame([directions(p.xs(k,level='polymer').delta_pp.to_numpy()) for k in POLYMERS],index=POLYMERS,columns=['increased','unchanged','decreased'])
    counts.loc['Overall']=directions(assay.delta_pp.to_numpy()); counts.to_csv(OUT/'ASSAY_DIRECTION_COUNTS.csv')
    summary=dict(original_features=report['original_reference_features'],linked_features=n,coverage=n/report['original_reference_features'],regression_weighted_median_H=float(dist[H][2][1]),regression_weighted_median_C=float(dist[C][2][1]),regression_weighted_median_delta=float(dist[C][2][1]-dist[H][2][1]),mean_polymer_median_delta=float(delta.mean()),polymers_lower_LC50=int((delta<-EPS).sum()),polymers_higher_LC50=int((delta>EPS).sum()),polymers_unchanged_LC50=int((delta.abs()<=EPS).sum()),mean_active_fraction_H_percent=float(assay[H].mean()),mean_active_fraction_C_percent=float(assay[C].mean()),mean_activity_delta_pp=float(assay.delta_pp.mean()),median_activity_delta_pp=float(assay.delta_pp.median()),assays_increased=int(counts.loc['Overall','increased']),assays_decreased=int(counts.loc['Overall','decreased']),assays_unchanged=int(counts.loc['Overall','unchanged']),weighting='equal polymer within treatment; equal assay for overall classification',statistical_inference=False,calibrated_probabilities=False,target_documentation_pending=True)
    summary['median_LC50_ratio_C_over_H']=10**summary['regression_weighted_median_delta']
    (OUT/'OVERALL_SUMMARY.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    a,b,c,d,e,f=axs.flat
    for i,(t,color) in enumerate([(H,BLUE),(C,GREEN)]):
        q=dist[t][2]; a.errorbar(i,q[1],yerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt='o',color=color,capsize=6,markersize=8,lw=2)
        a.text(i,q[1],f'  {q[1]:.2f}',va='center',color=color)
    a.set(xticks=[0,1],xticklabels=[H,C],xlim=(-.5,1.65),ylabel='Predicted log$_{10}$ LC$_{50}$ (mmol/L)*',title='Overall acute toxicity (median, IQR)')
    order=delta.sort_values().index; y=np.arange(len(order)); v=delta.loc[order]
    b.barh(y,v,color=np.where(v<0,RED,BLUE)); b.axvline(0,color='0.3',lw=.8); b.set(yticks=y,yticklabels=[k.replace('_',' ') for k in order],xlabel='Change in median log$_{10}$ LC$_{50}$ (C - H)',title='Polymer-specific acute toxicity shifts'); b.invert_yaxis()
    for t,color in [(H,BLUE),(C,GREEN)]:
        v,cdf,_,_,_=dist[t]; c.step(v,cdf,where='post',color=color,lw=2,label=t)
    c.set(xlabel='Predicted log$_{10}$ LC$_{50}$ (mmol/L)*',ylabel='Cumulative fraction',title='Polymer-balanced toxicity distributions'); c.legend(frameon=False)
    for _,row in assay.iterrows(): d.plot([0,1],[row[H],row[C]],color='0.65',alpha=.28,lw=.7)
    for i,(t,color) in enumerate([(H,BLUE),(C,GREEN)]):
        d.scatter(np.full(len(assay),i),assay[t],s=9,color=color,alpha=.45); d.scatter(i,assay[t].mean(),s=85,marker='D',color=color,edgecolor='black',zorder=5); d.text(i+.08,assay[t].mean(),f'{assay[t].mean():.1f}%',va='center',weight='bold')
    d.set(xticks=[0,1],xticklabels=[H,C],xlim=(-.35,1.5),ylabel='Predicted active features (%)',title='Overall biological activity (111 assays)')
    k=counts.loc[POLYMERS+['Overall']]/111*100; left=np.zeros(len(k)); yy=np.arange(len(k))
    for col,color in [('increased',RED),('unchanged',GREY),('decreased',BLUE)]:
        vals=k[col].to_numpy(); e.barh(yy,vals,left=left,color=color,label=col.capitalize()); left+=vals
    e.set(yticks=yy,yticklabels=LABELS+['Overall'],xlim=(0,100),xlabel='Assays (%)',title='Direction of predicted activity changes'); e.invert_yaxis(); e.legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.23),ncol=3)
    z=assay.delta_pp.to_numpy(); lim=max(.1,np.abs(z).max()); edges=np.linspace(-lim,lim,25); hist,edges=np.histogram(z,bins=edges); centers=(edges[:-1]+edges[1:])/2
    f.bar(centers,hist,width=np.diff(edges)*.92,color=np.where(centers<0,BLUE,RED)); f.axvline(0,color='0.3',lw=1); f.axvline(z.mean(),color='black',ls='--',label=f'Mean: {z.mean():+.2f} pp'); f.set(xlabel='Change in active fraction (percentage points)',ylabel='Number of assays',title='Overall assay-level activity shifts'); f.legend(frameon=False)
    for i,ax in enumerate(axs.flat): ax.text(-.12,1.08,chr(65+i),transform=ax.transAxes,fontsize=15,fontweight='bold',va='top'); ax.grid(axis='y',alpha=.12)
    fig.suptitle('Predicted toxicological shifts following polymer chlorination',fontsize=16,fontweight='bold')
    for ext in ['pdf','png','tiff']: fig.savefig(OUT/f'FIGURE_OVERALL_TOXICITY.{ext}',dpi=600 if ext!='pdf' else 300,bbox_inches='tight')
    plt.show(); plt.close(fig)
    print(json.dumps(summary,indent=2)); print('Saved:',OUT)
    print('* LC50 unit is provisional pending endpoint documentation. IQR is feature dispersion, not uncertainty. Shared features contribute to both treatments. No mixture toxicity inference.')
if __name__=='__main__': main()
