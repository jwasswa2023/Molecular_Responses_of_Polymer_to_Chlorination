"""Code 10: original response classes and R, linked predictions only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from google.colab import drive
    from pathlib import Path as _DrivePath
    if not _DrivePath("/content/drive/MyDrive").is_dir():
        drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY/TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT')
SRC=ROOT/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V2_CORRECTED'
OUT=ROOT/'07_RESPONSE_TOXICITY_ANALYSIS/CODE_10_V1'
KEY=['polymer','feature_id']
LC='predicted_log10_LC50_candidate_mmol_L'
CLASSES=['depleted','persistent','induced']
COLORS=['#4477AA','#999999','#BB4433']
# Descriptive bins only; never used to assign response classes.
EDGES=[-np.inf,-8,-4,-2,-1,0,1,2,4,8,np.inf]
LABELS=['< -8','-8 to -4','-4 to -2','-2 to -1','-1 to 0','0 to 1','1 to 2','2 to 4','4 to 8','>= 8']

def check(ok,msg):
    if not ok: raise ValueError(msg)

def ids(d):
    d=d.copy(); d['feature_id']=d.feature_id.astype(str).str.strip().str.replace(r'^([0-9]+)\.0+$',r'\1',regex=True); return d

def weighted_quantiles(d,col):
    v=d[col].to_numpy(float); w=1/d.groupby('polymer')[col].transform('size').to_numpy(float); w=w/w.sum(); i=np.argsort(v); return np.interp([.25,.5,.75],np.cumsum(w[i]),v[i])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=json.loads((SRC/'FINAL_CODE_09_SUMMARY.json').read_text()); n=report['original_features_with_predictions']
    check(report['original_R_and_response_classes_preserved'],'Original response data not verified')
    m=pd.read_parquet(SRC/'MASTER_DATA/MASTER_FEATURE_TREATMENT_DATA.parquet')
    m=m.loc[m.eligible.eq(True),KEY+['R','response_class','classification_basis','occurrence']].copy(); m=ids(m)
    check(len(m)==n and not m.duplicated(KEY).any(),'Master linkage mismatch')
    m['class_label']=m.response_class.astype(str).str.strip().str.lower()
    print('Original response labels:',m.response_class.value_counts(dropna=False).to_dict())
    check(m.class_label.isin(CLASSES).all(),'Unexpected original response labels; inspect printed labels. No reclassification performed.')
    m['R']=pd.to_numeric(m.R,errors='raise'); check(np.isfinite(m.R).all(),'Nonfinite original R')
    m['R_bin']=pd.cut(m.R,EDGES,labels=LABELS,right=False).astype(str)
    r=ids(pd.read_parquet(SRC/'MASTER_DATA/LINKED_REGRESSION.parquet',columns=KEY+['dataset_id',LC]))
    check(len(r)==n and r.dataset_id.nunique()==1 and not r.duplicated(KEY).any(),'Regression mismatch')
    c=ids(pd.read_parquet(SRC/'MASTER_DATA/LINKED_CLASSIFICATION.parquet',columns=KEY+['dataset_id','predicted_active']))
    check(c.dataset_id.nunique()==111 and len(c)==111*n and not c.duplicated(KEY+['dataset_id']).any(),'Classification mismatch')
    check(c.predicted_active.isin([0,1]).all(),'Invalid active labels')
    a=c.groupby(KEY,as_index=False).agg(active_fraction=('predicted_active','mean'),n_assays=('dataset_id','size')); del c
    check(a.n_assays.eq(111).all(),'Missing assay predictions')
    d=m.merge(r,on=KEY,validate='one_to_one').merge(a,on=KEY,validate='one_to_one'); check(len(d)==n and np.isfinite(d[LC]).all(),'Incomplete linked data')
    d['active_pct']=100*d.active_fraction
    d.to_parquet(OUT/'FEATURE_LEVEL_R_TOXICITY.parquet',index=False)
    summaries={}; polys={}; coverage={}
    for group,order in [('class_label',CLASSES),('R_bin',LABELS)]:
        # Common polymer set within each comparison ensures identical polymer composition.
        counts=d.groupby(['polymer',group]).size().unstack(fill_value=0).reindex(columns=order,fill_value=0)
        counts.to_csv(OUT/f'{group}_FEATURE_COUNTS.csv')
        # Classes: use all polymers represented in all classes. R bins: use available
        # polymers per bin, report counts; also export common-polymer sensitivity if possible.
        common=counts.index[counts.gt(0).all(axis=1)].tolist()
        use=d[d.polymer.isin(common)] if group=='class_label' else d
        check(len(use)>0,'No polymers represented in all original response classes')
        rows=[]
        for label in order:
            x=use[use[group].eq(label)]
            if x.empty: continue
            q=weighted_quantiles(x,LC); ap=x.groupby('polymer').active_pct.mean(); aq=weighted_quantiles(x,'active_pct')
            rows.append(dict(group=label,n_features=len(x),n_polymers=x.polymer.nunique(),polymers=';'.join(sorted(x.polymer.unique())),LC_q25=q[0],LC_median=q[1],LC_q75=q[2],activity_mean=ap.mean(),activity_q25=aq[0],activity_median=aq[1],activity_q75=aq[2]))
        s=pd.DataFrame(rows); s.to_csv(OUT/f'{group}_OVERALL.csv',index=False); summaries[group]=s
        p=d.groupby(['polymer',group],as_index=False).agg(n_features=(LC,'size'),LC_median=(LC,'median'),activity_mean=('active_pct','mean')); p.to_csv(OUT/f'{group}_BY_POLYMER.csv',index=False); polys[group]=p
        coverage[group]=dict(common_polymers=common,n_common=len(common))
    # Within-polymer rank associations with continuous R (descriptive only).
    assoc=[]
    for p,x in d.groupby('polymer'):
        assoc.append(dict(polymer=p,n_features=len(x),spearman_R_LC50=x.R.corr(x[LC],method='spearman'),spearman_R_activity=x.R.corr(x.active_pct,method='spearman')))
    pd.DataFrame(assoc).to_csv(OUT/'CONTINUOUS_R_ASSOCIATIONS.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for row,group in enumerate(['class_label','R_bin']):
        s=summaries[group]; x=np.arange(len(s)); labels=s.group.str.capitalize() if row==0 else s.group
        for col in range(2):
            ax=axs[row,col]; ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
            if col==0:
                y=s.LC_median; err=np.vstack([y-s.LC_q25,s.LC_q75-y]); ax.errorbar(x,y,yerr=err,fmt='none',ecolor='#777777',capsize=4); ax.scatter(x,y,c=COLORS if row==0 and len(s)==3 else '#333333',zorder=3); ax.set_ylabel('Predicted log10 LC50 (provisional mmol/L)\nLower = more toxic')
            else:
                y=s.activity_mean; ax.scatter(x,y,c=COLORS if row==0 and len(s)==3 else '#333333',zorder=3); ax.set_ylabel('Mean predicted active assays (%)')
            if row==1: ax.plot(x,y,color='#555555',lw=1,zorder=2)
            ax.set_xticks(x,labels,rotation=35 if row else 0,ha='right' if row else 'center'); ax.set_xlabel('Original response class' if row==0 else 'Original R (descriptive bins)')
            ax.set_title(('Acute toxicity' if col==0 else 'Biological activity')+(' by response class' if row==0 else ' across R bins'))
            ax.text(-.13,1.05,'ABCD'[row*2+col],transform=ax.transAxes,fontweight='bold',fontsize=15)
            if row==1:
                for i,k in enumerate(s.n_polymers): ax.text(i,.02,f'{k}p',transform=ax.get_xaxis_transform(),ha='center',fontsize=7,color='#555555')
    fig.savefig(OUT/'FIGURE_R_TOXICITY.pdf',bbox_inches='tight'); fig.savefig(OUT/'FIGURE_R_TOXICITY.png',dpi=600,bbox_inches='tight'); plt.show(); plt.close(fig)
    result=dict(status='COMPLETE',n_features=len(d),n_assays=111,original_R_preserved=True,original_classes_preserved=True,statistical_inference=False,calibrated_probabilities=False,LC50_units_provisional=True,coverage=coverage,by_class=summaries['class_label'].to_dict('records'),by_R_bin=summaries['R_bin'].to_dict('records'),output_directory=str(OUT))
    (OUT/'FINAL_CODE_10_SUMMARY.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
