"""Plot saved Code 9B and 10 results; audit original response data. No reprocessing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass
STUDY=Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY')
ROOT=STUDY/'TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT'
SRC=ROOT/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V2_CORRECTED'
OVER=ROOT/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09B_OVERALL_COMPARISON'
RESP=ROOT/'07_RESPONSE_TOXICITY_ANALYSIS/CODE_10_V1'
OUT=ROOT/'07_RESPONSE_TOXICITY_ANALYSIS/CODE_10B_COMBINED_FIGURE'
H,C='Hydrolysis','Chlorination'
KEY=['polymer','feature_id']
LC='predicted_log10_LC50_candidate_mmol_L'
CLASSES=['depleted','persistent','induced']
BLUE,GREEN,RED,GREY='#4477AA','#228855','#B83C2D','#92979D'
CLASS_COLORS=['#8872A8','#666666','#D28A36']
def check(ok,msg):
    if not ok: raise ValueError(msg)
def flag(s):
    v=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    check(v.notna().all(),'Invalid flags'); return v.astype(bool)
def ids(d):
    d=d.copy(); d.feature_id=d.feature_id.astype(str).str.strip().str.replace(r'^([0-9]+)\.0+$',r'\1',regex=True); return d
def equal(a,b):
    return a.fillna('<missing>').astype(str).eq(b.fillna('<missing>').astype(str)).all()
def numeric(a,b):
    return np.allclose(pd.to_numeric(a),pd.to_numeric(b),rtol=0,atol=1e-10,equal_nan=True)
def quant(d,col):
    v=d[col].to_numpy(float); w=1/d.groupby('polymer')[col].transform('size').to_numpy(float); w/=w.sum(); i=np.argsort(v); return np.interp([.25,.5,.75],np.cumsum(w[i]),v[i])
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(STUDY/'RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv',low_memory=False)
    master=pd.read_parquet(SRC/'MASTER_DATA/MASTER_FEATURE_TREATMENT_DATA.parquet')
    check(len(master)==len(ref),'Original population mismatch')
    check(master.original_reference_row.is_unique,'Duplicate original row references')
    master=master.sort_values('original_reference_row').reset_index(drop=True)
    check(np.array_equal(master.original_reference_row,np.arange(len(ref))),'Original row index mismatch')
    audit={k:bool(numeric(master[k],ref[k])) for k in ['mz','rt','R','hydro_detect_n','chloro_detect_n']}
    audit.update({k:bool(equal(master[k],ref[k])) for k in ['polymer','response_class','classification_basis']})
    for t in ['hydro','chloro']:
        expected=flag(ref[t+'_reproducible']) if t+'_reproducible' in ref else ref[t+'_detect_n'].ge(2)
        audit[t+'_present']=bool(flag(master[t+'_present']).eq(expected).all())
    check(all(audit.values()),f'Original data audit failed: {audit}')
    m=ids(master.loc[flag(master.eligible),KEY+['R','response_class','classification_basis']]); d=ids(pd.read_parquet(RESP/'FEATURE_LEVEL_R_TOXICITY.parquet'))
    check(len(m)==len(d) and not m.duplicated(KEY).any() and not d.duplicated(KEY).any(),'Response linkage mismatch')
    z=m.merge(d,on=KEY,validate='one_to_one',suffixes=('_original','_code10'))
    check(len(z)==len(m),'Missing response features')
    for k in ['response_class','classification_basis']: check(equal(z[k+'_original'],z[k+'_code10']),k+' changed')
    check(numeric(z.R_original,z.R_code10),'Code 10 R changed')
    check(d.class_label.eq(d.response_class.str.strip().str.lower()).all(),'Response labels changed')
    r=pd.read_csv(OVER/'OVERALL_REGRESSION.csv').set_index('treatment').loc[[H,C]]
    p=pd.read_csv(OVER/'POLYMER_REGRESSION.csv').set_index('polymer')
    a=pd.read_csv(OVER/'OVERALL_ASSAY_COMPARISON.csv')
    s=pd.read_csv(RESP/'class_label_OVERALL.csv').set_index('group').loc[CLASSES]
    check(len(p)==10 and len(a)==111 and a.dataset_id.is_unique,'Incomplete saved summaries')
    check(np.allclose(p[C]-p[H],p.delta_log10_LC50),'Regression contrast mismatch')
    check(np.allclose(a[C]-a[H],a.delta_pp),'Assay contrast mismatch')
    # Verify class summaries against the original linked feature population.
    common=d.groupby(['polymer','class_label']).size().unstack(fill_value=0).reindex(columns=CLASSES,fill_value=0)
    common=common.index[common.gt(0).all(axis=1)]
    for k in CLASSES:
        x=d[d.polymer.isin(common)&d.class_label.eq(k)]
        check(len(x)==s.loc[k,'n_features'],'Class count mismatch')
        check(np.allclose(quant(x,LC),s.loc[k,['LC_q25','LC_median','LC_q75']].to_numpy(float)),'Class LC50 mismatch')
        check(np.isclose(x.groupby('polymer').active_pct.mean().mean(),s.loc[k,'activity_mean']),'Class activity mismatch')
    audit.update(code10_R_preserved=True,code10_classes_preserved=True,class_summaries_verified=True,linked_features=len(d),original_features=len(ref),common_class_polymers=list(common),structural_annotations_independently_verified=False)
    (OUT/'ORIGINAL_WORKFLOW_AUDIT.json').write_text(json.dumps(audit,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(2,3,figsize=(13.5,8),layout='constrained')
    A,B,CX,D,E,F=ax.flat
    for i,(t,color) in enumerate([(H,BLUE),(C,GREEN)]):
        q=r.loc[t]; y=q.weighted_median
        A.errorbar(i,y,yerr=[[y-q.weighted_q25],[q.weighted_q75-y]],fmt='o',color=color,capsize=5,lw=1.7,ms=7)
        A.annotate(f'{y:.2f}',(i,y),xytext=(9,0),textcoords='offset points',va='center',color=color,weight='bold')
    A.set(xticks=[0,1],xticklabels=[H,C],xlim=(-.45,1.55),ylabel='Predicted log$_{10}$ LC$_{50}$ (mmol/L)*\nLower = more toxic',title='Overall acute toxicity')
    A.text(.03,.04,'Median and IQR',transform=A.transAxes,fontsize=9)
    v=p.delta_log10_LC50.sort_values(); y=np.arange(len(v))
    B.barh(y,v,color=np.where(v<0,RED,GREY)); B.axvline(0,color='.3',lw=.8); B.invert_yaxis()
    B.set(yticks=y,yticklabels=[k.replace('_',' ') for k in v.index],xlabel='Change in median log$_{10}$ LC$_{50}$ (C - H)\n$\\leftarrow$ More toxic',title='Polymer-specific toxicity shifts')
    B.margins(x=.12)
    for i,k in enumerate(CLASSES):
        q=s.loc[k]; y=q.LC_median
        CX.errorbar(i,y,yerr=[[y-q.LC_q25],[q.LC_q75-y]],fmt='o',color=CLASS_COLORS[i],capsize=5,lw=1.6,ms=7)
        CX.annotate(f'{y:.2f}',(i,y),xytext=(8,0),textcoords='offset points',va='center',fontsize=9)
    CX.set(xticks=range(3),xticklabels=[k.capitalize() for k in CLASSES],xlim=(-.4,2.55),ylabel='Predicted log$_{10}$ LC$_{50}$ (mmol/L)*',title='Acute toxicity by response class')
    for _,row in a.iterrows(): D.plot([0,1],[row[H],row[C]],color='.65',alpha=.25,lw=.6)
    for i,(t,color) in enumerate([(H,BLUE),(C,GREEN)]):
        D.scatter(np.full(len(a),i),a[t],s=10,color=color,alpha=.45); y=a[t].mean(); D.scatter(i,y,s=65,marker='D',color=color,edgecolor='black',zorder=5); D.annotate(f'{y:.1f}%',(i,y),xytext=(10,0),textcoords='offset points',va='center',weight='bold')
    D.set(xticks=[0,1],xticklabels=[H,C],xlim=(-.35,1.6),ylabel='Predicted active features (%)',title='Overall biological activity')
    z=a.delta_pp.to_numpy(); lim=max(.1,np.abs(z).max()); edges=np.linspace(-lim,lim,25); hist,edges=np.histogram(z,bins=edges); centers=(edges[:-1]+edges[1:])/2
    E.bar(centers,hist,width=np.diff(edges)*.92,color=np.where(centers>0,RED,GREY)); E.axvline(0,color='.3',lw=.8); E.axvline(z.mean(),color='black',ls='--',label=f'Mean: {z.mean():+.2f} pp'); E.legend(frameon=False,fontsize=9)
    E.set(xlabel='Change in active fraction (percentage points)',ylabel='Number of assays',title='Assay-level activity shifts')
    for i,k in enumerate(CLASSES):
        y=s.loc[k,'activity_mean']; F.scatter(i,y,s=60,color=CLASS_COLORS[i],zorder=3); F.annotate(f'{y:.1f}%',(i,y),xytext=(0,9),textcoords='offset points',ha='center',weight='bold')
    F.set(xticks=range(3),xticklabels=[k.capitalize() for k in CLASSES],xlim=(-.4,2.4),ylabel='Mean predicted active assays (%)',title='Biological activity by response class'); F.set_ylim(0,max(s.activity_mean)*1.18)
    for i,x in enumerate(ax.flat):
        x.text(-.12,1.06,'ABCDEF'[i],transform=x.transAxes,fontsize=15,fontweight='bold'); x.grid(axis='y',alpha=.13); x.set_axisbelow(True)
    for ext in ['pdf','png','tiff']:
        fig.savefig(OUT/f'FIGURE_COMBINED_TOXICITY.{ext}',dpi=600 if ext!='pdf' else 300,bbox_inches='tight')
    plt.show(); plt.close(fig)
    summary={'original_features':len(ref),'linked_features':len(d),'polymers_lower_LC50':int((v<0).sum()),'mean_assay_shift_pp':float(z.mean()),'LC50_units_provisional':True,'statistical_inference':False,'original_workflow_audit_passed':True}
    (OUT/'FINAL_SUMMARY.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); print('Saved:',OUT)
    print('* LC50 units provisional. IQR describes feature dispersion, not model uncertainty. Shared features occur in both treatment populations. No mixture toxicity inference.')
if __name__=='__main__': main()
