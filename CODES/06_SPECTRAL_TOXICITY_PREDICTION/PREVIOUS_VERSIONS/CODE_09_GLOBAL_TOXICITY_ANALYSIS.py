# CODE 9: Global feature-level predicted hazard comparison (Colab CPU)
from pathlib import Path
import re, json, hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except ImportError: pass
STUDY=Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY')
DEV=STUDY/'TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT'
INV=DEV/'00_DATA_INVENTORY'
OUT=DEV/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V1'
OUT.mkdir(parents=True,exist_ok=True)
for folder in ['QUALITY_CONTROL','MASTER_DATA','TABLES','FIGURES']:
    (OUT/folder).mkdir(exist_ok=True)
FILES={'TPU_Ester':'ESTER_2_quant.csv','TPU_Ether':'Ether_2_quant_v2.csv','TPU_Hard':'Hard_quant_v2.csv','PET':'PET_2_quant_V2.csv','PCL':'PCL_2_quant_v2.csv','PA6':'PA6_2_quantv2.csv','PS':'PS_2_quant_V2.csv','PE':'PE_2_quant_V2.csv','PP':'PP_2_quant_V2.csv','PVC':'PVC_2_quant_v2.csv'}
SPECIAL={('PE','chloro'):[1,2],('TPU_Hard','chloro'):[1,3],('PCL','hydro'):[2,3]}
KEY=['polymer','feature_id']
LC='predicted_log10_LC50_candidate_mmol_L'
RANGE='fraction_selected_features_outside_training_range'
# Diagnostic thresholds, not validated applicability domains.
SCREENS={'all':None,'range_1pct':0.01,'range_5pct':0.05,'range_zero':0.0}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def ids(s):
    require(s.notna().all(),'Missing feature ID')
    x=s.astype(str).str.strip().str.replace(r'^([0-9]+)\.0+$',r'\1',regex=True)
    require(x.ne('').all(),'Empty feature ID')
    return x

def replicate_columns(df,condition):
    prefix=r'(?:chloro|cholor)' if condition=='chloro' else r'hydro(?:lysis)?'
    found={}
    for col in df.columns:
        name=str(col).lower()
        if any(t in name for t in ['original_excluded','qc_status','avg']): continue
        m=re.search(prefix+r'[_\s-]*([123])(?=\D|$)',name)
        if m:
            i=int(m.group(1)); require(i not in found,f'Ambiguous replicate {col}'); found[i]=col
    require(set(found)=={1,2,3},f'Missing {condition} replicates: {found}')
    return found

def boolean(s):
    x=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    require(x.notna().all(),'Invalid boolean column'); return x.astype(bool)

def read_quant():
    parts=[]; audit=[]
    for polymer,name in FILES.items():
        path=STUDY/'CLEANED_INPUTS'/name
        df=pd.read_csv(path,dtype={'row ID':str})
        q=pd.DataFrame({'polymer':polymer,'feature_id':ids(df['row ID']), 'quant_mz':pd.to_numeric(df['row m/z'],errors='coerce'),'rt':pd.to_numeric(df['row retention time'],errors='coerce')})
        for condition in ['hydro','chloro']:
            cols=replicate_columns(df,condition); genuine=SPECIAL.get((polymer,condition),[1,2,3])
            a=df[list(cols.values())].apply(pd.to_numeric,errors='coerce').to_numpy(float)
            a=np.where(np.isfinite(a),np.maximum(a,0),0)
            g=a[:,[list(cols).index(i) for i in genuine]]
            q[condition+'_genuine_n']=len(genuine)
            q[condition+'_detect_n']=(g>0).sum(axis=1)
            q[condition+'_present']=q[condition+'_detect_n']>=2
            q[condition+'_mean_intensity']=g.mean(axis=1)
            q[condition+'_working_present']=(a>0).sum(axis=1)>=2
            for j,i in enumerate(genuine): q[f'{condition}_genuine_{i}']=g[:,j]
            audit.append(dict(polymer=polymer,condition=condition,columns=';'.join(cols[i] for i in genuine),genuine_n=len(genuine),source=str(path),SHA256=sha(path)))
        q['occurrence']=np.select([q.hydro_present&q.chloro_present,q.hydro_present,q.chloro_present],['Shared','Hydrolysis only','Chlorination only'],default='Not reproducible')
        q['working_detection_disagrees']=(q.hydro_present!=q.hydro_working_present)|(q.chloro_present!=q.chloro_working_present)
        parts.append(q)
    pd.DataFrame(audit).to_csv(OUT/'QUALITY_CONTROL/REPLICATE_AUDIT.csv',index=False)
    q=pd.concat(parts,ignore_index=True); require(not q.duplicated(KEY).any(),'Duplicate quantitative keys'); return q

def attach_r(master):
    path=STUDY/'RESULTS/MOLECULAR_RESPONSE_RECONSTRUCTION/CODE2A_RECONSTRUCTED_R.csv'
    if not path.exists():
        print('WARNING: R reconstruction absent; Code 9 continues, Code 10 not ready'); return master,False
    r=pd.read_csv(path,dtype={'source_row_id':str},low_memory=False)
    r['feature_id']=ids(r.source_row_id); require(not r.duplicated(KEY).any(),'Duplicate R keys')
    cols=[c for c in ['R','original_R','original_response_class','original_classification_basis','R_abs_error','match_status','epsilon','original_epsilon','hydro_reproducible','chloro_reproducible','mz','rt'] if c in r]
    r=r[KEY+cols].rename(columns={c:'R_audit_'+c for c in cols})
    m=master.merge(r,on=KEY,how='left',validate='one_to_one',indicator='R_link')
    linked=m.R_link.eq('both')
    require(np.allclose(m.loc[linked,'quant_mz'],m.loc[linked,'R_audit_mz'],rtol=1e-7,atol=1e-5,equal_nan=False),'R m/z mismatch')
    require(np.allclose(m.loc[linked,'rt'],m.loc[linked,'R_audit_rt'],rtol=0,atol=1e-4,equal_nan=False),'R retention time mismatch')
    m['original_R_verified']=False
    if {'R_audit_match_status','R_audit_R_abs_error','R_audit_original_R'}.issubset(m):
        m['original_R_verified']=linked&m.R_audit_match_status.eq('matched')&m.R_audit_R_abs_error.le(1e-8)&m.R_audit_original_R.notna()
    m.groupby('polymer').agg(R_linked=('R_link',lambda x:x.eq('both').sum()),R_verified=('original_R_verified','sum')).to_csv(OUT/'QUALITY_CONTROL/R_LINKAGE_SUMMARY.csv')
    return m,True

def screen(d,threshold):
    if threshold is None: return np.ones(len(d),dtype=bool)
    return (d[RANGE].le(threshold)&~boolean(d.precursor_outside_training_range)&boolean(d.precursor_range_available)&boolean(d.ion_mode_seen_in_training)).to_numpy()

def summarize(d,task):
    rows=[]; contrasts=[]
    for polymer,g in d.groupby('polymer',sort=False):
        for name,threshold in SCREENS.items():
            z=g.loc[screen(g,threshold)]
            groups={'Hydrolysis':z[z.hydro_present],'Chlorination':z[z.chloro_present],**{k:z[z.occurrence.eq(k)] for k in ['Hydrolysis only','Shared','Chlorination only']}}
            value=LC if task=='regression' else 'activity_score'
            for label,x in groups.items():
                v=x[value]; row=dict(polymer=polymer,screen=name,group=label,n=len(x),mean=v.mean(),median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75))
                if task=='classification': row.update(active_count=int(x.predicted_active.sum()),active_fraction=x.predicted_active.mean())
                rows.append(row)
            h,c=groups['Hydrolysis'],groups['Chlorination']; ho,co=groups['Hydrolysis only'],groups['Chlorination only']
            row=dict(polymer=polymer,screen=name,n_hydro=len(h),n_chloro=len(c),n_shared=len(groups['Shared']),n_hydro_only=len(ho),n_chloro_only=len(co),delta_mean_C_minus_H=c[value].mean()-h[value].mean(),delta_median_C_minus_H=c[value].median()-h[value].median(),exclusive_delta_median=co[value].median()-ho[value].median())
            if task=='classification': row.update(delta_active_fraction=c.predicted_active.mean()-h.predicted_active.mean(),exclusive_delta_active_fraction=co.predicted_active.mean()-ho.predicted_active.mean())
            contrasts.append(row)
    return pd.DataFrame(rows),pd.DataFrame(contrasts)

def main():
    cfg=json.loads((INV/'LATEST_CODE_08_CONFIGURATION.json').read_text())
    require(cfg['status']=='COMPLETE' and cfg['training_replay_passed'],'Code 8 incomplete')
    q=read_quant(); meta=pd.read_csv(cfg['spectral_metadata'],dtype={'feature_id':str}); meta.feature_id=ids(meta.feature_id)
    require(not meta.duplicated(KEY).any(),'Duplicate spectral keys')
    master=q.merge(meta,on=KEY,how='outer',validate='one_to_one',indicator=True)
    master.groupby(['polymer','_merge'],observed=True).size().to_csv(OUT/'QUALITY_CONTROL/KEY_LINKAGE.csv')
    require(master._merge.eq('both').all() and len(master)==cfg['total_spectra'],'Quantitative/spectral linkage mismatch')
    master=master.drop(columns='_merge'); master['eligible']=boolean(master.eligible)
    master['mz_abs_difference']=(master.quant_mz-master.precursor_mz).abs()
    # MGF precursor may be rounded; flag rather than silently match a discrepant identity.
    tol=np.maximum(.01,master.quant_mz.abs()*20e-6)
    master['mz_verified']=master.mz_abs_difference.le(tol)
    master.loc[~master.mz_verified].to_csv(OUT/'QUALITY_CONTROL/MZ_MISMATCHES.csv',index=False)
    require(master.loc[master.eligible,'mz_verified'].all(),'Eligible precursor mismatch; inspect MZ_MISMATCHES.csv')
    master,r_available=attach_r(master)
    master['primary_retained']=master.hydro_present|master.chloro_present
    master.to_parquet(OUT/'MASTER_DATA/MASTER_FEATURE_TREATMENT_DATA.parquet',index=False)
    cov=master.groupby(['polymer','occurrence']).eligible.agg(total='size',predicted='sum').reset_index(); cov['coverage']=cov.predicted/cov.total
    cov.to_csv(OUT/'TABLES/TREATMENT_PREDICTION_COVERAGE.csv',index=False)
    master.groupby('polymer').working_detection_disagrees.agg(['sum','size']).to_csv(OUT/'QUALITY_CONTROL/RECONSTRUCTED_DETECTION_DIFFERENCES.csv')
    eligible=master.loc[master.eligible,KEY+['feature_row','hydro_present','chloro_present','occurrence','primary_retained']]
    require(len(eligible)==cfg['eligible_spectra'],'Eligible count mismatch')
    manifest=pd.read_csv(Path(cfg['output_directory'])/'SUMMARY/MODEL_APPLICATION_MANIFEST.csv')
    require(manifest.dataset_id.is_unique and len(manifest)==112,'Unexpected model manifest')
    all_summary=[]; all_delta=[]
    for task,field in [('regression','regression_predictions_file'),('classification','classification_predictions_file')]:
        pf=pq.ParquetFile(cfg[field]); expected=set(manifest.loc[manifest.task.eq(task),'dataset_id'])
        # Code 8 writes one endpoint at a time. Buffer only one endpoint.
        writer=None; seen=set(); current=None; chunks=[]
        output=OUT/'MASTER_DATA'/f'LINKED_{task.upper()}.parquet'; partial=output.with_suffix('.partial.parquet')
        def process(chunks,current):
            nonlocal writer
            require(current not in seen and current in expected,'Unexpected/repeated endpoint')
            d=pd.concat(chunks,ignore_index=True); d.feature_id=ids(d.feature_id)
            require(len(d)==len(eligible) and not d.duplicated(KEY).any(),'Incomplete/duplicate endpoint predictions')
            d=d.merge(eligible,on=KEY,validate='one_to_one',how='left',suffixes=('','_verified'),indicator=True)
            require(d._merge.eq('both').all() and d.feature_row.eq(d.feature_row_verified).all(),'Prediction linkage mismatch')
            d=d.drop(columns=['_merge','feature_row_verified'])
            require(np.isfinite(d[LC if task=='regression' else 'activity_score']).all(),'Nonfinite predictions')
            if task=='classification':
                require(d.activity_score.between(0,1).all() and d.predicted_active.isin([0,1]).all(),'Invalid classification output')
                require(d.predicted_active.eq((d.activity_score>=d.validation_threshold).astype(int)).all(),'Threshold mismatch')
            t=pa.Table.from_pandas(d,preserve_index=False)
            if writer is None: writer=pq.ParquetWriter(partial,t.schema,compression='snappy')
            writer.write_table(t)
            s,c=summarize(d[d.primary_retained],task)
            for a in [s,c]: a['dataset_id']=current; a['endpoint_name']=d.endpoint_name.iloc[0]; a['task']=task
            all_summary.append(s); all_delta.append(c); seen.add(current)
            print(task,current,len(d),'linked')
        try:
            for batch in pf.iter_batches(batch_size=16384):
                b=batch.to_pandas()
                # Preserve contiguous endpoint runs even when a batch spans endpoints.
                for _,g in b.groupby(b.dataset_id.ne(b.dataset_id.shift()).cumsum(),sort=False):
                    k=g.dataset_id.iloc[0]
                    if current is not None and k!=current: process(chunks,current); chunks=[]
                    current=k; chunks.append(g)
            if chunks: process(chunks,current)
        finally:
            if writer is not None: writer.close()
        require(seen==expected,'Missing endpoints'); partial.replace(output)
    s=pd.concat(all_summary,ignore_index=True); c=pd.concat(all_delta,ignore_index=True)
    s.to_csv(OUT/'TABLES/ALL_TREATMENT_AND_OCCURRENCE_SUMMARIES.csv',index=False)
    c.to_csv(OUT/'TABLES/ALL_TREATMENT_CONTRASTS.csv',index=False)
    for task in ['regression','classification']:
        s[s.task.eq(task)].to_csv(OUT/'TABLES'/f'{task.upper()}_SUMMARIES.csv',index=False)
        c[c.task.eq(task)].to_csv(OUT/'TABLES'/f'{task.upper()}_CONTRASTS.csv',index=False)
    # Descriptive plots: no independent-feature p-values or mixture-risk claims.
    reg=s[(s.task=='regression')&(s.screen=='all')&s.group.isin(['Hydrolysis','Chlorination'])]
    fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(FILES))
    for label,offset,color in [('Hydrolysis',-.13,'#4C72B0'),('Chlorination',.13,'#2EAD55')]:
        z=reg[reg.group.eq(label)].set_index('polymer').reindex(FILES)
        ax.errorbar(x+offset,z['median'],yerr=[z['median']-z.q25,z.q75-z['median']],fmt='o',color=color,label=label,capsize=3)
    ax.set_xticks(x,list(FILES),rotation=35,ha='right'); ax.set_ylabel('Predicted log10 LC50 (candidate mmol/L)'); ax.legend(); fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(OUT/'FIGURES'/f'LC50_MEDIAN_IQR.{ext}',dpi=300)
    plt.close(fig)
    z=c[(c.task=='classification')&(c.screen=='all')].pivot(index='dataset_id',columns='polymer',values='delta_active_fraction').reindex(columns=FILES)*100
    fig,ax=plt.subplots(figsize=(10,19)); lim=max(1,np.nanmax(np.abs(z.to_numpy()))) if np.isfinite(z.to_numpy()).any() else 1
    im=ax.imshow(z,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim); ax.set_xticks(range(len(z.columns)),z.columns,rotation=35,ha='right'); ax.set_yticks(range(len(z)),z.index,fontsize=5); fig.colorbar(im,ax=ax,label='Change in predicted active fraction (percentage points)'); fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(OUT/'FIGURES'/f'ASSAY_ACTIVITY_SHIFT.{ext}',dpi=300)
    plt.close(fig)
    report=dict(status='COMPLETE',total_features=len(master),eligible_features=int(master.eligible.sum()),primary_retained=int(master.primary_retained.sum()),primary_retained_with_predictions=int((master.primary_retained&master.eligible).sum()),detection_disagreements=int(master.working_detection_disagrees.sum()),R_file_available=r_available,original_R_verified=int(master.get('original_R_verified',pd.Series(False,index=master.index)).sum()),models_analyzed=112,screen_thresholds=SCREENS,mz_tolerance='max(0.01 Da, 20 ppm)',statistical_inference_performed=False,classification_scores_calibrated=False,target_documentation_pending=True,output_directory=str(OUT))
    (OUT/'FINAL_CODE_09_SUMMARY.json').write_text(json.dumps(report,indent=2)); (INV/'LATEST_CODE_09_CONFIGURATION.json').write_text(json.dumps(report,indent=2)); print(cov.to_string(index=False)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
