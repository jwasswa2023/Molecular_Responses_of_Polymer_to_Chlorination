# CODE 9 V2: Original manuscript feature population only (Colab CPU)
from pathlib import Path
import re, json, hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
try:
    from google.colab import drive
    from pathlib import Path as _DrivePath
    if not _DrivePath("/content/drive/MyDrive").is_dir():
        drive.mount('/content/drive', force_remount=False)
except ImportError: pass
STUDY=Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY')
DEV=STUDY/'TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT'
INV=DEV/'00_DATA_INVENTORY'
OUT=DEV/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V2_CORRECTED'
OUT.mkdir(parents=True,exist_ok=True)
for folder in ['QUALITY_CONTROL','MASTER_DATA','TABLES','FIGURES']:
    (OUT/folder).mkdir(exist_ok=True)
FILES={'TPU_Ester':'ESTER_2_quant.csv','TPU_Ether':'Ether_2_quant_v2.csv','TPU_Hard':'Hard_quant_v2.csv','PET':'PET_2_quant_V2.csv','PCL':'PCL_2_quant_v2.csv','PA6':'PA6_2_quantv2.csv','PS':'PS_2_quant_V2.csv','PE':'PE_2_quant_V2.csv','PP':'PP_2_quant_V2.csv','PVC':'PVC_2_quant_v2.csv'}
SPECIAL={('PE','chloro'):[1,2],('TPU_Hard','chloro'):[1,3],('PCL','hydro'):[2,3]}
KEY=['polymer','feature_id']
LC='predicted_log10_LC50_candidate_mmol_L'
RANGE='fraction_selected_features_outside_training_range'
# Diagnostic thresholds, not validated applicability domains.
SCREENS={'all':None}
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

def boolean(s):
    x=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    require(x.notna().all(),'Invalid boolean column'); return x.astype(bool)

def read_original():
    # Original manuscript output is authoritative. Quantitative files are
    # used ONLY as an identity crosswalk, never for treatment processing.
    from scipy.spatial import cKDTree
    path=STUDY/'RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv'
    ref=pd.read_csv(path,low_memory=False)
    required={'polymer','mz','rt','R','response_class','classification_basis','hydro_detect_n','chloro_detect_n'}
    require(required.issubset(ref),f'Missing original columns: {required-set(ref)}')
    require(set(ref.polymer)==set(FILES),'Unexpected original polymer names')
    parts=[]
    for polymer,name in FILES.items():
        r=ref.loc[ref.polymer.eq(polymer)].copy()
        r['original_reference_row']=r.index
        q=pd.read_csv(STUDY/'CLEANED_INPUTS'/name,dtype={'row ID':str})
        qid=ids(q['row ID']); require(qid.is_unique,f'Duplicate IDs: {polymer}')
        coords=q[['row m/z','row retention time']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        valid=np.isfinite(coords).all(axis=1); ix=np.flatnonzero(valid)
        # Exact coordinate matches first; conservative rounding fallback second.
        # Never choose a nearest neighbour when multiple candidates exist.
        tree=cKDTree(coords[valid]/[.001,.01])
        matches=[None]*len(r); statuses=['unmatched']*len(r)
        errors_mz=[np.nan]*len(r); errors_rt=[np.nan]*len(r)
        refcoords=r[['mz','rt']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        used=set()
        for stage,abs_mz,ppm,rt_tol in [('matched_exact',1e-5,.1,1e-4),('matched_rounding',.001,5,.01)]:
            proposals={}
            for i,(mz,rt) in enumerate(refcoords):
                if matches[i] is not None or statuses[i] in ('ambiguous','duplicate_match'): continue
                if not np.isfinite([mz,rt]).all():
                    statuses[i]='missing_coordinates'; continue
                mt=max(abs_mz,abs(mz)*ppm*1e-6)
                radius=np.hypot(mt/.001,rt_tol/.01)+1e-9
                candidates=[ix[j] for j in tree.query_ball_point([mz/.001,rt/.01],r=radius)
                            if abs(coords[ix[j],0]-mz)<=mt and abs(coords[ix[j],1]-rt)<=rt_tol]
                if len(candidates)>1: statuses[i]='ambiguous'
                elif len(candidates)==1: proposals[i]=candidates[0]
            counts=pd.Series(list(proposals.values()),dtype=int).value_counts()
            for i,k in proposals.items():
                if k in used or counts[k]>1:
                    statuses[i]='duplicate_match'; continue
                matches[i]=qid.iloc[k]; statuses[i]=stage; used.add(k)
                errors_mz[i]=abs(coords[k,0]-refcoords[i,0]); errors_rt[i]=abs(coords[k,1]-refcoords[i,1])
        r['feature_id']=matches; r['identity_status']=statuses
        r['identity_mz_error']=errors_mz; r['identity_rt_error']=errors_rt
        parts.append(r)
    r=pd.concat(parts,ignore_index=True)
    r.to_csv(OUT/'QUALITY_CONTROL/ORIGINAL_FEATURE_LINKAGE.csv',index=False)
    matched=r.feature_id.notna()
    require(not r.loc[matched].duplicated(KEY).any(),'Duplicate original feature keys')
    print(pd.crosstab(r.polymer,r.identity_status).to_string())
    r.groupby(['polymer','identity_status']).size().rename('n').reset_index().to_csv(OUT/'QUALITY_CONTROL/IDENTITY_LINKAGE_SUMMARY.csv',index=False)
    if not matched.all(): print('WARNING: unresolved original features retained in master and coverage, excluded only from prediction summaries.')
    # Use saved treatment flags if present; otherwise interpret the original
    # saved detection counts using the original Code 2A >=2 convention.
    for condition in ['hydro','chloro']:
        flag=condition+'_reproducible'
        if flag in r: r[condition+'_present']=boolean(r[flag])
        else:
            n=pd.to_numeric(r[condition+'_detect_n'],errors='raise')
            require(n.isin([0,1,2,3]).all(),'Invalid original detection counts')
            r[condition+'_present']=n.ge(2)
    r['occurrence']=np.select([r.hydro_present&r.chloro_present,r.hydro_present,r.chloro_present],['Shared','Hydrolysis only','Chlorination only'],default='Not reproducible')
    require((r.hydro_present|r.chloro_present).all(),'Original reference contains non-retained features; inspect original treatment flags')
    r['primary_retained']=True
    r['quant_mz']=r['mz']
    return r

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
    q=read_original()
    meta=pd.read_csv(cfg['spectral_metadata'],dtype={'feature_id':str}); meta.feature_id=ids(meta.feature_id)
    require(not meta.duplicated(KEY).any(),'Duplicate spectral keys')
    master=q.merge(meta,on=KEY,how='left',validate='many_to_one',indicator=True,suffixes=('','_spectral'))
    master['spectral_linked']=master._merge.eq('both')
    master=master.drop(columns='_merge'); master['eligible']=boolean(master.eligible.fillna(False))
    master['mz_abs_difference']=(master.quant_mz-master.precursor_mz).abs()
    master['mz_verified']=master.mz_abs_difference.le(np.maximum(.01,master.quant_mz.abs()*20e-6))
    master['eligible']=master.eligible & master.mz_verified
    require(master.eligible.any(),'No verified predictions available; inspect linkage report')
    master.loc[~master.eligible].to_csv(OUT/'QUALITY_CONTROL/FEATURES_WITHOUT_VERIFIED_PREDICTIONS.csv',index=False)
    master.to_parquet(OUT/'MASTER_DATA/MASTER_FEATURE_TREATMENT_DATA.parquet',index=False)
    cov=master.groupby(['polymer','occurrence']).eligible.agg(total='size',predicted='sum').reset_index(); cov['coverage']=cov.predicted/cov.total
    cov.to_csv(OUT/'TABLES/TREATMENT_PREDICTION_COVERAGE.csv',index=False)
    eligible=master.loc[master.eligible,KEY+['feature_row','hydro_present','chloro_present','occurrence','primary_retained']]
    all_eligible=meta.loc[boolean(meta.eligible),KEY+['feature_row']]
    require(len(all_eligible)==cfg['eligible_spectra'],'Code 8 eligible count mismatch')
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
            require(len(d)==len(all_eligible) and not d.duplicated(KEY).any(),'Incomplete/duplicate endpoint predictions')
            d=d.merge(all_eligible,on=KEY,validate='one_to_one',how='left',suffixes=('','_verified'),indicator=True)
            require(d._merge.eq('both').all() and d.feature_row.eq(d.feature_row_verified).all(),'Prediction linkage mismatch')
            d=d.drop(columns=['_merge','feature_row_verified'])
            d=d.merge(eligible.drop(columns='feature_row'),on=KEY,how='inner',validate='one_to_one')
            require(len(d)==len(eligible),'Original prediction coverage mismatch')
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
    report=dict(status='COMPLETE' if master.spectral_linked.all() else 'COMPLETE_WITH_LINKAGE_GAPS',version='V2_CORRECTED',original_reference_features=len(master),unresolved_identity_features=int(master.feature_id.isna().sum()),rounding_matches=int(master.identity_status.eq('matched_rounding').sum()),original_features_without_verified_predictions=int((~master.eligible).sum()),original_features_with_predictions=int(master.eligible.sum()),models_analyzed=112,original_R_and_response_classes_preserved=True,feature_processing_performed=False,statistical_inference_performed=False,classification_scores_calibrated=False,target_documentation_pending=True,output_directory=str(OUT))
    (OUT/'FINAL_CODE_09_SUMMARY.json').write_text(json.dumps(report,indent=2)); (INV/'LATEST_CODE_09_V2_CORRECTED_CONFIGURATION.json').write_text(json.dumps(report,indent=2)); print(cov.to_string(index=False)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
