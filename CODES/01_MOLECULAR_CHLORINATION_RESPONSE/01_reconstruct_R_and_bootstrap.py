"""Reproducible chlorination-response reconstruction using CURRENT active columns.
Run in Google Colab: %run '/content/Code_2_FINAL_combined_R_bootstrap.py'
Does not alter original quantification inputs or overwrite historical reference.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY')
INPUT = ROOT / 'CLEANED_INPUTS'
OUT = ROOT / 'RESULTS/MOLECULAR_RESPONSE_RECONSTRUCTION/COMBINED_ACTIVE_COLUMNS'
REFERENCE = ROOT / 'RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv'
FILES = {
 'TPU_Ester':'ESTER_2_quant.csv','TPU_Ether':'Ether_2_quant_v2.csv',
 'TPU_Hard':'Hard_quant_v2.csv','PET':'PET_2_quant_V2.csv',
 'PCL':'PCL_2_quant_v2.csv','PA6':'PA6_2_quantv2.csv',
 'PS':'PS_2_quant_V2.csv','PE':'PE_2_quant_V2.csv',
 'PP':'PP_2_quant_V2.csv','PVC':'PVC_2_quant_v2.csv'
}
N_BOOTSTRAP = 1000   # Reconstruction choice; historical setting unknown
SEED = 2026         # Reconstruction choice; historical seed unknown
BATCH_SIZE = 200
CONFIDENCE_THRESHOLD = 0.70
OUT.mkdir(parents=True, exist_ok=True)
try:
 from google.colab import drive
 drive.mount('/content/drive', force_remount=False)
except ImportError:
 pass


def find_columns(columns, treatment):
    pattern = (r'(?:chloro|cholor)' if treatment == 'chloro' else r'hydro(?:lysis)?') + r'[_\s-]*([123])(?=\D|$)'
    found = {}
    for col in columns:
        s = str(col).lower()
        if any(x in s for x in ['original_excluded','qc_status']):
            continue
        match = re.search(pattern, s)
        if match:
            i = int(match.group(1))
            if i in found:
                raise ValueError(f'Duplicate {treatment} replicate {i}: {found[i]} and {col}')
            found[i] = col
    if set(found) != {1,2,3}:
        raise ValueError(f'Expected {treatment} replicates 1-3; found {found}; available: {list(columns)}')
    return [found[i] for i in (1,2,3)]


def clean_intensities(df, cols):
    arr = df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    return np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)


def bootstrap_probs(h, c, epsilon, rng):
    n = h.shape[0]
    out = np.zeros((n,3), dtype=float)
    for start in range(0,n,BATCH_SIZE):
        end = min(start+BATCH_SIZE,n)
        hb = h[start:end]
        cb = c[start:end]
        # Draw independently within each treatment. Each bootstrap replicate
        # has three draws with replacement from the three active columns.
        hi = rng.integers(0,3,size=(end-start,N_BOOTSTRAP,3))
        ci = rng.integers(0,3,size=(end-start,N_BOOTSTRAP,3))
        hdraw = np.take_along_axis(hb[:,None,:],hi,axis=2)
        cdraw = np.take_along_axis(cb[:,None,:],ci,axis=2)
        rb = np.log2(cdraw+epsilon).mean(axis=2) - np.log2(hdraw+epsilon).mean(axis=2)
        out[start:end,0] = (rb < -1).mean(axis=1)
        out[start:end,1] = ((rb >= -1) & (rb <= 1)).mean(axis=1)
        out[start:end,2] = (rb > 1).mean(axis=1)
    return out


rng = np.random.default_rng(SEED)
parts, summary, column_map = [], [], []
for polymer, filename in FILES.items():
    path = INPUT / filename
    if not path.exists():
        raise FileNotFoundError(f'Missing: {path}')
    df = pd.read_csv(path,low_memory=False)
    hcols = find_columns(df.columns,'hydro')
    ccols = find_columns(df.columns,'chloro')
    column_map.append({'polymer':polymer,'source_file':filename,
                       **{f'hydro_{i+1}_column':x for i,x in enumerate(hcols)},
                       **{f'chloro_{i+1}_column':x for i,x in enumerate(ccols)}})
    h = clean_intensities(df,hcols)
    c = clean_intensities(df,ccols)
    allv = np.concatenate([h,c],axis=1)
    positives = allv[allv > 0]
    if positives.size == 0:
        raise ValueError(f'No positive intensities for {polymer}')
    epsilon = float(positives.min()/2.0)
    hn, cn = (h>0).sum(axis=1), (c>0).sum(axis=1)
    keep = (hn>=2) | (cn>=2)
    hi, ci = h[keep], c[keep]
    hn, cn = hn[keep], cn[keep]
    logh = np.log2(hi+epsilon).mean(axis=1)
    logc = np.log2(ci+epsilon).mean(axis=1)
    p = bootstrap_probs(hi,ci,epsilon,rng)
    classes = np.array(['Depleted','Persistent','Induced'],dtype=object)[p.argmax(axis=1)]
    confidence = p.max(axis=1)
    basis = np.full(len(classes),'Replicate bootstrap',dtype=object)
    gain = (cn>=2) & (hn<2)
    loss = (hn>=2) & (cn<2)
    classes[gain] = 'Induced'
    classes[loss] = 'Depleted'
    confidence[gain|loss] = 1.0
    basis[gain] = 'Detection-state gain'
    basis[loss] = 'Detection-state loss'
    filtered = df.loc[keep].reset_index(drop=True)
    result = pd.DataFrame({
        'polymer':polymer,'source_file':filename,
        'source_row_index':np.flatnonzero(keep),
        'source_row_id':filtered['row ID'] if 'row ID' in filtered else np.flatnonzero(keep),
        'mz':pd.to_numeric(filtered['row m/z'],errors='coerce'),
        'rt':pd.to_numeric(filtered['row retention time'],errors='coerce'),
        'n_hydro_replicates':3,'n_chloro_replicates':3,
        'hydro_detect_n':hn,'chloro_detect_n':cn,
        'hydro_reproducible':hn>=2,'chloro_reproducible':cn>=2,
        'mean_log2_hydro':logh,'mean_log2_chloro':logc,'R':logc-logh,
        'p_depleted':p[:,0],'p_persistent':p[:,1],'p_induced':p[:,2],
        'response_class':classes,'response_confidence':confidence,
        'classification_basis':basis,'epsilon':epsilon,
        'low_confidence':confidence<CONFIDENCE_THRESHOLD,
    })
    for i in range(3):
        result[f'hydro_{i+1}'] = hi[:,i]
        result[f'chloro_{i+1}'] = ci[:,i]
    parts.append(result)
    summary.append({'polymer':polymer,'input_rows':len(df),'retained_features':len(result),
                    'epsilon':epsilon,'depleted':int((classes=='Depleted').sum()),
                    'persistent':int((classes=='Persistent').sum()),
                    'induced':int((classes=='Induced').sum()),
                    'low_confidence':int((confidence<CONFIDENCE_THRESHOLD).sum())})
    print(f'{polymer:12} input={len(df):5} retained={len(result):5} epsilon={epsilon:.8f} '
          f'D/P/I={(classes=="Depleted").sum()}/{(classes=="Persistent").sum()}/{(classes=="Induced").sum()}')

full = pd.concat(parts,ignore_index=True)
summary_df = pd.DataFrame(summary)
full.to_csv(OUT/'FEATURE_LEVEL_CHLORINATION_RESPONSE_RECONSTRUCTED.csv',index=False)
summary_df.to_csv(OUT/'POLYMER_RESPONSE_SUMMARY.csv',index=False)
pd.DataFrame(column_map).to_csv(OUT/'ACTIVE_REPLICATE_COLUMN_MAP.csv',index=False)

# Optional reference comparison; NEVER change reconstructed data to force agreement.
if REFERENCE.exists():
    from scipy.spatial import cKDTree
    ref = pd.read_csv(REFERENCE,low_memory=False)
    details=[]
    validation=[]
    for polymer in FILES:
        cur = full.loc[full.polymer.eq(polymer)].copy().reset_index(drop=True)
        old = ref.loc[ref.polymer.eq(polymer)].copy().reset_index(drop=True)
        coords = old[['mz','rt']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        valid = np.isfinite(coords).all(axis=1)
        tree = cKDTree(np.column_stack([coords[valid,0]/0.001,coords[valid,1]/0.01])) if valid.any() else None
        ref_idx = np.flatnonzero(valid)
        used=set()
        for i,row in cur.iterrows():
            mz,rt = row['mz'],row['rt']
            if tree is None or not np.isfinite(mz) or not np.isfinite(rt):
                continue
            nearby = tree.query_ball_point([mz/0.001,rt/0.01],r=2)
            matches=[int(ref_idx[k]) for k in nearby
                     if abs(mz-coords[ref_idx[k],0]) <= max(1e-5,abs(mz)*1e-7)
                     and abs(rt-coords[ref_idx[k],1]) <= 1e-4]
            if len(matches)!=1 or matches[0] in used:
                continue
            j=matches[0]
            used.add(j)
            details.append({'polymer':polymer,'source_row_id':row['source_row_id'],
                            'mz':mz,'rt':rt,'R_reconstructed':row['R'],
                            'R_original':old.at[j,'R'],
                            'R_absolute_error':abs(row['R']-old.at[j,'R']),
                            'class_reconstructed':row['response_class'],
                            'class_original':old.at[j,'response_class'],
                            'class_match':row['response_class']==old.at[j,'response_class'],
                            'confidence_reconstructed':row['response_confidence'],
                            'confidence_original':old.at[j,'response_confidence'],
                            'basis_reconstructed':row['classification_basis'],
                            'basis_original':old.at[j,'classification_basis']})
        subset=[x for x in details if x['polymer']==polymer]
        validation.append({'polymer':polymer,'reconstructed':len(cur),'original':len(old),
                           'matched':len(subset),'unmatched_reconstructed':len(cur)-len(subset),
                           'unmatched_original':len(old)-len(subset),
                           'R_exact_1e-8':sum(x['R_absolute_error']<=1e-8 for x in subset),
                           'class_matches':sum(x['class_match'] for x in subset),
                           'class_agreement_percent':100*sum(x['class_match'] for x in subset)/len(subset) if subset else np.nan,
                           'max_R_abs_error':max((x['R_absolute_error'] for x in subset),default=np.nan)})
    pd.DataFrame(details).to_csv(OUT/'REFERENCE_FEATURE_COMPARISON.csv',index=False)
    val=pd.DataFrame(validation)
    val.to_csv(OUT/'REFERENCE_VALIDATION_SUMMARY.csv',index=False)
    print('\nVALIDATION AGAINST HISTORICAL REFERENCE:')
    print(val.to_string(index=False))
else:
    print('\nReference CSV not found; skipped historical comparison.')
print('\nRECONSTRUCTION COMPLETE. Output folder:',OUT)
print('IMPORTANT: Uses active columns as supplied, no extra QC replacement.')
print('Bootstrap iterations and seed are NEW documented reconstruction choices, not recovered historical settings.')
print('The reconstructed file is NOT claimed to be identical to the historical original.')
