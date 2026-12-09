# -*- coding: utf-8 -*-
"""Compare 128 refined Tier 1A/1B features with 111 SIRIUS-Cl + supported-HS features.
Google Colab: paste/run this entire file in a cell or execute with %run.
Uses the original saved CSVs; does not rerun any analytical pipeline.
"""
from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# SETTINGS: use Drive in Colab, or uploaded CSVs in /mnt/data for local testing.
# ---------------------------------------------------------------------------
STUDY = Path(os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA')))
MZ_TOL_PPM = 5.0
RT_TOL_SECONDS = 10.0
EXPECTED_TIER1A = 29
EXPECTED_TIER1B = 99
EXPECTED_CL_HS = 111
POLYMERS = ['TPU_Ester','TPU_Ether','TPU_Hard','PET','PCL','PA6','PS','PE','PP','PVC']

a_file = STUDY / 'RESULTS/STEP10B_REFINED_EVIDENCE_TIERS/03_TIER1A_HIGHEST_EVIDENCE_FEATURES.csv'
b_file = STUDY / 'RESULTS/STEP10B_REFINED_EVIDENCE_TIERS/04_TIER1B_HIGH_EVIDENCE_FEATURES.csv'
cl_file = STUDY / 'RESULTS/FIGURE5_CF_SIRIUS_HS_V2_INTEGRATED/01_MASTER_CF_SIRIUS_HS_V2_FEATURES.csv'
out = STUDY / 'RESULTS/COMPARE_TIER1_VS_CL_HS_CORRECTED'

for p in (a_file, b_file, cl_file):
    if not p.exists():
        raise FileNotFoundError(f'Missing input: {p}\nCheck the DATA directory.')
out.mkdir(parents=True, exist_ok=True)

def truth(series):
    return series.astype('string').str.strip().str.lower().isin(['true','1','yes','y','t'])

def id_text(value):
    if pd.isna(value):
        return ''
    s = str(value).strip()
    if not s or s.lower() in ('nan','none','null'):
        return ''
    return re.sub(r'\.0$', '', s)

def require(df, cols, name):
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise KeyError(f'{name} missing columns {missing}. Available: {df.columns.tolist()}')

# 1. Read actual source files, and validate the source-defined tiers.
a_raw = pd.read_csv(a_file, low_memory=False)
b_raw = pd.read_csv(b_file, low_memory=False)
cl_raw = pd.read_csv(cl_file, low_memory=False)
require(a_raw, ['polymer','feature_id','mz_value','rt_value','revised_evidence_tier'], 'Tier 1A')
require(b_raw, ['polymer','feature_id','mz_value','rt_value','revised_evidence_tier'], 'Tier 1B')
require(cl_raw, ['polymer','fid','mz','rt','SIRIUS_Cl_formula','supported_HS'], 'Cl+HS master')

a_raw = a_raw[a_raw.revised_evidence_tier.astype(str).str.strip().eq('Tier 1A')].copy()
b_raw = b_raw[b_raw.revised_evidence_tier.astype(str).str.strip().eq('Tier 1B')].copy()
tiers = pd.concat([a_raw,b_raw], ignore_index=True)
cl = cl_raw.loc[truth(cl_raw.SIRIUS_Cl_formula) & truth(cl_raw.supported_HS)].copy()

# 2. Standardize units explicitly: Tier rt_value is MINUTES; Cl+HS rt is SECONDS.
tiers['_polymer'] = tiers.polymer.astype(str).str.strip()
tiers['_id'] = tiers.feature_id.map(id_text)
tiers['_mz'] = pd.to_numeric(tiers.mz_value, errors='coerce')
tiers['_rt_seconds'] = pd.to_numeric(tiers.rt_value, errors='coerce') * 60.0
tiers['_row_key'] = ['T%04d' % i for i in range(len(tiers))]
cl['_polymer'] = cl.polymer.astype(str).str.strip()
cl['_id'] = cl.fid.map(id_text)
cl['_mz'] = pd.to_numeric(cl.mz, errors='coerce')
cl['_rt_seconds'] = pd.to_numeric(cl.rt, errors='coerce')
cl['_row_key'] = ['C%04d' % i for i in range(len(cl))]

print('\n'+'='*90)
print('INPUT VALIDATION')
print('Tier 1A:',len(a_raw),'expected',EXPECTED_TIER1A)
print('Tier 1B:',len(b_raw),'expected',EXPECTED_TIER1B)
print('Tier 1A + 1B:',len(tiers),'expected',EXPECTED_TIER1A+EXPECTED_TIER1B)
print('SIRIUS Cl + supported HS:',len(cl),'expected',EXPECTED_CL_HS)
print('RT units: Tier rt_value = MINUTES (converted x60); Cl+HS rt = SECONDS')
print('Tolerance: %.1f ppm and %.1f seconds' % (MZ_TOL_PPM,RT_TOL_SECONDS))
print('='*90)
if (len(a_raw),len(b_raw),len(cl)) != (EXPECTED_TIER1A,EXPECTED_TIER1B,EXPECTED_CL_HS):
    raise ValueError('Input counts do not reproduce 29/99/111. Stop and audit input versions.')
for name,d in [('Tier1',tiers),('Cl+HS',cl)]:
    missing = d[~np.isfinite(d['_mz']) | ~np.isfinite(d['_rt_seconds'])]
    if len(missing):
        raise ValueError(f'{name}: {len(missing)} rows lack numeric m/z or RT; cannot reliably match.')
    dup = d.duplicated(['_polymer','_id'],keep=False) & d['_id'].ne('')
    print(f'{name}: {int(dup.sum())} rows have non-unique polymer + feature ID (ID never used alone)')

# 3. Candidate edges must pass SAME POLYMER, BOTH m/z and RT tolerances.
#    IDs are retained for concordance checking but cannot override m/z or RT.
edge_rows = []
for polymer in sorted(set(tiers._polymer) & set(cl._polymer)):
    left = tiers[tiers._polymer.eq(polymer)]
    right = cl[cl._polymer.eq(polymer)]
    for _,a in left.iterrows():
        ppm = abs(right._mz.to_numpy(dtype=float) - float(a._mz)) / float(a._mz) * 1e6
        drt = abs(right._rt_seconds.to_numpy(dtype=float) - float(a._rt_seconds))
        idx = np.where((ppm <= MZ_TOL_PPM) & (drt <= RT_TOL_SECONDS))[0]
        for j in idx:
            b = right.iloc[int(j)]
            same_id = bool(a._id and b._id and a._id == b._id)
            edge_rows.append({
                'tier_key':a._row_key,'clhs_key':b._row_key,'polymer':polymer,
                'tier':a.revised_evidence_tier,'tier_feature_id':a._id,'clhs_fid':b._id,
                'tier_mz':a._mz,'clhs_mz':b._mz,'mz_error_ppm':float(ppm[j]),
                'tier_rt_seconds':a._rt_seconds,'clhs_rt_seconds':b._rt_seconds,
                'rt_error_seconds':float(drt[j]),'feature_id_agrees':same_id,
                'match_cost':float(ppm[j]/MZ_TOL_PPM + drt[j]/RT_TOL_SECONDS),
                'tier_formula':a.get('formula',np.nan),'sirius_formula':b.get('SIRIUS_formula',np.nan),
                'sirius_match_method':b.get('SIRIUS_method',np.nan),
                'hs_status':b.get('HS_status_V2',np.nan),
            })
edges = pd.DataFrame(edge_rows, columns=[
    'tier_key','clhs_key','polymer','tier','tier_feature_id','clhs_fid','tier_mz','clhs_mz',
    'mz_error_ppm','tier_rt_seconds','clhs_rt_seconds','rt_error_seconds','feature_id_agrees',
    'match_cost','tier_formula','sirius_formula','sirius_match_method','hs_status'])

# 4. One-to-one assignment: minimize normalized m/z+RT distance within each polymer.
#    Unmatched rows are allowed. Ambiguous alternatives are explicitly flagged.
matched_rows = []
if not edges.empty:
    degree_t = edges.groupby('tier_key').size().to_dict()
    degree_c = edges.groupby('clhs_key').size().to_dict()
    for polymer,part in edges.groupby('polymer',sort=False):
        left_keys = sorted(part.tier_key.unique())
        right_keys = sorted(part.clhs_key.unique())
        li = {v:i for i,v in enumerate(left_keys)}
        ri = {v:i for i,v in enumerate(right_keys)}
        n,m = len(left_keys),len(right_keys)
        # Dummy columns allow each Tier feature to remain unmatched at cost 3.
        # Valid edges cost <= 2, so any valid edge is preferred to an unmatched row.
        matrix = np.full((n,m+n),1e6,dtype=float)
        matrix[:,m:] = 3.0
        for _,e in part.iterrows():
            matrix[li[e.tier_key],ri[e.clhs_key]] = float(e.match_cost)
        rows,cols = linear_sum_assignment(matrix)
        lookup = {(e.tier_key,e.clhs_key):e for _,e in part.iterrows()}
        for i,j in zip(rows,cols):
            if j>=m or matrix[i,j]>=3.0:
                continue
            rec = lookup[(left_keys[i],right_keys[j])].to_dict()
            rec['n_tier_alternatives'] = degree_t[rec['tier_key']]
            rec['n_clhs_alternatives'] = degree_c[rec['clhs_key']]
            rec['ambiguous_match'] = rec['n_tier_alternatives']>1 or rec['n_clhs_alternatives']>1
            rec['match_status'] = ('REVIEW_AMBIGUOUS' if rec['ambiguous_match'] else
                                   'UNIQUE_MZ_RT_ID_AGREES' if rec['feature_id_agrees'] else
                                   'UNIQUE_MZ_RT_ID_DIFFERS_OR_MISSING')
            matched_rows.append(rec)
matched = pd.DataFrame(matched_rows,columns=list(edges.columns)+[
    'n_tier_alternatives','n_clhs_alternatives','ambiguous_match','match_status'])

# 5. Split matched/unmatched without duplicating features.
tier_keys = set(matched.tier_key) if len(matched) else set()
cl_keys = set(matched.clhs_key) if len(matched) else set()
tier_only = tiers[~tiers._row_key.isin(tier_keys)].copy()
cl_only = cl[~cl._row_key.isin(cl_keys)].copy()

summary_rows=[]
for p in POLYMERS:
    at = tiers[tiers._polymer.eq(p)]
    bt = cl[cl._polymer.eq(p)]
    mt = matched[matched.polymer.eq(p)]
    summary_rows.append({
        'polymer':p,'tier1A':int(at.revised_evidence_tier.eq('Tier 1A').sum()),
        'tier1B':int(at.revised_evidence_tier.eq('Tier 1B').sum()),
        'tier1_total':len(at),'clhs_total':len(bt),
        'overlap_all_matched':len(mt),
        'overlap_unique_unambiguous':int((~mt.ambiguous_match).sum()) if len(mt) else 0,
        'overlap_ambiguous_review':int(mt.ambiguous_match.sum()) if len(mt) else 0,
        'tier1_only':int(tier_only._polymer.eq(p).sum()),
        'clhs_only':int(cl_only._polymer.eq(p).sum()),
        'clhs_hs_evaluated':p not in ('TPU_Ester','TPU_Ether','TPU_Hard'),
    })
summary = pd.DataFrame(summary_rows)

# 6. Exports preserve ALL source columns, plus standardized matching fields.
tiers.to_csv(out/'01_TIER1A_1B_ALL.csv',index=False)
cl.to_csv(out/'02_SIRIUS_CL_AND_SUPPORTED_HS_ALL.csv',index=False)
edges.to_csv(out/'03_ALL_POTENTIAL_MATCH_EDGES.csv',index=False)
matched.to_csv(out/'04_ONE_TO_ONE_OVERLAP.csv',index=False)
tier_only.to_csv(out/'05_TIER1_ONLY.csv',index=False)
cl_only.to_csv(out/'06_CL_HS_ONLY.csv',index=False)
summary.to_csv(out/'07_OVERLAP_SUMMARY_BY_POLYMER.csv',index=False)
matched[matched.ambiguous_match].to_csv(out/'08_AMBIGUOUS_MATCHES_REVIEW.csv',index=False)
qc = pd.DataFrame([
    {'metric':'Tier 1A count','value':len(a_raw)},
    {'metric':'Tier 1B count','value':len(b_raw)},
    {'metric':'Tier 1A + 1B count','value':len(tiers)},
    {'metric':'Cl+HS count','value':len(cl)},
    {'metric':'Potential match edges','value':len(edges)},
    {'metric':'One-to-one matches (includes ambiguous)','value':len(matched)},
    {'metric':'Unique unambiguous matches','value':int((~matched.ambiguous_match).sum()) if len(matched) else 0},
    {'metric':'Ambiguous matches requiring review','value':int(matched.ambiguous_match.sum()) if len(matched) else 0},
    {'metric':'Tier-only','value':len(tier_only)},
    {'metric':'Cl+HS-only','value':len(cl_only)},
    {'metric':'Tier RT conversion','value':'minutes x 60 to seconds'},
    {'metric':'Cl+HS RT conversion','value':'already seconds'},
    {'metric':'m/z tolerance ppm','value':MZ_TOL_PPM},
    {'metric':'RT tolerance seconds','value':RT_TOL_SECONDS},
])
qc.to_csv(out/'09_QC_AUDIT.csv',index=False)

print('\nPOLYMER OVERLAP SUMMARY')
print(summary.to_string(index=False))
print('\nTOTAL MATCHED:',len(matched),'of',len(tiers),'Tier candidates and',len(cl),'Cl+HS candidates')
print('UNAMBIGUOUS:',int((~matched.ambiguous_match).sum()) if len(matched) else 0)
print('REQUIRING REVIEW:',int(matched.ambiguous_match.sum()) if len(matched) else 0)
print('TIER-ONLY:',len(tier_only),'CL+HS-ONLY:',len(cl_only))
print('PA6 OVERLAP:',len(matched[matched.polymer.eq('PA6')]))
print('\nOutputs saved to:',out)
print('NOTE: This is feature correspondence, not proof of structural identity or transformation causality.')
