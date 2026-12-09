# -*- coding: utf-8 -*-
"""Figure 5 evidence integration: validated CF+SIRIUS audit + independently rebuilt HS V2.
Run as one cell in Google Colab. Does not rerun SIRIUS or HS and does not overwrite source data.
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd


ROOT = Path(os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA')))
SIRIUS_ROOT = ROOT/'RESULTS'/'CHLOROFINDER_SIRIUS_CL_HS_STRICT_VALIDATION'
HS_ROOT = ROOT/'RESULTS'/'HS_REBUILT_RELAXED_FIGURE_READY_V2'
OUT = ROOT/'RESULTS'/'FIGURE5_CF_SIRIUS_HS_V2_INTEGRATED'
POLYMERS = ['TPU_Ester','TPU_Ether','TPU_Hard','PET','PCL','PA6','PS','PE','PP','PVC']
HS_POLYMERS = set(POLYMERS[3:])
MZ_PPM = 5.0
RT_SEC = 10.0


def required(path):
    if not path.is_file():
        raise FileNotFoundError(f'Required source missing: {path}\nRun the strict CF/SIRIUS and relaxed HS V2 scripts first.')
    return pd.read_csv(path, low_memory=False)


def text_id(x):
    if pd.isna(x): return ''
    s=str(x).strip()
    if s.lower() in ('','nan','none','null','<na>'): return ''
    return s[:-2] if s.endswith('.0') and s[:-2].isdigit() else s


def flag(s):
    return s.fillna(False).astype(str).str.strip().str.lower().isin(['true','1','yes'])


def number(s):
    return pd.to_numeric(s,errors='coerce')


def first(df, names, default=np.nan):
    for name in names:
        if name in df.columns: return df[name]
    return pd.Series(default,index=df.index)


def validate_hs_merge(cf,hs,polymer):
    """Join HS V2 row index to the original CF row number, verifying m/z and RT.
    No fuzzy nearest-neighbor matching: prevents accidental transfer between features.
    """
    hs=hs.copy()
    hs['source_row']=number(hs['source_row'])
    if hs['source_row'].isna().any() or hs['source_row'].duplicated().any():
        raise ValueError(f'{polymer}: HS source_row missing or repeated')
    cf=cf.copy()
    cf['CF_row_number']=number(cf['CF_row_number'])
    if cf['CF_row_number'].isna().any() or cf['CF_row_number'].duplicated().any():
        raise ValueError(f'{polymer}: strict CF row number missing or repeated')
    # Strict script's CF_row_number is 1-based CSV data row plus header (source_row=2,...).
    # HS V2's source_row is zero-based pandas index.
    cf['_source_row_zero']=cf['CF_row_number']-2
    cols=['source_row','uid','mz','rt_seconds','feature_id','candidate_HS',
          'supported_HS','formula_supported_HS','polymer_unique_supported_HS',
          'cross_polymer_shared','n_other_polymers','other_polymers',
          'n_HS_series','HS_series_ids','review_bin','formula','formula_has_cl']
    absent=[c for c in cols if c not in hs.columns]
    if absent: raise ValueError(f'{polymer}: V2 missing columns {absent}')
    h=hs[cols].rename(columns={c:'V2_'+c for c in cols if c!='source_row'})
    merged=cf.merge(h,left_on='_source_row_zero',right_on='source_row',how='left',validate='one_to_one',indicator=True)
    if not merged['_merge'].eq('both').all() or len(merged)!=len(hs):
        raise ValueError(f'{polymer}: strict CF rows and HS V2 rows do not map 1:1. '
                         'The source exports may have changed; do not force a fuzzy join.')
    cf_mz=number(first(merged,['mz','PEPMASS']))
    hs_mz=number(merged['V2_mz'])
    ppm=(cf_mz-hs_mz).abs()/cf_mz.clip(lower=1e-12)*1e6
    cf_rt=number(first(merged,['rt','RTINSECONDS']))
    hs_rt=number(merged['V2_rt_seconds'])
    rt_err=(cf_rt-hs_rt).abs()
    # Strict CF RT may be missing if RT units are ambiguous; never claim verified RT then.
    if (ppm.notna() & ppm.gt(MZ_PPM)).any() or (rt_err.notna() & rt_err.gt(RT_SEC)).any():
        bad=merged.loc[(ppm.notna() & ppm.gt(MZ_PPM)) | (rt_err.notna() & rt_err.gt(RT_SEC))]
        raise ValueError(f'{polymer}: {len(bad)} HS/CF row mismatches. Check original source versions.')
    merged['V2_join_mz_error_ppm']=ppm
    merged['V2_join_rt_error_seconds']=rt_err
    merged['V2_join_rt_verified']=rt_err.notna()
    # Confirm feature identifiers if both available.
    a=first(merged,['fid','FEATURE_ID']).map(text_id)
    b=merged['V2_feature_id'].map(text_id)
    mismatch=a.ne('') & b.ne('') & a.ne(b)
    if mismatch.any():
        raise ValueError(f'{polymer}: {int(mismatch.sum())} mismatched feature IDs in HS/CF join')
    return merged.drop(columns=['_merge'])


def triage(row):
    if not bool(row['HS_evaluated']):
        return 'HS_not_evaluated'
    hs=bool(row['supported_HS'])
    cl=bool(row['SIRIUS_Cl_formula'])
    if hs and cl: return 'Both_supported_HS_and_SIRIUS_Cl'
    if hs: return 'Supported_HS_without_SIRIUS_Cl'
    if cl: return 'SIRIUS_Cl_without_supported_HS'
    return 'Neither_supported_HS_nor_SIRIUS_Cl'


# Fail before creating final output if inputs incomplete.
strict_all=required(SIRIUS_ROOT/'00_ALL_POLYMERS_STRICT_feature_level_audit.csv')
hs_all=required(HS_ROOT/'01_ALL_CF_FEATURES_WITH_HS_FLAGS.csv')
if 'polymer' not in strict_all or 'polymer' not in hs_all:
    raise ValueError('Both source tables must contain polymer column')
if set(strict_all.polymer.dropna().unique())!=set(POLYMERS):
    raise ValueError('Strict CF/SIRIUS audit does not cover all ten polymers')
if set(hs_all.polymer.dropna().unique())!=HS_POLYMERS:
    raise ValueError('HS V2 source does not cover exactly the seven evaluated polymers')

result=[]; summary=[]; issues=[]
for p in POLYMERS:
    cf=strict_all[strict_all.polymer.eq(p)].copy()
    cf['HS_evaluated']=p in HS_POLYMERS
    cf['SIRIUS_Cl_formula']=flag(first(cf,['CF_plus_SIRIUS_Cl_formula'],False))
    cf['SIRIUS_matched']=first(cf,['SIRIUS_status'],'').eq('matched')
    if p in HS_POLYMERS:
        hs=hs_all[hs_all.polymer.eq(p)].copy()
        merged=validate_hs_merge(cf,hs,p)
        for name in ['candidate_HS','supported_HS','formula_supported_HS',
                     'polymer_unique_supported_HS','cross_polymer_shared']:
            merged[name]=flag(merged['V2_'+name])
        merged['HS_status_V2']='evaluated'
        merged['HS_Cl_formula_V2_source']=flag(merged['V2_formula_has_cl'])
        merged['SIRIUS_Cl_and_supported_HS']=merged.SIRIUS_Cl_formula & merged.supported_HS
        merged['SIRIUS_Cl_and_candidate_HS']=merged.SIRIUS_Cl_formula & merged.candidate_HS
        merged['SIRIUS_Cl_and_formula_supported_HS']=merged.SIRIUS_Cl_formula & merged.formula_supported_HS
        merged['SIRIUS_Cl_and_unique_supported_HS']=merged.SIRIUS_Cl_formula & merged.polymer_unique_supported_HS
        merged['supported_HS_without_SIRIUS_Cl']=merged.supported_HS & ~merged.SIRIUS_Cl_formula
        merged['SIRIUS_Cl_without_supported_HS']=merged.SIRIUS_Cl_formula & ~merged.supported_HS
        merged['supported_HS_shared_across_polymers']=merged.supported_HS & merged.cross_polymer_shared
        # The V2 source formula can differ from strictly matched SIRIUS formula:
        # preserve both; do not silently substitute one for the other.
        v2cl=merged.HS_Cl_formula_V2_source
        siriuscl=merged.SIRIUS_Cl_formula
        issues.append({'polymer':p,'V2_Cl_formula_vs_strict_SIRIUS_disagreements':int((v2cl!=siriuscl).sum()),
                       'V2_Cl_formula_only':int((v2cl & ~siriuscl).sum()),
                       'strict_SIRIUS_Cl_only':int((siriuscl & ~v2cl).sum()),
                       'RT_verified_rows':int(merged.V2_join_rt_verified.sum()),
                       'n_CF_rows':len(merged)})
    else:
        merged=cf.copy()
        merged['HS_status_V2']='not_evaluated'
        for name in ['candidate_HS','supported_HS','formula_supported_HS',
                     'polymer_unique_supported_HS','cross_polymer_shared',
                     'HS_Cl_formula_V2_source','SIRIUS_Cl_and_supported_HS',
                     'SIRIUS_Cl_and_candidate_HS','SIRIUS_Cl_and_formula_supported_HS',
                     'SIRIUS_Cl_and_unique_supported_HS','supported_HS_without_SIRIUS_Cl',
                     'SIRIUS_Cl_without_supported_HS','supported_HS_shared_across_polymers']:
            merged[name]=pd.NA
    merged['figure_evidence_partition']=merged.apply(triage,axis=1)
    result.append(merged)
    row={'polymer':p,'HS_evaluated':p in HS_POLYMERS,'CF_prioritized':len(merged),
         'SIRIUS_any_formula_match':int(merged.SIRIUS_matched.sum()),
         'SIRIUS_Cl_formula':int(merged.SIRIUS_Cl_formula.sum())}
    for name in ['candidate_HS','supported_HS','formula_supported_HS',
                 'polymer_unique_supported_HS','SIRIUS_Cl_and_candidate_HS',
                 'SIRIUS_Cl_and_supported_HS','SIRIUS_Cl_and_formula_supported_HS',
                 'SIRIUS_Cl_and_unique_supported_HS','supported_HS_without_SIRIUS_Cl',
                 'SIRIUS_Cl_without_supported_HS','supported_HS_shared_across_polymers']:
        row[name]=int(merged[name].fillna(False).astype(bool).sum()) if p in HS_POLYMERS else np.nan
    summary.append(row)

master=pd.concat(result,ignore_index=True,sort=False)
counts=pd.DataFrame(summary)
for _,r in counts[counts.HS_evaluated].iterrows():
    n=int(r.CF_prioritized); h=int(r.supported_HS); s=int(r.SIRIUS_Cl_formula)
    both=int(r.SIRIUS_Cl_and_supported_HS)
    assert 0<=both<=min(h,s) and h+s-both<=n
    assert both+int(r.supported_HS_without_SIRIUS_Cl)==h
    assert both+int(r.SIRIUS_Cl_without_supported_HS)==s
    assert int(r.formula_supported_HS)<=h<=int(r.candidate_HS)<=n

# Mutually exclusive categories are suitable for stacked bars.
stack=master.groupby(['polymer','figure_evidence_partition'],dropna=False).size().reset_index(name='n_features')
stack=stack.merge(counts[['polymer','CF_prioritized']],on='polymer',validate='many_to_one')
stack['percent_of_CF']=100*stack.n_features/stack.CF_prioritized
# Nested categories are NOT suitable for stacking together.
long=counts.melt(id_vars=['polymer','HS_evaluated','CF_prioritized'],
                 value_vars=['SIRIUS_Cl_formula','candidate_HS','supported_HS','formula_supported_HS',
                             'polymer_unique_supported_HS','SIRIUS_Cl_and_supported_HS',
                             'SIRIUS_Cl_and_formula_supported_HS','SIRIUS_Cl_and_unique_supported_HS'],
                 var_name='evidence_category',value_name='n_features')
long['percent_of_CF']=100*long.n_features/long.CF_prioritized
# Review list includes HS members without chlorine, preserving original research question.
review=master[(master.HS_evaluated.eq(True)) &
              (master.supported_HS.fillna(False).astype(bool) | master.SIRIUS_Cl_formula)].copy()
review['review_priority']=np.select([
    review.SIRIUS_Cl_and_formula_supported_HS.fillna(False).astype(bool),
    review.SIRIUS_Cl_and_supported_HS.fillna(False).astype(bool),
    review.supported_HS.fillna(False).astype(bool),
    review.SIRIUS_Cl_formula],
    ['A_Cl_formula_plus_formula_supported_HS','B_Cl_formula_plus_supported_HS',
     'C_supported_HS_without_Cl_requirement','D_SIRIUS_Cl_without_supported_HS'],default='other')

OUT.mkdir(parents=True,exist_ok=True)
master.to_csv(OUT/'01_MASTER_CF_SIRIUS_HS_V2_FEATURES.csv',index=False)
counts.to_csv(OUT/'02_FIGURE5_POLYMER_COUNTS.csv',index=False)
stack.to_csv(OUT/'03_FIGURE5_MUTUALLY_EXCLUSIVE_STACKED.csv',index=False)
long.to_csv(OUT/'04_FIGURE5_NESTED_CATEGORIES_LONG.csv',index=False)
review.to_csv(OUT/'05_MANUAL_REVIEW_ALL_SUPPORTED_HS_AND_SIRIUS_CL.csv',index=False)
pd.DataFrame(issues).to_csv(OUT/'06_SOURCE_FORMULA_DISAGREEMENT_AUDIT.csv',index=False)
for p in POLYMERS:
    dest=OUT/p; dest.mkdir(exist_ok=True)
    master[master.polymer.eq(p)].to_csv(dest/f'{p}_INTEGRATED_FEATURES.csv',index=False)
settings={'strict_source':str(SIRIUS_ROOT),'hs_v2_source':str(HS_ROOT),
          'HS_evaluated_polymers':sorted(HS_POLYMERS),'mz_validation_ppm':MZ_PPM,
          'rt_validation_seconds':RT_SEC,
          'interpretation':'SIRIUS chlorine-containing molecular formula is not experimental chlorine confirmation. '
                           'HS mass differences do not establish polymer origin. PVC intrinsically contains chlorine. '
                           'HS not evaluated for TPU; missing is not zero.'}
(OUT/'00_README_SETTINGS.json').write_text(json.dumps(settings,indent=2))
print('\nOUTPUT:',OUT)
print('\nFIGURE 5 SUMMARY (HS not evaluated for TPU):')
print(counts.to_string(index=False))
print('\nSOURCE DISAGREEMENT AUDIT:')
print(pd.DataFrame(issues).to_string(index=False))
print('\nFigure-ready: 02 counts, 03 mutually exclusive stacked categories, 04 nested categories.')
print('No nonchlorinated HS members were removed. Do not stack overlapping/nested counts.')
