# -*- coding: utf-8 -*-
"""Rebuild polymer-specific homologous series from CF-enriched source exports.
Google Colab: run this entire script. Does not overwrite earlier results.
Mass matches are hypotheses, not evidence of polymer origin or chlorination.
"""
from pathlib import Path
import os
from collections import defaultdict
import re
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA')))
SOURCE = ROOT/'RESULTS'/'CHLOROFINDER_ANNOTATION_ENRICHED'
OUT = ROOT/'RESULTS'/'HS_REBUILT_RELAXED_FIGURE_READY_V2'
OUT.mkdir(parents=True, exist_ok=True)
POLYMERS = ['PET','PCL','PA6','PS','PE','PP','PVC']
MASS = {'C':12.0,'H':1.00782503223,'N':14.00307400443,'O':15.99491461957,'Cl':34.968852682,'S':31.9720711744,'P':30.97376199842,'F':18.99840316273,'Br':78.9183376}
REPEATS = {'PET':'C10H8O4','PCL':'C6H10O2','PA6':'C6H11NO','PS':'C8H8','PE':'C2H4','PP':'C3H6','PVC':'C2H3Cl'}
# PET subunit shifts are supplementary pair relationships, never canonical oligomer series.
PET_SUBUNITS = {'PET_OXYETHYLENE':'C2H4O','PET_TEREPHTHALOYL':'C8H4O3','PET_ETHYLENE_GLYCOL':'C2H6O2'}
PPM = 10.0
CROSS_PPM = 5.0
CROSS_RT_SEC = 10.0
MAX_REPEAT_GAP = 6
MIN_MEMBERS_SUPPORTED = 3
REQUIRE_CONSECUTIVE_STRICT = False
ALLOW_UNKNOWN_ADDUCT_EXPLORATORY = True

TOKEN = re.compile(r'(Cl|Br|[A-Z][a-z]?)(\d*)')
def parse_formula(x):
    if pd.isna(x): return None
    s=str(x).strip().replace(' ','')
    if not s or s.lower() in ('nan','none','null'): return None
    pos=0; d=defaultdict(int)
    for m in TOKEN.finditer(s):
        if m.start()!=pos or m.group(1) not in MASS: return None
        d[m.group(1)]+=int(m.group(2) or 1); pos=m.end()
    return dict(d) if pos==len(s) else None

def mass_of(s):
    return sum(MASS[k]*v for k,v in parse_formula(s).items())

def formula_delta(a,b,multiple,unit):
    if a is None or b is None: return 'missing_formula'
    keys=set(a)|set(b)|set(unit)
    return 'exact' if all(b.get(k,0)-a.get(k,0)==multiple*unit.get(k,0) for k in keys) else 'conflict'

def pick(df, names):
    lower={c.lower():c for c in df.columns}
    return next((lower[n.lower()] for n in names if n.lower() in lower),None)

def string_value(v):
    if pd.isna(v): return ''
    s=str(v).strip()
    return '' if s.lower() in ('nan','none','null','') else s

def get_adduct(s):
    s=string_value(s).replace(' ','').upper()
    if not s: return ''
    # Normalize simple spelling, preserve identity; different adducts must not be compared.
    return s

def get_charge(v,adduct):
    s=string_value(v)
    if s:
        m=re.fullmatch(r'([+-]?\d+|\d+[+-]|[+-])',s)
        if m:
            nums=re.findall(r'\d+',s)
            return int(nums[0]) if nums else 1
    m=re.search(r'\](\d*)[+-]$',adduct)
    return int(m.group(1) or 1) if m else 1

def component(nodes,edges):
    parent={n:n for n in nodes}
    def root(n):
        while parent[n]!=n:
            parent[n]=parent[parent[n]]; n=parent[n]
        return n
    for a,b in edges:
        x,y=root(a),root(b)
        if x!=y: parent[y]=x
    groups=defaultdict(list)
    for n in nodes: groups[root(n)].append(n)
    return list(groups.values())

def find_edges(d,polymer,unit_formula,unit_name,canonical):
    unit_mass=mass_of(unit_formula); unit_atoms=parse_formula(unit_formula)
    rows=[]
    groups=d.groupby(['charge','adduct_group'],dropna=False)
    for (z,adduct),g in groups:
        g=g.sort_values('mz'); mz=g.mz.to_numpy(); ids=g.uid.to_numpy(); rt=g.rt_seconds.to_numpy(); formulas=g.formula_atoms.tolist()
        for i in range(len(g)):
            for j in range(i+1,len(g)):
                delta=(mz[j]-mz[i])*z
                if delta>unit_mass*MAX_REPEAT_GAP*(1+PPM*1e-6): break
                n=round(delta/unit_mass)
                if n<1 or n>MAX_REPEAT_GAP: continue
                err=(delta-n*unit_mass)/(n*unit_mass)*1e6
                if abs(err)>PPM: continue
                status=formula_delta(formulas[i],formulas[j],n,unit_atoms)
                rows.append(dict(polymer=polymer,unit_name=unit_name,unit_formula=unit_formula,unit_mass_da=unit_mass,
                    canonical_repeat=canonical,uid_low=ids[i],uid_high=ids[j],mz_low=mz[i],mz_high=mz[j],
                    rt_low_seconds=rt[i],rt_high_seconds=rt[j],charge=z,adduct_group=adduct,
                    repeat_multiple=n,observed_delta_neutral_da=delta,expected_delta_neutral_da=n*unit_mass,
                    delta_mass_error_ppm=err,formula_difference_status=status))
    return rows

all_features=[]; all_edges=[]; all_members=[]; all_series=[]; pet_extra=[]; audits=[]
for polymer in POLYMERS:
    path=SOURCE/polymer/f'{polymer}_ChloroFinder_prioritized_ENRICHED.csv'
    if not path.exists():
        hits=list(SOURCE.rglob(f'{polymer}_ChloroFinder_prioritized_ENRICHED.csv')) if SOURCE.exists() else []
        if len(hits)==1: path=hits[0]
        else:
            audits.append(dict(polymer=polymer,status='missing_or_ambiguous_input',input_file=str(path),n_features=0)); continue
    raw=pd.read_csv(path,low_memory=False)
    mzcol=pick(raw,['PEPMASS','precursor_mz','mz','m/z'])
    rtcol=pick(raw,['RTINSECONDS','rt_seconds','retention_time_seconds'])
    idcol=pick(raw,['FEATURE_ID','FEATURELIST_FEATURE_ID','feature_id'])
    fcol=pick(raw,['molecularFormula','molecular_formula','formula'])
    acol=pick(raw,['adduct','ion_adduct','precursor_adduct','adduct_name'])
    zcol=pick(raw,['CHARGE','charge','precursor_charge'])
    cfcol=pick(raw,['ChloroFinder_probability'])
    if mzcol is None: raise ValueError(f'{polymer}: no m/z column in {path}')
    d=pd.DataFrame({'polymer':polymer,'source_row':np.arange(len(raw)),
        'feature_id':raw[idcol].map(string_value) if idcol else '',
        'mz':pd.to_numeric(raw[mzcol],errors='coerce'),
        'rt_seconds':pd.to_numeric(raw[rtcol],errors='coerce') if rtcol else np.nan,
        'formula':raw[fcol].map(string_value) if fcol else '',
        'adduct':raw[acol].map(get_adduct) if acol else '',
        'charge_raw':raw[zcol].map(string_value) if zcol else '',
        'cf_probability':pd.to_numeric(raw[cfcol],errors='coerce') if cfcol else np.nan})
    d['uid']=d.apply(lambda r:f"{polymer}|row{int(r.source_row)}",axis=1)
    d['formula_atoms']=d.formula.map(parse_formula)
    d['formula_parseable']=d.formula_atoms.map(lambda x:x is not None)
    d['formula_has_cl']=d.formula_atoms.map(lambda x:bool(x and x.get('Cl',0)>0))
    d['charge']=d.apply(lambda r:get_charge(r.charge_raw,r.adduct),axis=1)
    # Unknown adducts may be included in exploratory results but cannot be strict-validated.
    d['adduct_known']=d.adduct.ne('')
    # Missing adduct is retained, but is never assumed equal to a known adduct.
    d['adduct_group']=d.adduct.where(d.adduct_known,'UNKNOWN_ADDUCT')
    d['valid_mz']=d.mz.gt(0)&np.isfinite(d.mz)&d.charge.gt(0)
    d['valid_rt']=d.rt_seconds.notna()&np.isfinite(d.rt_seconds)
    for col in raw.columns:
        if col not in d.columns: d[col]=raw[col].values
    all_features.append(d.drop(columns=['formula_atoms']))
    w=d[d.valid_mz].copy()
    edges=find_edges(w,polymer,REPEATS[polymer],'CANONICAL_BACKBONE',True)
    all_edges.extend(edges)
    if polymer=='PET':
        for label,formula in PET_SUBUNITS.items():
            pet_extra.extend(find_edges(w,polymer,formula,label,False))
    e=pd.DataFrame(edges)
    if e.empty:
        audits.append(dict(polymer=polymer,status='processed_no_pairs',input_file=str(path),n_features=len(d),n_pairs=0,n_series=0)); continue
    # Connect adjacent-repeat (n=1) pairs; conflicting known formulas are excluded.
    # A two-member chain is a candidate HS, even if no formula is available.
    qualified=e[(e.repeat_multiple==1)&(e.formula_difference_status!='conflict')]
    nodes=set(qualified.uid_low)|set(qualified.uid_high)
    comps=component(nodes,list(zip(qualified.uid_low,qualified.uid_high)))
    lookup=w.set_index('uid')
    for index,comp in enumerate(sorted(comps,key=lambda c:min(lookup.loc[x,'mz'] for x in c)),1):
        comp=sorted(comp,key=lambda x:lookup.loc[x,'mz'])
        sub=qualified[qualified.uid_low.isin(comp)&qualified.uid_high.isin(comp)]
        n_exact=int((sub.formula_difference_status=='exact').sum())
        n_missing=int((sub.formula_difference_status=='missing_formula').sum())
        n=len(comp)
        # Supported: 3+ connected members OR a formula-exact 2-member pair.
        # Formula-supported: 3+ connected members AND at least one exact edge.
        # Missing adduct is not automatic rejection; known conflicting adducts
        # cannot be linked because edges are built in separate adduct groups.
        supported=(n>=MIN_MEMBERS_SUPPORTED or (n>=2 and n_exact>=1))
        formula_supported=(n>=MIN_MEMBERS_SUPPORTED and n_exact>=1)
        category=('formula_supported_HS' if formula_supported else
                  'supported_HS' if supported else 'candidate_HS')
        sid=f'{polymer}_HS_{index:04d}'
        s=dict(polymer=polymer,series_id=sid,unit_formula=REPEATS[polymer],unit_mass_da=mass_of(REPEATS[polymer]),
            n_members=n,n_adjacent_formula_exact_edges=n_exact,n_adjacent_formula_missing_edges=n_missing,
            adduct_known_all=bool(lookup.loc[comp,'adduct_known'].all()),
            candidate_series=True,supported_series=supported,formula_supported_series=formula_supported,
            series_evidence_class=category,
            min_mz=float(lookup.loc[comp,'mz'].min()),max_mz=float(lookup.loc[comp,'mz'].max()),
            n_cl_formula=int(lookup.loc[comp,'formula_has_cl'].sum()),
            member_ids=';'.join(comp))
        all_series.append(s)
        for rank,uid in enumerate(comp):
            all_members.append(dict(polymer=polymer,uid=uid,series_id=sid,series_member_order=rank+1,
                candidate_series=True,supported_series=supported,formula_supported_series=formula_supported,
                series_evidence_class=category,series_n_members=n,
                n_adjacent_formula_exact_edges=n_exact))
    audits.append(dict(polymer=polymer,status='processed',input_file=str(path),n_features=len(d),n_pairs=len(e),n_series=len(comps)))

if not all_features: raise RuntimeError(f'No input files found under {SOURCE}')
features=pd.concat(all_features,ignore_index=True)
edges=pd.DataFrame(all_edges)
series=pd.DataFrame(all_series)
members=pd.DataFrame(all_members)
extra=pd.DataFrame(pet_extra)
# Cross-polymer recurrence is calculated over ALL CF features, not just HS members.
# Formula conflict blocks matching; missing formula is flagged as weaker identity evidence.
valid=features[features.valid_mz&features.valid_rt].sort_values('mz').reset_index(drop=True)
rec=[]; mz=valid.mz.to_numpy()
for i in range(len(valid)):
    for j in range(i+1,len(valid)):
        ppm=abs(mz[j]-mz[i])/((mz[j]+mz[i])/2)*1e6
        if ppm>CROSS_PPM: break
        a,b=valid.iloc[i],valid.iloc[j]
        if a.polymer==b.polymer or abs(a.rt_seconds-b.rt_seconds)>CROSS_RT_SEC: continue
        if a.formula and b.formula and a.formula!=b.formula: continue
        if a.adduct and b.adduct and a.adduct!=b.adduct: continue
        if a.charge!=b.charge: continue
        rec.append(dict(uid_a=a.uid,uid_b=b.uid,polymer_a=a.polymer,polymer_b=b.polymer,
            mz_error_ppm=ppm,rt_error_seconds=abs(a.rt_seconds-b.rt_seconds),
            identity_evidence=('formula_agreement' if a.formula and b.formula else 'mz_rt_only')))
recurrence=pd.DataFrame(rec)
shared=defaultdict(set)
for r in rec:
    shared[r['uid_a']].add(r['polymer_b']); shared[r['uid_b']].add(r['polymer_a'])
features['cross_polymer_shared']=features.uid.map(lambda x:bool(shared[x]))
features['n_other_polymers']=features.uid.map(lambda x:len(shared[x]))
features['other_polymers']=features.uid.map(lambda x:';'.join(sorted(shared[x])))
if not members.empty:
    member_agg=members.groupby('uid').agg(n_HS_series=('series_id','nunique'),
        supported_HS=('supported_series','max'),
        formula_supported_HS=('formula_supported_series','max'),
        HS_series_ids=('series_id',lambda x:';'.join(sorted(x)))).reset_index()
    features=features.merge(member_agg,on='uid',how='left',validate='one_to_one')
else:
    features['n_HS_series']=0; features['supported_HS']=False
    features['formula_supported_HS']=False; features['HS_series_ids']=''
features['n_HS_series']=features.n_HS_series.fillna(0).astype(int)
for col in ['supported_HS','formula_supported_HS']:
    features[col]=features[col].fillna(False).astype(bool)
features['HS_series_ids']=features.HS_series_ids.fillna('')
features['candidate_HS']=features.n_HS_series.gt(0)
features['polymer_unique_supported_HS']=features.supported_HS & ~features.cross_polymer_shared
features['candidate_HS_with_Cl_formula']=features.candidate_HS & features.formula_has_cl
features['supported_HS_with_Cl_formula']=features.supported_HS & features.formula_has_cl
features['formula_supported_HS_with_Cl_formula']=features.formula_supported_HS & features.formula_has_cl
features['polymer_unique_supported_HS_with_Cl_formula']=features.polymer_unique_supported_HS & features.formula_has_cl
# Review bins are NOT structural identification confidence categories.
features['review_bin']=np.select([
    features.polymer_unique_supported_HS_with_Cl_formula,
    features.supported_HS_with_Cl_formula,
    features.supported_HS,
    features.candidate_HS,
    features.formula_has_cl],
    ['A_unique_supported_HS_and_Cl_formula','B_supported_HS_and_Cl_formula',
     'C_supported_HS_nonchlorinated_or_unknown','D_candidate_HS','E_Cl_formula_no_HS'],
    default='F_other_CF_feature')
summary=[]
for p in POLYMERS:
    f=features[features.polymer==p]
    ss=series[series.polymer==p] if not series.empty else pd.DataFrame()
    summary.append(dict(polymer=p,CF_prioritized=len(f),repeat_formula=REPEATS[p],repeat_mass_da=mass_of(REPEATS[p]),
        candidate_HS_features=int(f.candidate_HS.sum()),
        supported_HS_features=int(f.supported_HS.sum()),
        formula_supported_HS_features=int(f.formula_supported_HS.sum()),
        polymer_unique_supported_HS_features=int(f.polymer_unique_supported_HS.sum()),
        candidate_HS_Cl_formula_features=int(f.candidate_HS_with_Cl_formula.sum()),
        supported_HS_Cl_formula_features=int(f.supported_HS_with_Cl_formula.sum()),
        formula_supported_HS_Cl_formula_features=int(f.formula_supported_HS_with_Cl_formula.sum()),
        polymer_unique_supported_HS_Cl_formula_features=int(f.polymer_unique_supported_HS_with_Cl_formula.sum()),
        cross_polymer_shared_CF_features=int(f.cross_polymer_shared.sum()),
        n_candidate_series=len(ss),
        n_supported_series=int(ss.supported_series.sum()) if not ss.empty else 0,
        n_formula_supported_series=int(ss.formula_supported_series.sum()) if not ss.empty else 0))
summary=pd.DataFrame(summary)
# Figure-ready long table for stacked counts; denominators are always original CF counts.
fig=summary.melt(id_vars=['polymer','CF_prioritized'],value_vars=[
    'candidate_HS_features','supported_HS_features','formula_supported_HS_features',
    'polymer_unique_supported_HS_features','candidate_HS_Cl_formula_features',
    'supported_HS_Cl_formula_features','formula_supported_HS_Cl_formula_features',
    'polymer_unique_supported_HS_Cl_formula_features'],
    var_name='evidence_category',value_name='n_features')
fig['percent_of_CF']=np.where(fig.CF_prioritized>0,100*fig.n_features/fig.CF_prioritized,np.nan)
# Series member table contains original feature metadata, for traceable panels.
if not members.empty:
    members=members.merge(features.drop(columns=['HS_series_ids','n_HS_series','supported_HS','formula_supported_HS','review_bin']),on=['polymer','uid'],how='left',validate='many_to_one')
for name,df in [
    ('00_INPUT_AUDIT.csv',pd.DataFrame(audits)),('01_ALL_CF_FEATURES_WITH_HS_FLAGS.csv',features),
    ('02_ALL_CANONICAL_REPEAT_PAIRS.csv',edges),('03_ALL_SERIES_MEMBERS_LONG.csv',members),
    ('04_SERIES_SUMMARY.csv',series),('05_CROSS_POLYMER_RECURRENCE_PAIRS.csv',recurrence),
    ('06_PET_NONCANONICAL_RELATIONSHIPS_SEPARATE.csv',extra),
    ('07_FIGURE_READY_POLYMER_SUMMARY.csv',summary),('08_FIGURE_READY_LONG_COUNTS.csv',fig),
    ('09_MANUAL_REVIEW_SUPPORTED_UNIQUE_CL.csv',features[features.polymer_unique_supported_HS_with_Cl_formula]),
    ('10_MANUAL_REVIEW_EXPLORATORY_HS.csv',features[features.candidate_HS])]:
    df.to_csv(OUT/name,index=False)
for p in POLYMERS:
    pdst=OUT/p;pdst.mkdir(exist_ok=True)
    features[features.polymer==p].to_csv(pdst/f'{p}_ALL_CF_HS_AUDIT.csv',index=False)
    if not series.empty: series[series.polymer==p].to_csv(pdst/f'{p}_SERIES.csv',index=False)
    if not members.empty: members[members.polymer==p].to_csv(pdst/f'{p}_SERIES_MEMBERS.csv',index=False)
print('\nOUTPUT:',OUT)
print(summary.to_string(index=False))
print('\nNOTE: candidate >=2 adjacent-repeat members; supported >=3 members OR 2 with exact formula edge; formula-supported >=3 and >=1 exact edge.')
print('Missing adduct does not automatically exclude HS. Cross-polymer matches are flagged. Cl formula is separate from HS and is not experimental Cl confirmation.')
