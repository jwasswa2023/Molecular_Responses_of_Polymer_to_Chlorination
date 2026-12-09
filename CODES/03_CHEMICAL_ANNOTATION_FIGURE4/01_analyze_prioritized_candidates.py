"""Reproduce Figure 4 candidate selection from the original scan-ID export.
Recovered scientific logic: CODE_10_FIGURE_33_POLISHED_NO_OVERLAP (19 Oct 2026).
Run: python 01_analyze_prioritized_candidates.py --inputs ./inputs --output ./results
The scan-ID table is a manually prepared upstream database-match export, not raw
SIRIUS output. Functional-group assignments are the historical curated labels.
No new annotation, score threshold, or blank criterion is applied here.
"""
from pathlib import Path
import argparse
import hashlib
import pandas as pd

POLYMERS = ['PA6','PCL','LDPE','PET','PP','PS','PVC']
GROUPS = ['Plasticizers','Slip agents, lubricants & processing aids',
          'Flame retardants & organophosphate additives','Stabilizers & antioxidants',
          'Surfactants & antistatic agents','Polymer building blocks & degradation-related chemistry']
INPUTS = ['ALL_SCAN_IDS.csv','02_PANEL_A_PRESENCE_MATRIX.csv','04_PANEL_B_FUNCTIONAL_GROUPS.csv']
EXPECTED_MD5 = ['8543491dfdd9e17213fd34ec8f8f67c4','7336bfe03d3d0169f467e2913b9f45ea','22bc29a3d1a177d5fa685bc175bf545a']

def name_key(s):
    return s.str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()

def analyze(inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    hashes = [hashlib.md5((inputs/f).read_bytes()).hexdigest() for f in INPUTS]
    pd.DataFrame({'file':INPUTS,'md5':hashes,'original_md5':EXPECTED_MD5}).to_csv(out/'INPUT_PROVENANCE.csv',index=False)
    raw = pd.read_csv(inputs/INPUTS[0], low_memory=False)
    original = pd.read_csv(inputs/INPUTS[1])
    groups = pd.read_csv(inputs/INPUTS[2])
    raw['Compound_Name'] = raw['Compound_Name'].astype('string').str.strip()
    raw['Polymer'] = raw['Polymer'].astype('string').str.strip().str.upper()
    raw['Spectrum_File'] = raw['Spectrum_File'].fillna('').astype(str).str.strip()
    raw['MQScore'] = pd.to_numeric(raw['MQScore'],errors='coerce')
    raw = raw.dropna(subset=['Compound_Name']).copy()
    raw = raw[raw.Compound_Name.ne('')].copy()
    raw['name_key'] = name_key(raw.Compound_Name)
    raw['Is_DI_Water'] = raw.Spectrum_File.str.contains(r'di[_\s-]*water',case=False,regex=True,na=False)
    excluded_keys = set(raw.loc[raw.Is_DI_Water,'name_key'])
    excluded = raw[raw.name_key.isin(excluded_keys)].copy()
    kept = raw[~raw.name_key.isin(excluded_keys)].copy()
    original['name_key'] = name_key(original.Compound.astype(str))
    meta = original[['name_key','functional_group','plot_order']].copy()
    if meta.name_key.duplicated().any(): raise ValueError('Duplicate curation names')
    group_check = groups.set_index('Compound').functional_group
    if not original.Compound.map(group_check).eq(original.functional_group).all():
        raise ValueError('Historical functional-group tables disagree')
    name_map = (kept.sort_values(['name_key','MQScore'],ascending=[True,False],na_position='last')
                .drop_duplicates('name_key').set_index('name_key').Compound_Name)
    unique_keys = set(kept.name_key)
    if unique_keys-set(meta.name_key): raise ValueError('Retained names lack historical functional groups')
    kept['Plot_Polymer'] = kept.Polymer.replace({'PE':'LDPE'})
    kept = kept[kept.Plot_Polymer.isin(POLYMERS)].copy()
    best = (kept.sort_values('MQScore',ascending=False,na_position='last').drop_duplicates('name_key')
            [['name_key','MQScore','Spectrum_File','Polymer','Scan_ID','Precursor_MZ','Retention_Time']]
            .rename(columns={'MQScore':'Best_MQScore','Spectrum_File':'Best_Score_Spectrum_File',
                             'Polymer':'Best_Score_Polymer','Scan_ID':'Best_Score_Scan_ID'}))
    presence = (kept[['name_key','Plot_Polymer']].drop_duplicates().assign(present=1)
                .pivot(index='name_key',columns='Plot_Polymer',values='present')
                .reindex(columns=POLYMERS,fill_value=0).fillna(0).astype(int).reset_index())
    df = meta.merge(presence,on='name_key',how='inner',validate='one_to_one').merge(best,on='name_key',how='left',validate='one_to_one')
    df['Compound'] = df.name_key.map(name_map)
    if set(df.name_key)!=unique_keys or not df.functional_group.isin(GROUPS).all() or df[POLYMERS].sum(axis=1).eq(0).any():
        raise ValueError('Identity or group lost during analysis')
    excluded.to_csv(out/'01_ALL_EXCLUDED_DI_WATER_ROWS.csv',index=False)
    kept.to_csv(out/'02_ALL_RETAINED_SCAN_ROWS.csv',index=False)
    cols=['Compound','Best_MQScore','Best_Score_Spectrum_File','Best_Score_Polymer','functional_group','plot_order']+POLYMERS
    df[cols].sort_values('plot_order').to_csv(out/'03_REMAINING_IDENTITIES_BEST_MQSCORE.csv',index=False)
    pd.DataFrame({'Excluded_Compound_Name':sorted(excluded.Compound_Name.dropna().unique())}).to_csv(out/'04_EXCLUDED_COMPOUND_NAMES.csv',index=False)
    df = df.sort_values('plot_order',kind='stable').reset_index(drop=True)
    df.to_csv(out/'FIGURE4_CANDIDATE_TABLE.csv',index=False)
    counts = df.groupby('functional_group')[POLYMERS].sum().reindex(GROUPS,fill_value=0).T
    counts.rename(index={'LDPE':'PE'}).to_csv(out/'PANEL_A_POLYMER_BY_GROUP_COUNTS.csv')
    df.groupby('functional_group').size().reindex(GROUPS,fill_value=0).rename('n_candidates').to_csv(out/'PANEL_B_PLOTTED_COUNTS.csv')
    print(f'Initial names: {raw.name_key.nunique()}; DI-water excluded: {len(excluded_keys)}; retained: {len(df)}')
    print(counts.sum(axis=1).to_string())
    if hashes==EXPECTED_MD5:
        assert len(df)==33 and len(excluded_keys)==22
        assert counts.sum(axis=1).tolist()==[10,14,20,7,19,12,22]
        assert df.groupby('functional_group').size().reindex(GROUPS).tolist()==[7,6,3,6,4,7]
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,default=Path(__file__).resolve().parent/'inputs')
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results')
    args=p.parse_args()
    analyze(args.inputs,args.output)
