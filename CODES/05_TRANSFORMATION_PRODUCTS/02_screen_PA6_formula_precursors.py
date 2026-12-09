# Google Colab / local Python. Links PA6 prioritized chlorine candidates to annotated precursor features.
# Install in Colab: !pip -q install pandas numpy openpyxl
from pathlib import Path
import os
import re, json
import numpy as np
import pandas as pd

USE_GOOGLE_DRIVE = False
DRIVE_ROOT = Path('/content/drive/MyDrive')
SEARCH_FOLDER_HINT = 'NEW PLASTIC STUDY'  # change if files are elsewhere; recursively searches MyDrive
OUTPUT_FOLDER = 'PA6_PRECURSOR_PRODUCT_LINKS_REBUILT'
PRIORITIZED_FILENAME = 'PA6_CF_plus_SIRIUS_Cl_formula_plus_HS.csv'
ORIGINAL_FILENAME = 'FINAL_PA6.csv'
MASS_PPM = 10
# Keep all formula-exact relationships, including cases with no intensity data.

if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    root = DRIVE_ROOT
else:
    root = Path(os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA')))

def find_file(filename):
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f'Cannot find {filename} under {root}. Change DRIVE_ROOT or filename.')
    matches.sort(key=lambda p: (SEARCH_FOLDER_HINT.lower() not in str(p).lower(),len(str(p))))
    print(f'Using {filename}: {matches[0]}')
    return matches[0]

pfile = find_file(PRIORITIZED_FILENAME)
ofile = find_file(ORIGINAL_FILENAME)
outdir = ofile.parent / OUTPUT_FOLDER
outdir.mkdir(parents=True,exist_ok=True)
priority = pd.read_csv(pfile)
# The archived strict audit has newer column names; reconnect exact feature IDs
# to the original ChloroFinder-enriched source without altering formula evidence.
if 'SIRIUS_molecularFormula' not in priority:
    cf = pd.read_csv(find_file('PA6_ChloroFinder_prioritized_ENRICHED.csv'))
    assert priority['fid'].is_unique and cf['FEATURE_ID'].is_unique
    priority = priority.merge(cf[['FEATURE_ID', 'PEPMASS', 'RTINSECONDS',
        'FILENAME', 'FEATURE_MS1_HEIGHT', 'ChloroFinder_probability', 'annotation_match_method']],
        left_on='fid', right_on='FEATURE_ID', how='left', validate='one_to_one')
    assert priority['FEATURE_ID'].notna().all()
    priority['SIRIUS_molecularFormula'] = priority['SIRIUS_formula']
    priority['SIRIUS_match_method'] = priority['annotation_match_method']
original = pd.read_csv(ofile)

ATOMIC = {'C':12.0,'H':1.00782503223,'N':14.00307400443,'O':15.99491461957,
          'Cl':34.968852682,'S':31.9720711744,'P':30.97376199842,'F':18.99840316273,
          'Br':78.9183376,'Na':22.9897692820,'Si':27.97692653465}
TOKEN = re.compile(r'(Cl|Br|Na|Si|[A-Z][a-z]?)(\d*)')

def parse_formula(value):
    if pd.isna(value): return None
    s=str(value).strip().replace(' ','')
    if not s or s.lower()=='nan':return None
    parts=TOKEN.findall(s)
    if not parts or ''.join(a+b for a,b in parts)!=s:return None
    d={}
    for element,n in parts:
        if element not in ATOMIC:return None
        d[element]=d.get(element,0)+(int(n) if n else 1)
    return {k:v for k,v in d.items() if v}

def formula_text(d):
    if d is None:return ''
    order=['C','H','N','O','Cl','Br','F','P','S','Si','Na']
    return ''.join(k+(str(d[k]) if d[k]!=1 else '') for k in order if d.get(k,0))

def add_formula(d,delta):
    if d is None:return None
    r=d.copy()
    for k,v in delta.items():r[k]=r.get(k,0)+v
    if any(v<0 for v in r.values()):return None
    return {k:v for k,v in r.items() if v}

def mass(d):return sum(ATOMIC[k]*v for k,v in d.items()) if d is not None else np.nan

def num(x):return pd.to_numeric(x,errors='coerce')

# Explicitly distinguish transformations that are formula relationships from mechanistic claims.
TRANSFORMS = [
 ('H_to_Cl',{'H':-1,'Cl':1},'Direct substitution formula; site and mechanism unknown'),
 ('2H_to_2Cl',{'H':-2,'Cl':2},'Two substitutions; mechanism unknown'),
 ('H_to_Cl_plus_O',{'H':-1,'Cl':1,'O':1},'Substitution plus net oxygen addition; exploratory'),
 ('H_to_Cl_plus_2O',{'H':-1,'Cl':1,'O':2},'Substitution plus net two oxygen additions; exploratory'),
 ('H_to_Cl_minus_2H',{'H':-3,'Cl':1},'Substitution plus net dehydrogenation; exploratory'),
 ('H_to_Cl_plus_H2O',{'H':1,'Cl':1,'O':1},'Substitution plus net hydration; exploratory'),
]

# Reference formulas are hypotheses for classification, not a database of proven chlorination products.
REFS = [
 ('epsilon-caprolactam','C6H11NO'),('6-aminocaproic acid','C6H13NO2'),
 ('PA6 cyclic dimer','C12H22N2O2'),('PA6 linear dimer','C12H24N2O3'),
 ('PA6 cyclic trimer','C18H33N3O3'),('PA6 linear trimer','C18H35N3O4'),
 ('PA6 cyclic tetramer','C24H44N4O4'),('PA6 linear tetramer','C24H46N4O5'),
]
ref_map={formula_text(parse_formula(f)):n for n,f in REFS}

original=original.copy(); priority=priority.copy()
original['_formula']=original['molecularFormula'].map(parse_formula)
priority['_formula']=priority['SIRIUS_molecularFormula'].map(parse_formula)
original['_formula_key']=original['_formula'].map(formula_text)
priority['_formula_key']=priority['_formula'].map(formula_text)

# Index every original feature by formula (multiple distinct features can share a formula).
index={k:g for k,g in original.groupby('_formula_key') if k}

rows=[]
for _,target in priority.iterrows():
    tformula=target['_formula']
    if tformula is None:continue
    for transform,delta,interpretation in TRANSFORMS:
        # Invert the precursor-to-product transformation to find the precursor formula.
        precursor_formula=add_formula(tformula,{k:-v for k,v in delta.items()})
        if precursor_formula is None:continue
        precursor_key=formula_text(precursor_formula)
        if precursor_key not in index:continue
        for _,source in index[precursor_key].iterrows():
            source_mass=mass(precursor_formula);target_mass=mass(tformula)
            chl=num(target.get('FEATURE_MS1_HEIGHT',np.nan))
            a=num(source.get('Chloro_Avg',np.nan)); b=num(source.get('Hydro_Avg',np.nan))
            ratio=(a+1)/(b+1) if pd.notna(a) and pd.notna(b) else np.nan
            is_ref=precursor_key in ref_map
            rows.append({
              'product_feature_id':target.get('FEATURE_ID'),
              'product_formula':target.get('SIRIUS_molecularFormula'),
              'product_sirius_name':target.get('SIRIUS_name',target.get('SIRIUS_putative_name')),
              'product_smiles':target.get('SIRIUS_smiles'),
              'product_precursor_mz':target.get('PEPMASS'),
              'product_rt_seconds':target.get('RTINSECONDS'),
              'product_source_file':target.get('FILENAME'),
              'product_ChloroFinder_probability':target.get('ChloroFinder_probability'),
              'product_SIRIUS_match_method':target.get('SIRIUS_match_method'),
              'precursor_feature_id':source.get('featureId'),
              'precursor_formula':source.get('molecularFormula'),
              'precursor_sirius_name':source.get('name'),
              'precursor_smiles':source.get('smiles'),
              'precursor_adduct':source.get('adduct'),
              'precursor_mz':source.get('m/z'),
              'precursor_rt_seconds':source.get('retentionTimeInSeconds'),
              'precursor_Chloro_Avg':a,'precursor_Hydro_Avg':b,
              'precursor_Chloro_to_Hydro_ratio':ratio,
              'precursor_Hydro_higher_than_Chloro': bool(b>a) if pd.notna(a) and pd.notna(b) else np.nan,
              'precursor_known_PA6_reference':ref_map.get(precursor_key,''),
              'formula_transformation':transform,
              'formula_delta_mass_Da':round(target_mass-source_mass,6),
              'transformation_note':interpretation,
              'relationship_class':('PA6_reference_formula_match' if is_ref else 'Other_formula_related_feature'),
              'evidence_level':'Formula relationship only; precursor-product conversion unverified',
              'product_chlorination_enrichment':'Not independently evaluated in prioritized file',
            })

links=pd.DataFrame(rows)
if links.empty:
    links=pd.DataFrame(columns=['product_feature_id','precursor_feature_id','formula_transformation','relationship_class'])
else:
    links=links.sort_values(['relationship_class','formula_transformation','product_feature_id'],ascending=[True,True,True])

# Also look for theoretical PA6 building-block chlorination targets, whether or not a precursor feature is observed.
reference_rows=[]
for name,f in REFS:
    fd=parse_formula(f)
    for transform,delta,note in TRANSFORMS:
        product=add_formula(fd,delta)
        if product is None:continue
        key=formula_text(product)
        matches=priority[priority['_formula_key']==key]
        for _,t in matches.iterrows():
            reference_rows.append({'PA6_reference':name,'reference_formula':f,'transformation':transform,
                'theoretical_product_formula':key,'theoretical_neutral_delta_Da':round(mass(product)-mass(fd),6),
                'matched_product_feature_id':t.get('FEATURE_ID'),
                'matched_product_name':t.get('SIRIUS_name',t.get('SIRIUS_putative_name')),
                'reference_precursor_observed_in_1010':f in set(original['molecularFormula'].astype(str)),
                'interpretation':'Reference-formula match; structure and origin not confirmed'})
references=pd.DataFrame(reference_rows,columns=['PA6_reference','reference_formula','transformation','theoretical_product_formula','theoretical_neutral_delta_Da','matched_product_feature_id','matched_product_name','reference_precursor_observed_in_1010','interpretation'])

# All prioritized candidates: preserve those with no formula-linked precursor.
summary=priority.drop(columns=['_formula','_formula_key']).copy()
if not links.empty:
    group=links.groupby('product_feature_id').agg(number_of_candidate_precursor_links=('precursor_feature_id','size'),
       number_of_distinct_precursor_features=('precursor_feature_id','nunique'),
       transformation_types=('formula_transformation',lambda s:'; '.join(sorted(set(s)))),
       PA6_reference_link=('precursor_known_PA6_reference',lambda s:'; '.join(sorted(set(v for v in s if v))))).reset_index()
    summary=summary.merge(group,left_on='FEATURE_ID',right_on='product_feature_id',how='left').drop(columns=['product_feature_id'])
else:
    summary['number_of_candidate_precursor_links']=0
    summary['PA6_reference_link']=''
summary['number_of_candidate_precursor_links']=summary['number_of_candidate_precursor_links'].fillna(0).astype(int)
summary['interpretation']='Formula-based screening only; check MS1/MS2, controls, RT, and authentic precursors'

# Separate list of observed PA6 reference precursors from original table.
precursors=original[original['_formula_key'].isin(ref_map)].drop(columns=['_formula','_formula_key']).copy()
precursors.insert(0,'PA6_reference_formula_match',precursors['molecularFormula'].map(ref_map))

paths={
 'all_links':outdir/'01_ALL_POTENTIAL_PRECURSOR_PRODUCT_LINKS.csv',
 'pa6_links':outdir/'02_PA6_BUILDING_BLOCK_PRECURSOR_LINKS.csv',
 'all_75':outdir/'03_ALL_75_PRIORITIZED_CANDIDATES_WITH_LINK_COUNTS.csv',
 'ref_targets':outdir/'04_THEORETICAL_PA6_REFERENCE_PRODUCT_MATCHES.csv',
 'precursors':outdir/'05_OBSERVED_PA6_REFERENCE_PRECURSORS.csv',
}
links.to_csv(paths['all_links'],index=False)
links[links.get('relationship_class',pd.Series(dtype=str))=='PA6_reference_formula_match'].to_csv(paths['pa6_links'],index=False)
summary.to_csv(paths['all_75'],index=False)
references.to_csv(paths['ref_targets'],index=False)
precursors.to_csv(paths['precursors'],index=False)
with pd.ExcelWriter(outdir/'PA6_PRECURSOR_PRODUCT_ANALYSIS.xlsx',engine='openpyxl') as writer:
    for name,frame in [('All_links',links),('PA6_reference_links',links[links.get('relationship_class',pd.Series(dtype=str))=='PA6_reference_formula_match']),('All_75_candidates',summary),('PA6_reference_targets',references),('Observed_PA6_precursors',precursors)]:
        frame.to_excel(writer,sheet_name=name,index=False)
metadata={'original_features':len(original),'prioritized_features':len(priority),
 'formula_related_pairs':len(links),'PA6_reference_pairs':int((links.get('relationship_class',pd.Series(dtype=str))=='PA6_reference_formula_match').sum()),
 'distinct_prioritized_features_with_links':int(links['product_feature_id'].nunique()) if len(links) else 0,
 'caveats':['Molecular formula matches do not establish chemical structure or precursor-product conversion.',
 'Product intensities are not available across both treatments in the prioritized table.',
 'The original 1010 table is an annotated subset, so absent precursors may exist in unannotated features.',
 'Adducts are not compared as neutral masses for pair selection; formula arithmetic is used.',
 'PA6 reference formulas are hypotheses, not confirmed identifications.']}
(outdir/'06_README_AND_COUNTS.json').write_text(json.dumps(metadata,indent=2))
print('\nSaved to:',outdir)
print(json.dumps(metadata,indent=2))
for p in list(paths.values())+[outdir/'PA6_PRECURSOR_PRODUCT_ANALYSIS.xlsx']:
 print('  ',p.name)
