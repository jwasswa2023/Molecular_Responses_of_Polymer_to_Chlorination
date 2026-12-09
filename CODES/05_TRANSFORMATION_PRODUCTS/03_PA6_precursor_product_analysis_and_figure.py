"""PA6 oligomer formula screening and MS/MS mirror atlas — validated shift pairs (V10).
Colab: %pip -q install pandas numpy matplotlib pyteomics psims
Run as a single Colab cell (paste this script), or python script.py.
Formula evidence and mirror spectra do NOT confirm chemical structures or reaction pathways.

V6: the ANALYSIS (formula screening, link selection, spectrum selection, fragment matching) is unchanged.
Only the figures are rebuilt:
  * every page is drawn directly as vector graphics at its FINAL size (7.2 in wide, 6-8 pt text),
    built from the mzML-derived arrays - no raster images are pasted into composites any more;
  * horizontal peak labels (formula + measured m/z) placed with a collision check, never clipped;
  * +Cl-H fragment pairs have their own colour; direct 'Product' / 'Precursor' side labels; a colour key;
  * outputs are organised in one folder:  FIGURES_MAIN / FIGURES_SI / INDIVIDUAL_PANELS / TABLES.
"""
from pathlib import Path
import os
from functools import lru_cache
from collections import Counter
import re, math, warnings, json, base64, zlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

# -------------------- USER SETTINGS --------------------
USE_COLAB_DRIVE = False
DRIVE_BASE = '/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY'
# For a local test, set USE_COLAB_DRIVE=False and BASE_DIR='/mnt/data'.
BASE_DIR = os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA'))
# Strongly recommended: exact PA6 study mzML directory, excluding TPU data.
MZML_DIR = os.environ.get("RAW_MZML_DIR")  # e.g. '/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY/PA6_MZML'
# If MZML_DIR is None, discovery is restricted to the study directory.
OUTPUT_NAME = os.environ.get('PA6_OUTPUT_NAME', 'PA6_MS1_MS2_PUBLICATION_FIGURES_V13_VERIFIED_SHIFTS')   # new output folder (subfolders are created inside it)
MS1_PPM = 12.0
MS2_PPM = 25.0  # shared-fragment matching and PA6 diagnostic annotations
SHIFT_PPM = 10.0  # stricter tolerance for +35Cl-H; ppm relative to product fragment m/z
MAX_SHIFT_LINES = 5  # highest scoring validated pairs per panel; all valid pairs audited
LABEL_ALL_SHIFT_ENDPOINTS = True  # label both exact endpoints of every orange line
MS2_PRECURSOR_DA = 0.7  # isolation target selection, NOT fragment tolerance
RT_TOL_SEC = 30.0
MIN_FRAGMENT_REL = 0.012
MAX_MIRROR_PEAKS = 90
MAX_PAIRS_PER_PRODUCT = 1  # one selected pair per product, even if many proposed links
MAX_OLIGOMER_N = 12
# ---- figure settings (V6) ----
COMPOSITE_COLUMNS = 2      # 2 = two narrow panels side by side on ONE page (A-E left, F-J right); 1 = one panel per row
COLUMN_MAJOR = True        # fill the left column first: A-E | F-J  (False = row by row: A B / C D / ...)
MAIN_PANELS_PER_PAGE = 10  # main figure: all 10 panels on one page
SI_PANELS_PER_PAGE = 7     # supplementary figures: 7 + 7 panels
SHOW_SIDE_LABELS = True    # small 'Product' / 'Precursor' labels beside each mirror spectrum
SHOW_KEY = True            # one-line colour key at the bottom of every composite page
FIG_DPI = int(os.environ.get("FIG_DPI", "600"))
# -------------------------------------------------------

if USE_COLAB_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    root = Path(DRIVE_BASE)
else:
    root = Path(BASE_DIR)
if not root.exists():
    raise FileNotFoundError(f'Study folder not found: {root}. Update DRIVE_BASE.')

try:
    from pyteomics import mzml
except ImportError as exc:
    raise RuntimeError('Install dependencies first: %pip -q install pandas numpy matplotlib pyteomics psims') from exc

link_rel = 'PA6_PRECURSOR_PRODUCT_LINKS/VALIDATED_MS2_RT_CONTROLS/01_ALL_246_LINKS_WITH_MS2_RT_CONTROLS.csv'
prod_rel = 'PA6_PRECURSOR_PRODUCT_LINKS/VALIDATED_MS2_RT_CONTROLS/04_PRIORITIZED_PRODUCTS_ONE_ROW_EACH.csv'
original_name = 'FINAL_PA6_2.csv'
links_file = root / link_rel
products_file = root / prod_rel
if not links_file.exists() or not products_file.exists():
    raise FileNotFoundError('Expected validated PA6 link and product tables under ' + str(root) + '. Run the earlier PA6 validation workflow first.')
links = pd.read_csv(links_file, low_memory=False)
products = pd.read_csv(products_file, low_memory=False)
orig_hits = list(root.rglob(original_name))
original = pd.read_csv(sorted(orig_hits, key=lambda x: len(str(x)))[0], low_memory=False) if orig_hits else pd.DataFrame()

# ---- one folder for all outputs ----
output = root / 'PA6_PRECURSOR_PRODUCT_LINKS' / OUTPUT_NAME
DIR_MAIN, DIR_SI = output / 'FIGURES_MAIN', output / 'FIGURES_SI'
DIR_IND, DIR_TAB = output / 'INDIVIDUAL_PANELS', output / 'TABLES'
for d in (DIR_MAIN, DIR_SI, DIR_IND, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)

# ============================ ANALYSIS (unchanged from V5) ============================
# Neutral chemical formulas (not ion formulas). Monoisotopic neutral masses.
ATOMS = {'C':12.0,'H':1.00782503223,'N':14.00307400443,'O':15.99491461957,
         'Cl':34.968852682,'S':31.9720711744,'P':30.973761998,'F':18.998403163,
         'Br':78.9183376}
REPEAT = {'C':6,'H':11,'N':1,'O':1}  # C6H11NO, cyclic PA6 oligomer n*repeat
WATER = {'H':2,'O':1}             # linear amino/carboxyl-ended PA6 oligomer
CHLORINATION_DELTA = ATOMS['Cl'] - ATOMS['H']

def formula_dict(f):
    if pd.isna(f): return None
    s = str(f).strip().replace(' ','')
    if not s or s.lower() == 'nan': return None
    matches = list(re.finditer(r'([A-Z][a-z]?)(\d*)',s))
    if not matches or ''.join(m.group(0) for m in matches) != s: return None
    out = Counter()
    for m in matches:
        if m.group(1) not in ATOMS: return None
        out[m.group(1)] += int(m.group(2) or 1)
    return dict(out)

def fmt_formula(d):
    if not d: return ''
    return ''.join(k + (str(d[k]) if d[k] != 1 else '') for k in ['C','H','N','O','S','P','F','Cl','Br'] if d.get(k,0)>0)

def neutral_mass(d):
    return sum(ATOMS[k]*v for k,v in d.items()) if d else np.nan

def oligomer_assignments(f):
    """STRICT exact elemental-series matches only; no arbitrary extra oxidation/end groups."""
    d = formula_dict(f)
    if d is None: return []
    cl = d.get('Cl',0)
    if cl < 1: return []
    ans=[]
    for n in range(1,MAX_OLIGOMER_N+1):
        for family,base in [('cyclic',dict((k,v*n) for k,v in REPEAT.items())),
                            ('linear_H2O',{'C':6*n,'H':11*n+2,'N':n,'O':n+1})]:
            # Up to 2*n+2 chlorine substitutions, limited by available H.
            for k in range(1,min(base['H'],2*n+2)+1):
                expected = dict(base)
                expected['H'] -= k
                expected['Cl'] = k
                if {x:v for x,v in expected.items() if v} == {x:v for x,v in d.items() if v}:
                    precursor = dict(base)
                    ans.append({'family':family,'n':n,'chlorines':k,
                                'expected_precursor_formula':fmt_formula(precursor),
                                'expected_product_formula':fmt_formula(expected),
                                'expected_precursor_neutral_mass':neutral_mass(precursor),
                                'expected_delta_mass_Da':k*CHLORINATION_DELTA})
    return ans

def num(x):
    try: return float(x)
    except (TypeError,ValueError): return np.nan

def truth(x):
    return str(x).strip().lower() in ('true','1','yes','y')

def tier_score(t):
    s=str(t).upper()
    if 'HIGH_PRIORITY' in s: return 4
    if 'MODERATE_PRIORITY' in s: return 3
    if 'EXPLORATORY' in s: return 2
    return 1

def ion_formula_mz(neutral, adduct):
    """Exact m/z for common adducts; avoid neutral-to-ion mass confusion."""
    d=formula_dict(neutral)
    if d is None: return np.nan
    m=neutral_mass(d)
    a=str(adduct).replace(' ','').upper()
    proton=1.007276466621
    if a in ('[M+H]+','M+H','[M+H]'): return m+proton
    if a in ('[M-H]-','M-H','[M-H]'): return m-proton
    if a in ('[M+NA]+','M+NA'): return m+22.989218
    if a in ('[M+NH4]+','M+NH4'): return m+18.033823
    if a in ('[M+K]+','M+K'): return m+38.963158
    if a in ('[M+2H]2+','M+2H'): return (m+2*proton)/2
    return np.nan

# Inventory: exact PA6 chlorination/hydrolysis roles; never silently include TPU controls.
mz_root = Path(MZML_DIR) if MZML_DIR else root
if not mz_root.exists(): raise FileNotFoundError(f'MZML_DIR does not exist: {mz_root}')
paths = sorted(p for p in mz_root.rglob('*') if p.is_file() and p.suffix.lower()=='.mzml')
def role(p):
    s=p.stem.lower().replace('-','_').replace(' ','_')
    if any(z in s for z in ('pa6_cholor','pa6_chloro','pa6_chlor')): return 'chlorination'
    if any(z in s for z in ('pa6_hydro','pa6_hydrol')): return 'hydrolysis'
    if 'pa6' in s and any(z in s for z in ('blank','control')): return 'PA6_control'
    return 'excluded'
files=pd.DataFrame([{'file':str(p),'name':p.name,'role':role(p)} for p in paths],columns=['file','name','role'])
files.to_csv(DIR_TAB/'MZML_INVENTORY.csv',index=False)
selected_paths=[Path(r.file) for r in files.itertuples(index=False) if r.role!='excluded']
print('Study mzML files:',files.role.value_counts().to_dict() if len(files) else {})
CACHE_PATH = root / 'SELECTED_SPECTRA' / 'PA6_selected_MS1_MS2.json'
USE_SPECTRAL_CACHE = not bool(MZML_DIR) and CACHE_PATH.is_file()
if not selected_paths and not USE_SPECTRAL_CACHE:
    raise FileNotFoundError('No PA6 mzML or selected-spectrum cache found. Set RAW_MZML_DIR.')
cached = json.loads(CACHE_PATH.read_text()) if USE_SPECTRAL_CACHE else {}

def decode_spec(spec):
    if spec is None: return None
    return {**spec, 'mz': np.asarray(spec['mz'], float), 'int': np.asarray(spec['int'], float)}

def encode_spec(spec):
    if spec is None: return None
    res = {**spec, 'mz': spec['mz'].tolist(), 'int': spec['int'].tolist()}
    if 'file' in res: res['file'] = Path(res['file']).name
    return res

# Load only MS2 scans, select by precursor isolation m/z and RT. RT units from CV metadata.
def rt_sec(s):
    scan=s.get('scanList',{}).get('scan',[])
    if not scan: return np.nan
    x=scan[0].get('scan start time')
    if x is None: return np.nan
    unit=str(getattr(x,'unit_info','') or scan[0].get('unitName','')).lower()
    # If units missing, do not guess: missing RT means precursor-mass-only selection.
    if 'minute' in unit: return float(x)*60
    if 'second' in unit: return float(x)
    return np.nan

def selected_ion(s):
    ps=s.get('precursorList',{}).get('precursor',[])
    if not ps: return np.nan
    si=ps[0].get('selectedIonList',{}).get('selectedIon',[])
    return num(si[0].get('selected ion m/z')) if si else np.nan

@lru_cache(maxsize=8)
def all_scans_from_file(path):
    """Read standard zlib/uncompressed float mzML arrays without repeated XML indexing.
    Unsupported encodings fall back to the original Pyteomics reader."""
    from lxml import etree
    ns = '{http://psi.hupo.org/ms/mzml}'
    ms1, ms2 = [], []
    try:
        for _, spec in etree.iterparse(str(path), events=('end',), tag=ns+'spectrum'):
            level = int(spec.find(ns+"cvParam[@accession='MS:1000511']").get('value'))
            rt = spec.find('.//'+ns+"cvParam[@accession='MS:1000016']")
            t = np.nan
            if rt is not None:
                unit = rt.get('unitName','').lower()
                if 'minute' in unit: t = float(rt.get('value'))*60
                elif 'second' in unit: t = float(rt.get('value'))
            arrays = {}
            for arr in spec.findall('.//'+ns+'binaryDataArray'):
                cvs = {v.get('accession') for v in arr.findall(ns+'cvParam')}
                if 'MS:1000514' in cvs: key = 'mz'
                elif 'MS:1000515' in cvs: key = 'intensity'
                else: continue
                if 'MS:1000523' in cvs: dtype='<f8'
                elif 'MS:1000521' in cvs: dtype='<f4'
                else: raise ValueError('Unsupported float encoding')
                raw = base64.b64decode(arr.findtext(ns+'binary') or '')
                if 'MS:1000574' in cvs: raw = zlib.decompress(raw)
                elif 'MS:1000576' not in cvs: raise ValueError('Unsupported compression')
                arrays[key] = np.frombuffer(raw, dtype=dtype).astype(float)
            m, y = arrays.get('mz', np.array([])), arrays.get('intensity', np.array([]))
            if len(m) and len(m)==len(y):
                if level == 1: ms1.append((t,m,y))
                elif level == 2:
                    ion = spec.find('.//'+ns+"selectedIon/"+ns+"cvParam[@accession='MS:1000744']")
                    pm = float(ion.get('value')) if ion is not None else np.nan
                    if np.isfinite(pm): ms2.append((pm,t,m,y))
            spec.clear()
            while spec.getprevious() is not None: del spec.getparent()[0]
        return ms1, ms2
    except Exception:
        # Preserve original reader support for other mzML encodings.
        ms1, ms2 = [], []
        with mzml.MzML(str(path)) as reader:
            for spec in reader:
                m=np.asarray(spec.get('m/z array',[]),float)
                y=np.asarray(spec.get('intensity array',[]),float)
                if not len(m) or len(m)!=len(y): continue
                level=int(spec.get('ms level',0))
                if level==1: ms1.append((rt_sec(spec),m,y))
                elif level==2 and np.isfinite(selected_ion(spec)): ms2.append((selected_ion(spec),rt_sec(spec),m,y))
        return ms1,ms2

def scans_from_file(path):
    return all_scans_from_file(path)[1]

def best_spectrum(target_mz, rt, preferred_role):
    if not np.isfinite(num(target_mz)) or not selected_paths: return None
    target_mz=num(target_mz); rt=num(rt)
    ranked=[]
    for p in selected_paths:
        r=role(p)
        for pm,t,mz,it in scans_from_file(str(p)):
            delta=abs(pm-target_mz)
            if delta>MS2_PRECURSOR_DA: continue
            if np.isfinite(rt) and np.isfinite(t) and abs(t-rt)>RT_TOL_SEC: continue
            # Do not use missing RT scans when a target RT is known: prevents wrong isomer pairing.
            if np.isfinite(rt) and not np.isfinite(t): continue
            role_penalty=0 if r==preferred_role else (1 if r in ('chlorination','hydrolysis') else 2)
            score=(role_penalty, abs(t-rt) if np.isfinite(rt) else 0, delta, -float(np.max(it)))
            ranked.append((score,{'mz':mz,'int':it,'file':str(p),'role':r,
                                  'scan_rt_sec':t,'scan_precursor_mz':pm,'precursor_mz_error_Da':delta}))
    return min(ranked,key=lambda a:a[0])[1] if ranked else None

def clean_peaks(spec):
    if spec is None: return np.array([]),np.array([])
    mz,it=spec['mz'],spec['int']
    mask=np.isfinite(mz)&np.isfinite(it)&(mz>=40)&(it>0)
    mz,it=mz[mask],it[mask]
    if not len(it): return np.array([]),np.array([])
    it=it/it.max()*100
    mask=it>=MIN_FRAGMENT_REL*100
    mz,it=mz[mask],it[mask]
    if len(it)>MAX_MIRROR_PEAKS:
        ix=np.argsort(it)[-MAX_MIRROR_PEAKS:];mz,it=mz[ix],it[ix]
    ix=np.argsort(mz)
    return mz[ix],it[ix]

# Match measured MS/MS fragment m/z values, not plotted/rounded labels.
# A +Cl-H pair is valid ONLY if product m/z - precursor m/z matches
# the exact 35Cl-H mass difference within SHIFT_PPM, relative to product m/z.
# Each fragment can be assigned at most once across shared and shifted pairs.
def modified_cosine_evidence(prod, pre, ppm=MS2_PPM):
    pm, pi = clean_peaks(prod)
    qm, qi = clean_peaks(pre)
    if not len(pm) or not len(qm):
        return np.nan, [], []
    a = np.sqrt(np.maximum(pi, 0.0))
    b = np.sqrt(np.maximum(qi, 0.0))
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    edges = []
    for i, x in enumerate(pm):
        for j, y in enumerate(qm):
            delta = float(x - y)
            weight = float(a[i] * b[j])
            if abs(delta) <= float(x) * ppm / 1e6:
                edges.append((weight, i, j, 'shared', delta))
            shift_error = delta - CHLORINATION_DELTA
            if delta > 0 and abs(shift_error) <= float(x) * SHIFT_PPM / 1e6:
                edges.append((weight, i, j, '+Cl-H', delta))
    edges.sort(key=lambda z: (-z[0], abs(z[4] - (CHLORINATION_DELTA if z[3] == '+Cl-H' else 0))))
    used_p, used_q = set(), set()
    shared, shifted = [], []
    score = 0.0
    for weight, i, j, kind, delta in edges:
        if i in used_p or j in used_q:
            continue
        used_p.add(i)
        used_q.add(j)
        score += weight
        entry = (float(pm[i]), float(pi[i]), float(qm[j]), float(qi[j]), float(delta))
        if kind == '+Cl-H':
            assert abs((entry[0] - entry[2] - CHLORINATION_DELTA) / entry[0] * 1e6) <= SHIFT_PPM + 1e-8
            shifted.append(entry)
        else:
            shared.append(entry)
    shifted.sort(key=lambda z: -(np.sqrt(z[1] * z[3])))
    return min(float(score), 1.0), shared, shifted


def shift_audit_rows(pid, preid, shifted):
    rows = []
    for rank, (product_mz, product_int, parent_mz, parent_int, delta) in enumerate(shifted, 1):
        error_da = delta - CHLORINATION_DELTA
        error_ppm = error_da / product_mz * 1e6
        passed = (delta > 0 and abs(error_ppm) <= SHIFT_PPM)
        rows.append({
            'product_feature_id': pid,
            'precursor_feature_id': preid,
            'shift_rank': rank,
            'precursor_fragment_mz_full': parent_mz,
            'product_fragment_mz_full': product_mz,
            'precursor_relative_intensity': parent_int,
            'product_relative_intensity': product_int,
            'observed_delta_Da': delta,
            'expected_delta_Da': CHLORINATION_DELTA,
            'error_Da': error_da,
            'error_ppm_product_mz': error_ppm,
            'tolerance_ppm': SHIFT_PPM,
            'numerical_validation': 'PASS' if passed else 'FAIL',
            'orange_line_plotted': passed and rank <= MAX_SHIFT_LINES,
            'precursor_label_3dp': f'{parent_mz:.3f}',
            'product_label_3dp': f'{product_mz:.3f}',
        })
    return rows

def compare_fragments(a,b):
    """Peak-level shared/shifted matches are suggestive, not structurally diagnostic."""
    ma,ia=clean_peaks(a); mb,ib=clean_peaks(b)
    if not len(ma) or not len(mb): return 0,0,[],[]
    shared=[]; shifted=[]
    for x in ma:
        tol=x*MS2_PPM/1e6
        if np.any(np.abs(mb-x)<=tol): shared.append(float(x))
        if np.any(np.abs((x-mb)-CHLORINATION_DELTA)<=tol): shifted.append(float(x))
    return len(shared),len(shifted),shared,shifted

# Products include all 64, even those with no candidate precursor link.
products['pid']=products['product_feature_id'].astype(str).str.replace(r'\.0$','',regex=True)
links['pid']=links['product_feature_id'].astype(str).str.replace(r'\.0$','',regex=True)
# Restrict precursor search to actually observed rows, not theoretical references.
links=links[links['precursor_feature_id'].notna()].copy()
links['preid']=links['precursor_feature_id'].astype(str).str.replace(r'\.0$','',regex=True)
orig=original.copy()
if len(orig) and 'featureId' in orig:
    orig['preid']=orig['featureId'].astype(str).str.replace(r'\.0$','',regex=True)
    orig=orig.drop_duplicates('preid').set_index('preid',drop=False)
else: orig=pd.DataFrame()

summary=[]; pair_rows=[]; chosen=[]
for _,p in products.drop_duplicates('pid').iterrows():
    pid=p['pid']; pf=str(p.get('product_formula',''))
    assignments=oligomer_assignments(pf)
    candidates=links[links['pid']==pid].copy()
    if len(candidates):
        candidates['_score']=candidates['evidence_tier'].map(tier_score)
        candidates['_is_pa6_formula']=candidates['precursor_formula'].map(lambda x: any(str(x)==a['expected_precursor_formula'] for a in assignments))
        candidates['_ref']=candidates['precursor_known_PA6_reference'].map(truth)
        candidates=candidates.sort_values(['_is_pa6_formula','_score','_ref'],ascending=False)
    # Prefer formula-matched oligomer precursor over a higher generic evidence tier.
    best=candidates.iloc[0] if len(candidates) else None
    preid=str(best['preid']) if best is not None else ''
    preformula=str(best.get('precursor_formula','')) if best is not None else ''
    preobs=(preid in orig.index) if len(orig) else (best is not None)
    preadduct=str(best.get('precursor_adduct','')) if best is not None else ''
    premz=num(best.get('precursor_mz')) if best is not None else np.nan
    prert=num(best.get('precursor_rt_seconds')) if best is not None else np.nan
    if preobs and len(orig):
        oo=orig.loc[preid]
        if not np.isfinite(premz): premz=num(oo.get('m/z'))
        if not np.isfinite(prert): prert=num(oo.get('retentionTimeInSeconds'))
        if not preadduct or preadduct=='nan': preadduct=str(oo.get('adduct',''))
    expected_ion_mz=ion_formula_mz(preformula,preadduct)
    if not np.isfinite(premz): premz=expected_ion_mz
    # Matching precursor formula is a necessary condition for direct oligomer chlorination.
    direct=bool(assignments and preformula in [a['expected_precursor_formula'] for a in assignments])
    cl_count=formula_dict(pf).get('Cl',0) if formula_dict(pf) else 0
    chemical_class=('exact cyclic/linear PA6 oligomer series' if assignments else
                    'chlorinated, but not an exact simple PA6 oligomer formula' if cl_count else
                    'chlorine not present in assigned formula')
    tier=str(best.get('evidence_tier','')) if best is not None else 'NO_LINK'
    # Store all proposed pairs and their direct PA6 series compatibility.
    for _,q in candidates.iterrows():
        pair_rows.append({'product_feature_id':pid,'product_formula':pf,
                          'precursor_feature_id':q['preid'],'precursor_formula':q['precursor_formula'],
                          'evidence_tier':q.get('evidence_tier',''),
                          'matches_exact_oligomer_precursor':bool(q['_is_pa6_formula']),
                          'formula_transformation':q.get('formula_transformation','')})
    summary.append({'product_feature_id':pid,'product_formula':pf,'chlorine_count':cl_count,
                    'oligomer_formula_class':chemical_class,'oligomer_family':'|'.join(sorted(set(a['family'] for a in assignments))),
                    'oligomer_n':'|'.join(str(a['n']) for a in assignments),
                    'expected_unchlorinated_precursor_formula':'|'.join(a['expected_precursor_formula'] for a in assignments),
                    'n_proposed_links':len(candidates),'selected_precursor_feature_id':preid,
                    'selected_precursor_formula':preformula,'selected_precursor_adduct':preadduct,
                    'selected_precursor_mz':premz,'selected_precursor_rt_sec':prert,
                    'selected_link_tier':tier,'selected_precursor_observed_in_feature_table':bool(preobs),
                    'selected_precursor_matches_exact_oligomer_formula':direct,
                    'product_mz':num(p.get('product_precursor_mz')),
                    'product_rt_sec':num(p.get('product_rt_seconds')),
                    'product_chlor_over_hydro_XIC':p.get('product_chlor_over_hydro_XIC',np.nan),
                    'product_chlor_over_control_XIC':p.get('product_chlor_over_control_XIC',np.nan),
                    'product_isotope_supported_files':p.get('product_isotope_supported_files',np.nan),
                    'control_assessed_previous':p.get('product_control_assessed',np.nan),
                    'hydro_assessed_previous':p.get('product_hydro_assessed',np.nan),
                    'oligomer_identity_status':'formula-series candidate only' if assignments else 'not established',
                    'precursor_relationship_status':'proposed; not causally established' if best is not None else 'no candidate feature found'})
    chosen.append((pid,p,best))

summary=pd.DataFrame(summary)
pd.DataFrame(pair_rows).to_csv(DIR_TAB/'ALL_CANDIDATE_PRECURSOR_PAIRS.csv',index=False)

# -------------------- OPTIONAL COMPOUND NAMES --------------------
# Use names ONLY if present in the supplied feature/annotation tables.
# No formula-to-name guesses: isomeric structures cannot be distinguished by formula.
NAME_COLUMNS = [
    'compound_name', 'compound name', 'Compound Name', 'CompoundName',
    'chemical_name', 'Chemical Name', 'chemical name', 'preferred_name',
    'Preferred Name', 'compound', 'Compound', 'annotation_name',
    'annotated_name', 'candidate_name', 'candidate_identity', 'identity',
    'name', 'Name', 'IUPAC Name', 'iupac_name', 'best_match_name',
    'library_match_name', 'Library Match', 'metabolite_name',
]
PRODUCT_NAME_COLUMNS = [
    'product_compound_name', 'product_name', 'product_identity',
    'product_annotation', 'product_candidate_name',
]
PRECURSOR_NAME_COLUMNS = [
    'precursor_compound_name', 'precursor_name', 'precursor_identity',
    'precursor_annotation', 'precursor_candidate_name',
]
FEATURE_ID_COLUMNS = ['featureId', 'feature_id', 'Feature ID', 'featureID',
                      'row ID', 'row_id', 'id', 'ID']

def clean_name(value):
    if pd.isna(value): return ''
    value = str(value).strip()
    if not value or value.lower() in ('nan', 'none', 'null', 'unknown', 'unidentified',
                                      'not assigned', 'no match', '-', 'na', 'n/a'):
        return ''
    return value

def find_column(frame, options):
    lookup = {str(c).lower().replace(' ', '').replace('_', ''): c for c in frame.columns}
    for candidate in options:
        key = candidate.lower().replace(' ', '').replace('_', '')
        if key in lookup: return lookup[key]
    return None

def get_name_from_row(row, options):
    for col in options:
        if col in row.index:
            val = clean_name(row[col])
            if val: return val
    return ''

# First try explicit product/precursor columns in the validated tables.
product_names = {}
precursor_names = {}
for _, r in products.iterrows():
    pid = str(r.get('pid', '')).replace('.0', '')
    name = get_name_from_row(r, PRODUCT_NAME_COLUMNS + NAME_COLUMNS)
    if pid and name: product_names.setdefault(pid, name)
for _, r in links.iterrows():
    pid = str(r.get('pid', '')).replace('.0', '')
    preid = str(r.get('preid', '')).replace('.0', '')
    pn = get_name_from_row(r, PRODUCT_NAME_COLUMNS)
    rn = get_name_from_row(r, PRECURSOR_NAME_COLUMNS)
    if pid and pn: product_names.setdefault(pid, pn)
    if preid and rn: precursor_names.setdefault(preid, rn)

# Also inspect FINAL_PA6_2.csv, using feature IDs (not molecular formulas).
if len(original):
    id_col = find_column(original, FEATURE_ID_COLUMNS)
    name_col = find_column(original, NAME_COLUMNS)
    if id_col and name_col:
        for _, r in original[[id_col, name_col]].iterrows():
            fid = str(r[id_col]).strip().removesuffix('.0')
            name = clean_name(r[name_col])
            if fid and name:
                product_names.setdefault(fid, name)
                precursor_names.setdefault(fid, name)

summary['product_compound_name'] = summary['product_feature_id'].astype(str).map(product_names).fillna('')
summary['precursor_compound_name'] = summary['selected_precursor_feature_id'].astype(str).map(precursor_names).fillna('')
summary.to_csv(DIR_TAB/'PA6_SELECTED_PAIRS_WITH_AVAILABLE_NAMES.csv', index=False)
print('Available names: products=', (summary['product_compound_name']!='').sum(),
      'precursors=', (summary['precursor_compound_name']!='').sum())

# ==================== MS1 + MS2 ATLAS: selection helpers (unchanged) ====================
# These 24 IDs correspond to the 24 uploaded mirror-plot images.
TARGET_PRODUCT_IDS = ['1951','2292','2316','1629','1630','1820','606','1894','2006',
                      '2380','2177','1927','2224','2244','2507','2508','2531',
                      '3150','3311','1556','2031','2854','2032','1573']
MS1_RT_TOL_SEC = 30.0
MS1_WINDOW_DA = 4.2
MS1_PEAK_PPM = 12.0
ISOTOPE_DELTA_37CL = 1.99704992  # 37Cl - 35Cl
MS1_MIN_REL = 0.004
# Ion formula candidates: m/z values correspond to singly charged positive ions.
# For cyclic oligomers, the displayed formula is the NEUTRAL formula with [M+H]+.
# Mass-match only: no automatic structural confirmation.
PA6_FRAGMENTS = [
    (69.0699, 'C₅H₉⁺', 'fragment'),
    (96.0808, 'C₆H₁₀N⁺', 'fragment'),
    (114.0913, 'C₆H₁₂NO⁺', 'fragment'),
    (112.0757, 'C₆H₁₀NO⁺', 'fragment'),
    (227.1754, 'C₁₂H₂₂N₂O₂ [M+H]⁺', 'cyclic dimer candidate'),
    (340.2595, 'C₁₈H₃₃N₃O₃ [M+H]⁺', 'cyclic trimer candidate'),
    (453.3435, 'C₂₄H₄₄N₄O₄ [M+H]⁺', 'cyclic tetramer candidate'),
]
# 25 ppm is a plotting-screening threshold, NOT sufficient for identification.
# Always display measured peak m/z, not the library/theoretical value.

def ms1_scans_from_file(path):
    return all_scans_from_file(path)[0]

def find_ms1(product_mz, product_rt, product_spec):
    """Prefer MS1 scan in same chlorination run, nearest the selected MS2 scan."""
    if product_spec is None or not np.isfinite(num(product_mz)): return None
    p=product_spec['file']
    target_rt=num(product_spec.get('scan_rt_sec'))
    if not np.isfinite(target_rt): target_rt=num(product_rt)
    if not np.isfinite(target_rt): return None
    matches=[]
    for t,m,y in ms1_scans_from_file(p):
        if not np.isfinite(t) or abs(t-target_rt)>MS1_RT_TOL_SEC: continue
        keep=(m>=product_mz-1.2)&(m<=product_mz+MS1_WINDOW_DA)
        if np.any(keep): matches.append((abs(t-target_rt),t,m[keep],y[keep]))
    if not matches: return None
    _,t,m,y=min(matches,key=lambda z:z[0])
    return {'mz':m,'int':y,'rt_sec':t,'file':p}

def closest_peak(m,y,target,ppm=MS1_PEAK_PPM):
    if len(m)==0 or not np.isfinite(target): return None
    idx=np.where(abs(m-target)<=target*ppm/1e6)[0]
    if not len(idx): return None
    j=idx[np.argmax(y[idx])]
    return float(m[j]),float(y[j])

def isotope_evidence(ms1, target_mz):
    if ms1 is None: return None,None,np.nan
    m,y=ms1['mz'],ms1['int']
    mono=closest_peak(m,y,target_mz)
    heavy=closest_peak(m,y,target_mz+ISOTOPE_DELTA_37CL)
    ratio=(heavy[1]/mono[1]) if mono and heavy and mono[1]>0 else np.nan
    return mono,heavy,ratio

def pa6_fragment(mass):
    for mz,lab,kind in PA6_FRAGMENTS:
        if abs(mass-mz)<=mz*MS2_PPM/1e6: return (lab,kind)
    return None

# ============================ PUBLICATION FIGURES (V6) ============================
TEXT = '#000000'
C_PROD, C_PRE = '#C24C42', '#346EAA'           # product (top) / proposed precursor (bottom) spectra
C_FRAG, C_CYC = '#168577', '#6B3FA0'           # PA6-related fragment | cyclic-oligomer candidate [M+H]+
C_SHIFT, C_SHIFT_TXT = '#E69F00', '#8F5A00'    # +Cl-H fragment pair (own colour; was a second purple)
C_GRAY, C_M, C_M2 = '#8B9AA8', '#C24738', '#7A4DA8'
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
    'mathtext.default': 'regular',                 # subscripts/superscripts in the same font, independent of glyph coverage
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'text.color': TEXT, 'axes.labelcolor': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})

_SUB = {'₀':'0','₁':'1','₂':'2','₃':'3','₄':'4','₅':'5','₆':'6','₇':'7','₈':'8','₉':'9'}
def pretty(s):
    """Unicode sub/superscripts -> mathtext (renders identically in every font)."""
    s = re.sub('[₀-₉]+', lambda m: '$_{' + ''.join(_SUB[c] for c in m.group(0)) + '}$', s)
    return s.replace('⁺', '$^{+}$')

def pretty_formula(f):
    """'C12H21ClN2O2' -> C12H21ClN2O2 with subscripts."""
    return re.sub(r'(\d+)', r'$_{\1}$', str(f))

# panel geometry (inches) and type sizes (pt): drawn at FINAL size, so these are the printed sizes
LAYOUT = {
    1: dict(cell_w=7.20, cell_h=1.85, header=0.46, bottom=0.40, left_ms1=0.60, w_ms1=1.15, gap=0.66, right=0.22,
            font=dict(letter=14, title=8.0, axtitle=7.0, tick=6.5, label=7.0, peak=6.0, mark=7.5, small=6.3),
            lw=dict(all=0.65, frag=1.6, cyc=2.0, shift_ms=4.2, ms1_all=0.8, ms1_hi=2.0),
            max_labels=5, full_title=True, pairs_detail=True, ms2_ylabel=True, label_formula=True),
    2: dict(cell_w=3.60, cell_h=1.80, header=0.48, bottom=0.38, left_ms1=0.47, w_ms1=0.66, gap=0.38, right=0.17,
            font=dict(letter=12, title=6.8, axtitle=6.0, tick=5.8, label=6.0, peak=5.4, mark=6.6, small=5.5),
            lw=dict(all=0.5, frag=1.2, cyc=1.5, shift_ms=3.2, ms1_all=0.6, ms1_hi=1.6),
            max_labels=4, full_title=False, pairs_detail=False, ms2_ylabel=False, label_formula=False),
}

def pa6_peak_assignments(mz, inten):
    """All observed peaks matching a predefined PA6-associated reference ion."""
    hits = []
    for mass, intensity in zip(mz, inten):
        match = pa6_fragment(float(mass))
        if match is None:
            continue
        reference = min((ref for ref in PA6_FRAGMENTS if ref[1] == match[0]),
                        key=lambda ref: abs(ref[0] - mass))
        error_ppm = (float(mass) - reference[0]) / reference[0] * 1e6
        hits.append((float(mass), float(intensity), match[0], match[1],
                     float(reference[0]), float(error_ppm)))
    return sorted(hits, key=lambda item: item[0])


def draw_all_pa6_labels(ax, mz, inten, sgn, P):
    """Label EVERY observed PA6-reference peak using dedicated annotation lanes.

    Labels are distributed in 4 columns per row, rather than being discarded
    by the ordinary collision-avoidance / maximum-label algorithm.
    Fine leader lines identify the exact experimental peak being labeled.
    """
    hits = pa6_peak_assignments(mz, inten)
    if not hits:
        return hits
    from matplotlib.transforms import blended_transform_factory
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    # Allocate enough rows automatically, including when >12 ions are found.
    cols = 4
    rows = math.ceil(len(hits) / cols)
    # Keep the strip within the existing +/-150 % headroom.
    # For unusually crowded spectra, reduce font slightly instead of omitting ions.
    fontsize = min(P['font']['peak'], 5.0 if P['cell_w'] <= 3.6 else 6.0)
    if rows > 3:
        fontsize = min(fontsize, 4.5)
    for i, (mass, intensity, formula, kind, ref_mz, err) in enumerate(hits):
        row_i, col_i = divmod(i, cols)
        xfrac = (col_i + 0.5) / cols
        # Lane center is away from the peaks (all peaks <= 100%).
        # At most 3 rows are inside axes; more rows are still rendered
        # but flagged in the audit for manual inspection.
        lane_y = sgn * (113.0 + 12.0 * row_i)
        color = C_CYC if kind != 'fragment' else C_FRAG
        label = f'{mass:.3f}'
        ax.annotate(label, xy=(mass, sgn * intensity), xycoords='data',
                    xytext=(xfrac, lane_y), textcoords=transform,
                    ha='center', va='center', fontsize=fontsize,
                    fontweight='bold', color=color,
                    arrowprops=dict(arrowstyle='-', color=color,
                                    lw=0.45, alpha=0.55,
                                    shrinkA=1, shrinkB=2),
                    bbox=dict(facecolor='white', edgecolor='none',
                              alpha=0.90, pad=0.35),
                    annotation_clip=False, zorder=10)
    return hits


def place_labels(ax, renderer, mz, inten, sgn, highlighted, P, taken):
    """Secondary labels only. PA6 diagnostic peaks are labeled separately."""
    if len(mz) == 0: return
    F = P['font']; ax_bb = ax.get_window_extent(renderer)
    cands = []
    for i, x in enumerate(mz):
        if pa6_fragment(float(x)) is not None:
            continue  # Never compete with mandatory PA6 labels.
        shifted_hi = any(abs(x - h) <= x * MS2_PPM / 1e6 for h in highlighted)
        if shifted_hi:
            cands.append((2, float(inten[i]), i))
        elif inten[i] >= 35:
            cands.append((0, float(inten[i]), i))
    cands.sort(reverse=True)
    n = 0
    for _, _, i in cands:
        if n >= min(P['max_labels'], 3): break
        x, y = float(mz[i]), float(inten[i])
        shifted_hi = any(abs(x - h) <= x * MS2_PPM / 1e6 for h in highlighted)
        t = ax.annotate(f'{x:.3f}', xy=(x, sgn*y),
                        xytext=(0, 2.5*sgn), textcoords='offset points',
                        ha='center', va='bottom' if sgn > 0 else 'top',
                        fontsize=F['peak'], color=C_SHIFT_TXT if shifted_hi else TEXT,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.3),
                        clip_on=False, zorder=8)
        bb = t.get_window_extent(renderer)
        if bb.x1 > ax_bb.x1: t.set_ha('right'); bb = t.get_window_extent(renderer)
        elif bb.x0 < ax_bb.x0: t.set_ha('left'); bb = t.get_window_extent(renderer)
        if bb.x0 < ax_bb.x0 - 1 or bb.x1 > ax_bb.x1 + 1 or any(bb.overlaps(o) for o in taken):
            t.remove(); continue
        taken.append(bb); n += 1

def draw_panel(fig, left, bottom, P, row, prod, pre, ms1, letter=None):
    """One product / precursor panel (MS1 isotope pattern + MS/MS mirror spectrum) at its final size."""
    FW, FH = fig.get_size_inches(); F, LW = P['font'], P['lw']
    ax_h = P['cell_h'] - P['header'] - P['bottom']
    def axes_in(l, b, w, h): return fig.add_axes([(left + l) / FW, (bottom + b) / FH, w / FW, h / FH])
    a1 = axes_in(P['left_ms1'], P['bottom'], P['w_ms1'], ax_h)
    ms2_l = P['left_ms1'] + P['w_ms1'] + P['gap']
    a2 = axes_in(ms2_l, P['bottom'], P['cell_w'] - ms2_l - P['right'], ax_h)
    renderer = fig.canvas.get_renderer()

    # ---------------- MS1 isotope region
    product_mz = num(row['product_mz'])
    mono, heavy, ratio = isotope_evidence(ms1, product_mz)
    if ms1 is not None and len(ms1['mz']):
        m, y = ms1['mz'], ms1['int']; ymax = float(max(y)) if len(y) else 1
        yn = y / ymax * 100 if ymax > 0 else y
        a1.vlines(m, 0, yn, color=C_GRAY, lw=LW['ms1_all'])
        if mono:
            a1.vlines([mono[0]], 0, [mono[1] / ymax * 100], color=C_M, lw=LW['ms1_hi'])
            a1.text(mono[0], min(124, mono[1] / ymax * 100 + 6), 'M', ha='center', va='bottom', fontsize=F['mark'], fontweight='bold')
        if heavy:
            a1.vlines([heavy[0]], 0, [heavy[1] / ymax * 100], color=C_M2, lw=LW['ms1_hi'])
            a1.text(heavy[0], min(124, heavy[1] / ymax * 100 + 6), 'M+2', ha='center', va='bottom', fontsize=F['mark'], fontweight='bold')
        a1.set_xlim(product_mz - 0.65, product_mz + 3.15)
    else:
        a1.text(.5, .5, 'No matching\nMS1 scan', ha='center', va='center', transform=a1.transAxes, fontsize=F['small'] + 0.5)
        if np.isfinite(product_mz): a1.set_xlim(product_mz - .65, product_mz + 3.15)
    a1.set_ylim(0, 138); a1.set_yticks([0, 50, 100])
    a1.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, min_n_ticks=2))
    a1.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    a1.tick_params(axis='both', labelsize=F['tick'], length=2.5, pad=2)
    a1.set_xlabel('Precursor m/z', fontsize=F['label'], labelpad=2)
    a1.set_ylabel('Relative intensity (%)', fontsize=F['label'], labelpad=2)
    a1.set_title('MS1', loc='left', fontsize=F['axtitle'], fontweight='bold', pad=3)
    a1.grid(axis='y', alpha=.12, lw=0.5)

    # ---------------- MS/MS mirror spectrum
    ma, ia = clean_peaks(prod); mb, ib = clean_peaks(pre)
    cosine, shared, shifted = modified_cosine_evidence(prod, pre)
    high_prod = [x[0] for x in shifted[:MAX_SHIFT_LINES]]; high_pre = [x[2] for x in shifted[:MAX_SHIFT_LINES]]
    allmz = np.r_[ma, mb]
    a2.set_xlim(max(35, float(allmz.min()) - 12), float(allmz.max()) + 15) if len(allmz) else a2.set_xlim(40, 450)
    a2.set_ylim(-150, 150)                             # head-room so labels above/below the 100 % peaks stay inside the axes
    def layers(m, it, sgn, base):
        if not len(m): return
        a2.vlines(m, 0, sgn * it, color=base, lw=LW['all'], zorder=2)
        frag = np.array([pa6_fragment(x) is not None for x in m])
        a2.vlines(m[frag], 0, sgn * it[frag], color=C_FRAG, lw=LW['frag'], zorder=4)
        cyc = np.array([pa6_fragment(x) is not None and pa6_fragment(x)[1] != 'fragment' for x in m])
        a2.vlines(m[cyc], 0, sgn * it[cyc], color=C_CYC, lw=LW['cyc'], zorder=5)
    layers(ma, ia, 1, C_PROD); layers(mb, ib, -1, C_PRE)
    # Mark shared fragments (teal), and chlorine-associated +Cl-H shifted
    # fragment pairs (orange). Connect shifted pairs with subtle dashed lines.
    for x, yp, q, yq, _ in shared[:12]:
        a2.plot([x], [yp], 'o', ms=2.8, color=C_FRAG, zorder=6)
        a2.plot([q], [-yq], 'o', ms=2.8, color=C_FRAG, zorder=6)
    for x, yp, q, yq, delta in shifted[:MAX_SHIFT_LINES]:
        error_ppm = (delta - CHLORINATION_DELTA) / x * 1e6
        if not (delta > 0 and abs(error_ppm) <= SHIFT_PPM + 1e-8):
            raise ValueError(f'Invalid orange connection: {q:.6f} -> {x:.6f}, error {error_ppm:.3f} ppm')
        a2.plot([q, x], [-yq, yp], ls='--', lw=0.65,
                color=C_SHIFT, alpha=0.65, zorder=3)
    for x, _, q, _, _ in shifted[:MAX_SHIFT_LINES]:                  # both members of each +Cl-H pair get an orange marker at the tip
        j = np.argmin(abs(ma - x)); k = np.argmin(abs(mb - q))
        a2.plot([ma[j]], [ia[j]], ls='none', marker='o', ms=LW['shift_ms'], mfc=C_SHIFT, mec='white', mew=0.4, zorder=7)
        a2.plot([mb[k]], [-ib[k]], ls='none', marker='o', ms=LW['shift_ms'], mfc=C_SHIFT, mec='white', mew=0.4, zorder=7)
    if not len(ma): a2.text(.5, .75, 'No matching product MS/MS scan', transform=a2.transAxes, ha='center', fontsize=F['small'] + 1)
    if not len(mb): a2.text(.5, .25, 'No matching precursor MS/MS scan', transform=a2.transAxes, ha='center', fontsize=F['small'] + 1)
    a2.axhline(0, color='#333333', lw=0.6)
    a2.set_yticks([-100, -50, 0, 50, 100]); a2.set_yticklabels(['100', '50', '0', '50', '100'])
    a2.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    a2.tick_params(axis='both', labelsize=F['tick'], length=2.5, pad=2)
    a2.set_xlabel('Fragment m/z', fontsize=F['label'], labelpad=2)
    if P['ms2_ylabel']: a2.set_ylabel('Relative intensity (%)', fontsize=F['label'], labelpad=2)
    a2.grid(axis='x', alpha=.12, lw=0.5)
    a2.set_title('MS/MS mirror spectrum', loc='left', fontsize=F['axtitle'], fontweight='bold', pad=3)
    # Place evidence on a separate line above the MS/MS axes, so the
    # original side-by-side composite panels remain unchanged.
    cos_txt = f'{cosine:.2f}' if np.isfinite(cosine) else 'NA'
    evidence = f'Modified cosine {cos_txt} | {len(shared)} shared | {min(len(shifted), MAX_SHIFT_LINES)} +Cl-H shown'
    a2.text(1.0, 1.14, evidence, transform=a2.transAxes, ha='right',
            va='bottom', fontsize=F['small'], color=TEXT, clip_on=False)
    if SHOW_SIDE_LABELS:
        a2.text(1.012, .76, 'Product', rotation=90, transform=a2.transAxes, ha='left', va='center',
                fontsize=F['small'], fontweight='bold', color=C_PROD, clip_on=False)
        a2.text(1.012, .24, 'Precursor', rotation=90, transform=a2.transAxes, ha='left', va='center',
                fontsize=F['small'], fontweight='bold', color=C_PRE, clip_on=False)
    taken = []
    # Shift endpoints get their own measured-mass labels; do not rely on
    # the generic peak label selection, which can omit an endpoint.
    place_labels(a2, renderer, ma, ia, 1, [] if LABEL_ALL_SHIFT_ENDPOINTS else high_prod, P, taken)
    place_labels(a2, renderer, mb, ib, -1, [] if LABEL_ALL_SHIFT_ENDPOINTS else high_pre, P, taken)
    if LABEL_ALL_SHIFT_ENDPOINTS:
        for x, yp, q, yq, delta in shifted[:MAX_SHIFT_LINES]:
            for mass, intensity, sign in ((x, yp, 1), (q, yq, -1)):
                # Never print duplicate PA6-reference labels.
                if pa6_fragment(mass) is not None:
                    continue
                a2.annotate(f'{mass:.3f}', xy=(mass, sign * intensity),
                            xytext=(0, 4 * sign), textcoords='offset points',
                            ha='center', va='bottom' if sign > 0 else 'top',
                            fontsize=F['peak'], color=C_SHIFT_TXT,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=.25),
                            annotation_clip=False, zorder=11)
    # PA6 ion labels appear once per reference ion (product preferred).
    # These are NOT subject to max_labels or ordinary overlap suppression.
    # Label each diagnostic reference ion only once per mirror panel.
    # Prefer the upper PRODUCT spectrum; use lower PRECURSOR only if
    # that reference ion is absent from the product spectrum.
    product_hits = pa6_peak_assignments(ma, ia)
    precursor_hits = pa6_peak_assignments(mb, ib)
    product_keys = {round(h[4], 6) for h in product_hits}
    precursor_only = [h for h in precursor_hits if round(h[4], 6) not in product_keys]
    draw_all_pa6_labels(a2, ma, ia, +1, P)
    if precursor_only:
        selected_mz = np.array([h[0] for h in precursor_only], dtype=float)
        selected_int = np.array([h[1] for h in precursor_only], dtype=float)
        draw_all_pa6_labels(a2, selected_mz, selected_int, -1, P)

    # ---------------- header: panel letter + identifiers
    pid = str(row['product_feature_id']); preid = str(row['selected_precursor_feature_id'])
    pre_txt = f'proposed precursor {preid}' if preid else 'no candidate precursor'
    if P['full_title']:
        title = f"Product {pid} ({pretty_formula(row['product_formula'])})  ·  {pre_txt}"
        if preid and str(row['selected_precursor_formula']) not in ('', 'nan'):
            title += f" ({pretty_formula(row['selected_precursor_formula'])})"
    else:
        title = f'Product {pid}  ·  precursor {preid}' if preid else f'Product {pid}  ·  no precursor'
    top = bottom + P['cell_h']
    if letter:
        fig.text((left + 0.03) / FW, (top - 0.03) / FH, letter, fontsize=F['letter'], fontweight='bold', va='top', ha='left')
    fig.text((left + P['left_ms1']) / FW, (top - 0.04) / FH, title, fontsize=F['title'], fontweight='bold', va='top', ha='left')
    return ratio, len(shifted)

def new_figure(width_in, height_in):
    return plt.figure(figsize=(width_in, height_in), facecolor='white')

def color_key(fig, y_center_in):
    FW, FH = fig.get_size_inches()
    handles = [Line2D([], [], color=C_PROD, lw=2), Line2D([], [], color=C_PRE, lw=2), Line2D([], [], color=C_FRAG, lw=2),
               Line2D([], [], color=C_CYC, lw=2), Line2D([], [], ls='none', marker='o', ms=4.5, mfc=C_SHIFT, mec='white')]
    labels = ['Product spectrum', 'Proposed precursor spectrum', 'PA6-related fragment',
              'Cyclic oligomer candidate [M+H]$^{+}$', '+Cl−H fragment pair']
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.5, y_center_in / FH), ncol=5, frameon=False,
               fontsize=6.2 if COMPOSITE_COLUMNS == 1 else 5.6, handlelength=1.6, columnspacing=1.3, handletextpad=0.5)

def save_all(fig, stem, formats=('png', 'pdf', 'svg', 'tiff')):
    for ext in formats:
        kw = {'facecolor': 'white'}
        if ext in ('png', 'tiff'): kw['dpi'] = FIG_DPI
        if ext == 'tiff': kw['pil_kwargs'] = {'compression': 'tiff_lzw'}
        fig.savefig(str(stem) + '.' + ext, **kw)

# ---------------- individual pages + atlas PDF (data are read once and cached for the composites)
P_IND = LAYOUT[1]
pdfpath = DIR_IND / 'PA6_24_MS1_MS2_ATLAS_V12.pdf'
records = []; panel_cache = {}; all_shift_audit = []
subset = summary[summary['product_feature_id'].astype(str).isin(TARGET_PRODUCT_IDS)].copy()
if len(subset) != len(TARGET_PRODUCT_IDS):
    missing = set(TARGET_PRODUCT_IDS) - set(subset['product_feature_id'].astype(str))
    print('WARNING: requested feature IDs absent from summary:', sorted(missing))
subset['_order'] = subset['product_feature_id'].astype(str).map({x: i for i, x in enumerate(TARGET_PRODUCT_IDS)})
subset = subset.sort_values('_order')
with PdfPages(pdfpath) as pdf:
    for k, (_, row) in enumerate(subset.iterrows(), 1):
        pid = str(row['product_feature_id'])
        identity = str(row['selected_precursor_feature_id'])
        if USE_SPECTRAL_CACHE:
            entry = cached[pid]
            if entry['precursor_feature_id'] != identity:
                raise ValueError(f'Cached precursor identity mismatch for {pid}')
            prod, pre, ms1 = (decode_spec(entry[key]) for key in ('product','precursor','ms1'))
        else:
            prod = best_spectrum(row['product_mz'], row['product_rt_sec'], 'chlorination')
            pre = best_spectrum(row['selected_precursor_mz'], row['selected_precursor_rt_sec'], 'hydrolysis')
            ms1 = find_ms1(row['product_mz'], row['product_rt_sec'], prod)
            cached[pid] = dict(precursor_feature_id=identity,
                               product=encode_spec(prod), precursor=encode_spec(pre), ms1=encode_spec(ms1))
        panel_cache[pid] = (row, prod, pre, ms1)
        fig = new_figure(P_IND['cell_w'], P_IND['cell_h'] + 0.06)
        ratio, nshift = draw_panel(fig, 0, 0, P_IND, row, prod, pre, ms1, letter=None)
        mod_cos, shared_pairs, shift_pairs = modified_cosine_evidence(prod, pre)
        all_shift_audit.extend(shift_audit_rows(
            str(row['product_feature_id']), str(row['selected_precursor_feature_id']), shift_pairs
        ))
        pdf.savefig(fig)
        path = DIR_IND / f"PA6_MS1_MS2_{k:02d}_{pid}.png"
        fig.savefig(path, dpi=FIG_DPI, facecolor='white'); fig.savefig(path.with_suffix('.pdf'), facecolor='white')
        plt.close(fig)
        caption = (f"Product {pid} ({row['product_formula']}) and proposed "
                   f"precursor {row['selected_precursor_feature_id']} ({row['selected_precursor_formula']}). "
                   f"Candidate identity: {clean_name(row.get('product_compound_name', '')) or 'not available'}; "
                   f"precursor identity: {clean_name(row.get('precursor_compound_name', '')) or 'not available'}. "
                   f"PA6 formula series: {row['oligomer_formula_class']}. "
                   f"Evidence tier: {row['selected_link_tier']}. "
                   f"Colors: red, product spectrum; blue, proposed precursor spectrum; "
                   f"teal, plausible PA6-related fragment; purple, cyclic oligomer candidate [M+H]+; "
                   f"orange markers, +Cl-H fragment pair (the product peak and the matched precursor peak). "
                   f"Peak labels give the formula (where a PA6-related assignment exists) and the measured m/z. "
                   f"MS1 displays the selected product isotope region; "
                   f"MS/MS mirror spectra show the selected paired scans. "
                   f"Observed +Cl-H fragment matches: {nshift}. "
                   f"Peak matching alone does not establish structure or precursor-product causality.")
        records.append({'modified_cosine': mod_cos, 'n_shared_fragments': len(shared_pairs),
                        'n_chlorine_shift_pairs': len(shift_pairs),
                        'product_feature_id': row['product_feature_id'],
                        'precursor_feature_id': row['selected_precursor_feature_id'],
                        'product_compound_name': row.get('product_compound_name', ''),
                        'precursor_compound_name': row.get('precursor_compound_name', ''),
                        'figure_caption': caption,
                        'product_ms2_found': bool(prod), 'precursor_ms2_found': bool(pre),
                        'ms1_found': bool(ms1), 'M_plus_2_over_M': ratio,
                        'chlorination_shift_matches': nshift, 'image_path': str(path)})
        print(f"[{k}/{len(subset)}] product {pid}: MS1={bool(ms1)}, MS2={bool(prod)}, cosine={mod_cos:.3f}, "
              f"Cl isotope ratio={ratio:.3g}, shifted fragments={nshift}")
if not USE_SPECTRAL_CACHE:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cached, allow_nan=False))
pd.DataFrame(all_shift_audit, columns=[
    'product_feature_id', 'precursor_feature_id', 'shift_rank',
    'precursor_fragment_mz_full', 'product_fragment_mz_full',
    'precursor_relative_intensity', 'product_relative_intensity',
    'observed_delta_Da', 'expected_delta_Da', 'error_Da',
    'error_ppm_product_mz', 'tolerance_ppm',
    'numerical_validation', 'orange_line_plotted',
    'precursor_label_3dp', 'product_label_3dp'
]).to_csv(DIR_TAB / 'VALIDATED_CL_H_FRAGMENT_PAIRS.csv', index=False)
print('Validated +Cl-H pairs:', len(all_shift_audit),
      '| orange lines:', sum(r['orange_line_plotted'] for r in all_shift_audit))
pd.DataFrame(records).to_csv(DIR_TAB / 'PA6_24_FIGURE_EVIDENCE.csv', index=False)
pd.DataFrame(records)[['product_feature_id', 'precursor_feature_id', 'figure_caption']].to_csv(
    DIR_TAB / 'PA6_24_FIGURE_CAPTIONS.csv', index=False)
print('Individual pages and atlas saved to:', DIR_IND)
# Full measured-mass audit for PA6-reference fragment assignments.
pa6_audit = []
for pid, (row, prod_spec, pre_spec, ms1_spec) in panel_cache.items():
    prod_mz_audit, prod_int_audit = clean_peaks(prod_spec)
    product_ref_keys = {round(h[4], 6) for h in pa6_peak_assignments(prod_mz_audit, prod_int_audit)}
    for role_name, spec in [('product', prod_spec), ('precursor', pre_spec)]:
        mzs, ints = clean_peaks(spec)
        for mass, intensity, formula, kind, reference, error_ppm in pa6_peak_assignments(mzs, ints):
            pa6_audit.append({
                'product_feature_id': pid,
                'precursor_feature_id': row['selected_precursor_feature_id'],
                'spectrum_role': role_name,
                'measured_fragment_mz': mass,
                'relative_intensity_percent': intensity,
                'reference_fragment_mz': reference,
                'mass_error_ppm': error_ppm,
                'reference_ion_formula': formula,
                'ion_category': kind,
                'label_in_figure': f'{mass:.3f}',
                'label_status': ('labeled_upper_product' if role_name == 'product' else ('labeled_lower_precursor_only' if round(reference, 6) not in product_ref_keys else 'not_labeled_duplicate_reference'))
            })
pd.DataFrame(pa6_audit, columns=[
    'product_feature_id', 'precursor_feature_id', 'spectrum_role',
    'measured_fragment_mz', 'relative_intensity_percent',
    'reference_fragment_mz', 'mass_error_ppm', 'reference_ion_formula',
    'ion_category', 'label_in_figure', 'label_status'
]).to_csv(DIR_TAB / 'PA6_FRAGMENT_LABEL_AUDIT_V12.csv', index=False)
print('PA6 diagnostic-fragment audit:', len(pa6_audit), 'observed fragment assignments')


# ================== MANUSCRIPT AND SI COMPOSITES (vector, final size) ==================
# Rank ALL available candidate pairs by the same modified cosine shown on the plots.
# Keep the top 10 in the main figure, and assign the rest to SI.
# Missing spectra/undefined cosine are always ranked last.
N_MAIN = 10
ranked = pd.DataFrame(records).copy()
ranked['product_feature_id'] = ranked['product_feature_id'].astype(str)
ranked['modified_cosine'] = pd.to_numeric(ranked['modified_cosine'], errors='coerce')
ranked['_score_for_sort'] = ranked['modified_cosine'].fillna(-1.0)
ranked['_has_both_ms2'] = ranked['product_ms2_found'] & ranked['precursor_ms2_found']
ranked = ranked.sort_values(
    ['_has_both_ms2', '_score_for_sort', 'n_chlorine_shift_pairs',
     'n_shared_fragments', 'product_feature_id'],
    ascending=[False, False, False, False, True], kind='stable'
).reset_index(drop=True)
ranked['cosine_rank'] = np.arange(1, len(ranked) + 1)
ranked['figure_assignment'] = np.where(ranked['cosine_rank'] <= N_MAIN, 'Main', 'SI')
MAIN_IDS = ranked.loc[ranked['figure_assignment'] == 'Main', 'product_feature_id'].tolist()
SI_IDS = ranked.loc[ranked['figure_assignment'] == 'SI', 'product_feature_id'].tolist()
ALL_IDS = MAIN_IDS + SI_IDS
MAIN_LETTERS = 'ABCDEFGHIJ'[:len(MAIN_IDS)]
SI_LETTERS = 'KLMNOPQRSTUVWXYZ'[:len(SI_IDS)]
assert len(MAIN_IDS) == min(N_MAIN, len(ranked))
assert len(set(ALL_IDS)) == len(ALL_IDS)
assert len(SI_LETTERS) == len(SI_IDS), 'Not enough SI panel letters.'
ranked.drop(columns=['_score_for_sort', '_has_both_ms2']).to_csv(
    DIR_TAB / 'COSINE_RANKING_MAIN_VS_SI.csv', index=False
)
print('\nAUTOMATIC FIGURE SELECTION (top 10 cosine scores):')
print(ranked[['cosine_rank', 'product_feature_id', 'precursor_feature_id',
              'modified_cosine', 'n_shared_fragments', 'n_chlorine_shift_pairs',
              'figure_assignment']].to_string(index=False))
print('\nMain figure product IDs:', MAIN_IDS)
print('SI product IDs:', SI_IDS)

def composite_pages(ids, letters, outdir, prefix, per_page):
    """Build pages directly from the cached mzML-derived arrays; returns [(file stem, ids, letters)]."""
    P = LAYOUT[COMPOSITE_COLUMNS]; cols = COMPOSITE_COLUMNS
    if cols == 1: per_page = min(per_page, 5)            # one column: at most 5 panels fit a page
    n_pages = math.ceil(len(ids) / per_page); pages = []
    for p0 in range(0, len(ids), per_page):
        chunk, lett = ids[p0:p0 + per_page], letters[p0:p0 + per_page]
        rows_n = math.ceil(len(chunk) / cols)
        key_h = 0.34 if SHOW_KEY else 0.0; top_m = 0.05
        FW = cols * P['cell_w']; FH = rows_n * P['cell_h'] + key_h + top_m
        fig = new_figure(FW, FH)
        for i, (pid, letter) in enumerate(zip(chunk, lett)):
            c, r = (i // rows_n, i % rows_n) if COLUMN_MAJOR else (i % cols, i // cols)     # A-E | F-J when COLUMN_MAJOR
            if pid not in panel_cache:
                fig.text((c * P['cell_w'] + 0.1) / FW, (FH - top_m - (r + 0.5) * P['cell_h']) / FH,
                         f'Feature {pid} missing', fontsize=9); continue
            row, prod, pre, ms1 = panel_cache[pid]
            draw_panel(fig, c * P['cell_w'], FH - top_m - (r + 1) * P['cell_h'], P, row, prod, pre, ms1, letter=letter)
        if SHOW_KEY: color_key(fig, key_h / 2)
        part = f'_PART{p0 // per_page + 1}' if n_pages > 1 else ''
        stem = outdir / f"{prefix}{part}_{lett[0]}-{lett[-1]}"
        save_all(fig, stem)
        w, h = fig.get_size_inches(); plt.close(fig)
        print(f'{stem.name}: {w:.1f} x {h:.1f} in, panels {lett[0]}-{lett[-1]}')
        pages.append((stem, chunk, lett))
    return pages

pages_main = composite_pages(MAIN_IDS, MAIN_LETTERS, DIR_MAIN, 'FIGURE_MAIN', MAIN_PANELS_PER_PAGE)
pages_si = composite_pages(SI_IDS, SI_LETTERS, DIR_SI, 'FIGURE_SI', SI_PANELS_PER_PAGE)
rows = []
for group, pages in [('Main', pages_main), ('SI', pages_si)]:
    for stem, ids, letters in pages:
        for pid, letter in zip(ids, letters):
            found = [r for r in records if str(r['product_feature_id']) == pid]
            rows.append({'figure': group, 'figure_file': stem.name, 'panel': letter, 'product_feature_id': pid,
                         'precursor_feature_id': found[0]['precursor_feature_id'] if found else '',
                         'source_plot': found[0]['image_path'] if found else '',
                         'modified_cosine': found[0]['modified_cosine'] if found else np.nan})
pd.DataFrame(rows).to_csv(DIR_TAB / 'PANEL_SELECTION_AND_SOURCE_FILES.csv', index=False)
(output / 'README_OUTPUTS.txt').write_text(
    'FIGURES_MAIN/        manuscript figure, panels A-J on one page (PNG 600 dpi, TIFF, PDF, SVG): vector graphics at final size\n'
    'FIGURES_SI/          supplementary figures, 7 panels each (same formats)\n'
    'INDIVIDUAL_PANELS/   one page per product (PNG/PDF) and the 24-page atlas PDF\n'
    'TABLES/              selection, captions, evidence and name tables (CSV)\n'
    'Main figure contains the 10 highest modified cosine comparisons; all other comparisons appear in SI.\n'
    'See TABLES/COSINE_RANKING_MAIN_VS_SI.csv for the complete reproducible selection.\n'
    'See TABLES/VALIDATED_CL_H_FRAGMENT_PAIRS.csv for full precision measured shifts, ppm errors and endpoint labels.\n'
    'Modified cosine uses sqrt-intensity weights and one-to-one matches; +Cl-H shifts use SHIFT_PPM.\n'
    'Peak matching alone does not establish structure or precursor-product causality.\n', encoding='utf-8')
print('\nALL OUTPUTS IN ONE FOLDER:', output)
for d in (DIR_MAIN, DIR_SI, DIR_IND, DIR_TAB):
    print('  ', d.name, '->', len(list(d.glob('*'))), 'files')
