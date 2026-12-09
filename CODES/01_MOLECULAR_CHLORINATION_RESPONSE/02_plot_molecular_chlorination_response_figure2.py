# Repository copy of the recovered Figure 2 V6 script (31 October 2026).
# Scientific calculations and plot design retained; environment-based paths and mount guard added.
# Input: original formula-annotated feature_level_chlorination_response.csv, not the R-only reconstruction.
# Dependencies: numpy, pandas, matplotlib, scipy.
# Optional environment variables: POLYMER_STUDY_DIR, POLYMER_RESPONSE_INPUT, POLYMER_FIGURE2_OUTPUT.
# ==================================================================================================
# FIGURE 2 — FINAL (v6)  [reads the data from the original Drive location; no test overrides]
# A  Polymer response profile      : stacked response-class bars + median R dots
# B  Molecular-property shifts     : dot plot of IQR-normalised median shifts (Kruskal-Wallis, BH-FDR)
# C  Formula-level chlorine signal : paired dots (% Cl) + Cl-enrichment odds ratio (log axis, 95% CI)
# D  Transformation architecture   : bubble matrix of response-supported formula-pair signatures
# The ANALYSIS is unchanged from the previous script; only the graphics differ.
# (Odds-ratio 95% CIs are an addition for display only; the odds ratio itself is unchanged.)
# ==================================================================================================
import os, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from scipy.stats import kruskal

warnings.filterwarnings('ignore')
try:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').is_dir() and not os.environ.get('POLYMER_RESPONSE_INPUT') and not os.environ.get('POLYMER_STUDY_DIR'):
        drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass

# ---- safeguards (identical in all four figure scripts) ----------------------------------------------
import hashlib, datetime

def log_inputs(files, out_dir, name):
    """Record exactly which input files produced the figure (path, modified time, md5)."""
    rows = []
    for label, path in files.items():
        path = Path(path); h = hashlib.md5()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        rows.append({'input': label, 'file': str(path), 'md5': h.hexdigest(),
                     'modified': datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec='seconds')})
    df = pd.DataFrame(rows); df.to_csv(Path(out_dir) / f'{name}_input_provenance.csv', index=False)
    print('Input files used:'); print(df[['input', 'modified', 'md5']].to_string(index=False))
    return df

def check_panels(fig):
    """Stop before saving if any visible axes has nothing drawn on it."""
    empty = [i for i, ax in enumerate(fig.axes)
             if ax.axison and not (len(ax.lines) + len(ax.patches) + len(ax.collections)
                                   + len(ax.images) + len(ax.texts))]
    if empty:
        raise RuntimeError(f'Figure NOT saved: {len(empty)} axes have no drawn content (axes index {empty}). '
                           'A panel is empty - check the plotting code for that panel.')
    print(f'[check] all {len(fig.axes)} axes contain drawn content')

def report_fonts(fig, target_width_in=7.2):
    """Smallest text in the figure and what it becomes when the figure is scaled to a journal width."""
    sizes = [t.get_fontsize() for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    w = fig.get_size_inches()[0]; k = target_width_in / w
    print(f'[fonts] canvas {w:.1f} in wide; smallest text {min(sizes):.1f} pt, largest {max(sizes):.1f} pt. '
          f'Scaled to {target_width_in} in (x{k:.2f}): smallest = {min(sizes) * k:.1f} pt')

# ------------------------------------------------------------------ 1. PATHS
STUDY_DIR = Path(os.environ.get('POLYMER_STUDY_DIR', '/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY'))
INPUT_FILE = Path(os.environ.get('POLYMER_RESPONSE_INPUT', str(STUDY_DIR / 'RESULTS' / 'MOLECULAR_RESPONSE_LANDSCAPE' / 'feature_level_chlorination_response.csv')))
OUTPUT_DIR = Path(os.environ.get('POLYMER_FIGURE2_OUTPUT', str(STUDY_DIR / 'RESULTS' / 'MANUSCRIPT_FINAL_FIGURES' / 'FIGURE_2_FINAL')))
DPI = int(600)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
if not INPUT_FILE.exists():
    raise FileNotFoundError(f'Could not find:\n{INPUT_FILE}')

log_inputs({'feature-level chlorination response': INPUT_FILE}, OUTPUT_DIR, 'Figure2')
RESPONSE = pd.read_csv(INPUT_FILE)
for col in ['polymer', 'mz', 'rt', 'R', 'response_class', 'molecularFormula']:
    if col not in RESPONSE.columns:
        raise KeyError(f'Required column missing: {col}')

POLYMER_ORDER = ['TPU_Ester', 'TPU_Ether', 'TPU_Hard', 'PET', 'PCL', 'PA6', 'PS', 'PE', 'PP', 'PVC']
POLY_LABEL = {p: p.replace('_', ' ') for p in POLYMER_ORDER}
RESPONSE_ORDER = ['Depleted', 'Persistent', 'Induced']

for col in ['mz', 'rt', 'R']:
    RESPONSE[col] = pd.to_numeric(RESPONSE[col], errors='coerce')
RESPONSE = RESPONSE.dropna(subset=['polymer', 'R'])
RESPONSE = RESPONSE[RESPONSE['response_class'].isin(RESPONSE_ORDER)].copy()

# ==================================================================================================
# 2. FORMULA UTILITIES
# ==================================================================================================
ELEMENT_PATTERN = re.compile(r'([A-Z][a-z]?)(\d*)')
ELEMENT_ORDER = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']

def parse_formula(formula):
    if pd.isna(formula) or str(formula).strip().lower() in ['', 'nan', 'none', 'na', 'n/a', 'null']:
        return {}
    counts = {}
    for el, num in ELEMENT_PATTERN.findall(str(formula).strip()):
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
    return counts

def formula_to_string(counts):
    if counts is None:
        return None
    out = [e if counts[e] == 1 else f'{e}{counts[e]}' for e in ELEMENT_ORDER if counts.get(e, 0) > 0]
    for e in sorted(k for k in counts if k not in ELEMENT_ORDER and counts[k] > 0):
        out.append(e if counts[e] == 1 else f'{e}{counts[e]}')
    return ''.join(out)

def formula_descriptors(formula):
    c = parse_formula(formula)
    C, H, O, N, S, P = (c.get(k, 0) for k in 'CHONSP')
    Cl, Br, I = c.get('Cl', 0), c.get('Br', 0), c.get('I', 0)
    if C <= 0:
        return pd.Series({'H_C': np.nan, 'O_C': np.nan, 'N_C': np.nan, 'Cl_C': np.nan, 'DBE': np.nan, 'NOSC': np.nan})
    X = Cl + Br + I
    return pd.Series({'H_C': H / C, 'O_C': O / C, 'N_C': N / C, 'Cl_C': Cl / C,
                      'DBE': 1 + C - H / 2 + N / 2 - X / 2,
                      'NOSC': 4 - (4 * C + H - 3 * N - 2 * O - 2 * S + 5 * P - X) / C})

DESC = RESPONSE['molecularFormula'].apply(formula_descriptors)
RESPONSE = pd.concat([RESPONSE.reset_index(drop=True), DESC.reset_index(drop=True)], axis=1)
RESPONSE['Mass'], RESPONSE['Retention time'] = RESPONSE['mz'], RESPONSE['rt']

# ==================================================================================================
# 3. PANEL A DATA
# ==================================================================================================
rows = []
for p in POLYMER_ORDER:
    d = RESPONSE[RESPONSE['polymer'] == p]
    if len(d) == 0:
        continue
    r = {'polymer': p, 'Median R': np.nanmedian(d['R']), 'Median |R|': np.nanmedian(np.abs(d['R']))}
    for rc in RESPONSE_ORDER:
        r[f'% {rc}'] = 100 * (d['response_class'] == rc).mean()
    rows.append(r)
FINGERPRINT = pd.DataFrame(rows).set_index('polymer').reindex(POLYMER_ORDER).reset_index()

# ==================================================================================================
# 4. PANEL B DATA (Kruskal-Wallis + BH-FDR)
# ==================================================================================================
def benjamini_hochberg(pv):
    pv = np.asarray(pv, float); n = len(pv); order = np.argsort(pv)
    adj = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, pv[order[i]] * n / (i + 1)); adj[order[i]] = min(prev, 1.0)
    return adj

def stars(q):
    if pd.isna(q): return ''
    return '***' if q < 0.001 else '**' if q < 0.01 else '*' if q < 0.05 else 'ns'

PROPERTY_MAP = {'m/z': 'Mass', 'RT': 'Retention time', 'H/C': 'H_C', 'O/C': 'O_C',
                'N/C': 'N_C', 'Cl/C': 'Cl_C', 'DBE': 'DBE', 'NOSC': 'NOSC'}
rows = []
for name, col in PROPERTY_MAP.items():
    v = RESPONSE[RESPONSE[col].notna()]
    if len(v) == 0:
        continue
    med = np.nanmedian(v[col]); iqr = np.nanpercentile(v[col], 75) - np.nanpercentile(v[col], 25)
    if not np.isfinite(iqr) or iqr == 0:
        iqr = 1
    groups = [v.loc[v['response_class'] == rc, col].dropna().to_numpy(float) for rc in RESPONSE_ORDER]
    row = {'property': name}
    for rc, g in zip(RESPONSE_ORDER, groups):
        row[rc] = (np.nanmedian(g) - med) / iqr if len(g) else np.nan
    vg = [g for g in groups if len(g)]
    row['p'] = kruskal(*vg)[1] if len(vg) >= 2 else np.nan
    rows.append(row)
DETERMINANTS = pd.DataFrame(rows)
DETERMINANTS['q_FDR'] = benjamini_hochberg(DETERMINANTS['p'].fillna(1).to_numpy())
DETERMINANTS['significance'] = DETERMINANTS['q_FDR'].apply(stars)

# ==================================================================================================
# 5. FORMULA-LEVEL TABLE + PANEL C DATA
# ==================================================================================================
MASK_UNESTIMABLE_OR = True   # polymers with no Cl-containing formulas get no odds ratio (it would be a pure continuity-correction artefact)

FR = RESPONSE[['polymer', 'R', 'molecularFormula']].copy()
FR['formula_counts'] = FR['molecularFormula'].apply(parse_formula)
FR['formula'] = FR['formula_counts'].apply(formula_to_string)
FR = FR.dropna(subset=['formula'])
FORMULA_DATA = (FR.groupby(['polymer', 'formula'])
                  .agg(median_R=('R', 'median'), n_features=('R', 'size'), formula_counts=('formula_counts', 'first'))
                  .reset_index())
R_THRESHOLD = 1.0
FORMULA_DATA['response_state'] = FORMULA_DATA['median_R'].apply(
    lambda r: 'Induced' if r > R_THRESHOLD else 'Depleted' if r < -R_THRESHOLD else 'Persistent')
FORMULA_DATA['contains_Cl'] = FORMULA_DATA['formula_counts'].apply(lambda x: x.get('Cl', 0) > 0)

rows = []
for p in POLYMER_ORDER:
    d = FORMULA_DATA[FORMULA_DATA['polymer'] == p]
    ind = d['response_state'] == 'Induced'
    a = int((ind & d['contains_Cl']).sum()); b = int((~ind & d['contains_Cl']).sum())
    c = int((ind & ~d['contains_Cl']).sum()); d0 = int((~ind & ~d['contains_Cl']).sum())
    n_ind, n_cl = int(ind.sum()), int(d['contains_Cl'].sum())
    orr = ((a + .5) * (d0 + .5)) / ((b + .5) * (c + .5))
    se = np.sqrt(1 / (a + .5) + 1 / (b + .5) + 1 / (c + .5) + 1 / (d0 + .5))
    if MASK_UNESTIMABLE_OR and (n_cl == 0 or (a + b) == 0):
        orr = se = np.nan
    rows.append({'polymer': p,
                 'Induced formulas containing Cl (%)': 100 * a / n_ind if n_ind else np.nan,
                 'Cl formulas that are induced (%)': 100 * a / n_cl if n_cl else np.nan,
                 'Cl enrichment odds ratio': orr,
                 'OR_CI_low': np.exp(np.log(orr) - 1.96 * se), 'OR_CI_high': np.exp(np.log(orr) + 1.96 * se),
                 'n_induced': n_ind, 'n_Cl': n_cl, 'n_induced_Cl': a})
C_SUMMARY = pd.DataFrame(rows)

# ==================================================================================================
# 6. PANEL D DATA
# ==================================================================================================
SIGNATURES = [
    ('Chlorine-associated', '+Cl-H',    {'Cl': 1, 'H': -1}),
    ('Chlorine-associated', '+2Cl-2H',  {'Cl': 2, 'H': -2}),
    ('Chlorine-associated', '+H+O+Cl',  {'H': 1, 'O': 1, 'Cl': 1}),
    ('O/H changes', '+O',     {'O': 1}),
    ('O/H changes', '+2O',    {'O': 2}),
    ('O/H changes', '+O-H2',  {'O': 1, 'H': -2}),
    ('O/H changes', '-H2',    {'H': -2}),
    ('O/H changes', '+H2O',   {'H': 2, 'O': 1}),
    ('O/H changes', '-H2O',   {'H': -2, 'O': -1}),
    ('Carbon loss', '-CH2O',  {'C': -1, 'H': -2, 'O': -1}),
    ('Carbon loss', '-CH2',   {'C': -1, 'H': -2}),
    ('Carbon loss', '-C2H4',  {'C': -2, 'H': -4}),
    ('Carbon loss', '-C3H6',  {'C': -3, 'H': -6}),
    ('Carbon loss', '-CO2',   {'C': -1, 'O': -2}),
]
SIGNATURE_ORDER = [s[1] for s in SIGNATURES]

def apply_delta(counts, delta):
    new = counts.copy()
    for el, ch in delta.items():
        new[el] = new.get(el, 0) + ch
        if new[el] < 0: return None
        if new[el] == 0: new.pop(el, None)
    return new

edge_rows = []
for p in POLYMER_ORDER:
    d = FORMULA_DATA[FORMULA_DATA['polymer'] == p]
    lookup = dict(zip(d['formula'], d['formula_counts']))
    state = dict(zip(d['formula'], d['response_state']))
    for src, sc in lookup.items():
        for grp, sig, delta in SIGNATURES:
            tc = apply_delta(sc, delta)
            if tc is None: continue
            tgt = formula_to_string(tc)
            if tgt in lookup:
                edge_rows.append({'polymer': p, 'group': grp, 'signature': sig, 'source_formula': src,
                                  'target_formula': tgt, 'source_state': state[src], 'target_state': state[tgt]})
EDGES = pd.DataFrame(edge_rows).drop_duplicates().reset_index(drop=True)
EDGES['response_supported'] = (EDGES['source_state'] != 'Induced') & (EDGES['target_state'] == 'Induced')
RESP_EDGES = EDGES[EDGES['response_supported']].copy()

D_ROW_ORDER = POLYMER_ORDER + ['Overall']
cnt = pd.DataFrame(0, index=D_ROW_ORDER, columns=SIGNATURE_ORDER, dtype=int)
for p in POLYMER_ORDER:
    vc = RESP_EDGES.loc[RESP_EDGES['polymer'] == p, 'signature'].value_counts()
    for s in SIGNATURE_ORDER:
        cnt.loc[p, s] = int(vc.get(s, 0))
cnt.loc['Overall'] = cnt.loc[POLYMER_ORDER].sum()
D_TOTAL = cnt.sum(axis=1)
D_PCT = cnt.div(D_TOTAL.replace(0, np.nan), axis=0).mul(100).fillna(0.0)

# ---- save source tables
FINGERPRINT.to_csv(OUTPUT_DIR / 'Figure2A_response_fingerprint.csv', index=False)
DETERMINANTS.to_csv(OUTPUT_DIR / 'Figure2B_molecular_property_statistics.csv', index=False)
C_SUMMARY.to_csv(OUTPUT_DIR / 'Figure2C_formula_level_chlorine_response.csv', index=False)
FORMULA_DATA.to_csv(OUTPUT_DIR / 'Figure2_formula_level_response_table.csv', index=False)
EDGES.to_csv(OUTPUT_DIR / 'Figure2D_all_formula_compatible_pairs.csv', index=False)
RESP_EDGES.to_csv(OUTPUT_DIR / 'Figure2D_response_supported_pairs.csv', index=False)
pd.concat([cnt.add_prefix('n_'), D_PCT.add_prefix('pct_')], axis=1).to_csv(
    OUTPUT_DIR / 'Figure2D_transformation_counts_percentages.csv')

# ==================================================================================================
# 7. STYLE  (type sizes chosen for a ~13 in wide canvas; scale to journal width afterwards)
# ==================================================================================================
C_DEP, C_PER, C_IND = '#E69F00', '#4C78A8', '#2E9E5B'
CLASS_COL = {'Depleted': C_DEP, 'Persistent': C_PER, 'Induced': C_IND}
NAVY, NAVY_DK = '#3B6EA0', '#12304F'
INK, MID, BAND, SEP = '#1A1A1A', '#5F666D', '#F4F6F8', '#8A9199'

FS_TICK, FS_LAB, FS_ANN, FS_SMALL, FS_BAR, FS_HEAD, FS_LET = 11.5, 12.5, 10.5, 9.5, 10.5, 12, 24
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
    'font.size': FS_TICK, 'axes.labelsize': FS_LAB, 'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_ANN, 'axes.linewidth': 0.9, 'xtick.major.width': 0.9, 'ytick.major.width': 0.9,
    'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})

def clean(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

def bands(ax, n):
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)

# ==================================================================================================
# 8. LAYOUT
# ==================================================================================================
fig = plt.figure(figsize=(13.2, 10.4))
outer = GridSpec(2, 1, figure=fig, left=0.095, right=0.975, top=0.925, bottom=0.115,
                 height_ratios=[0.90, 1.10], hspace=0.50)
top = GridSpecFromSubplotSpec(1, 2, outer[0], width_ratios=[1.95, 1.2], wspace=0.34)
topA = GridSpecFromSubplotSpec(1, 2, top[0], width_ratios=[1.45, 0.66], wspace=0.15)
bot = GridSpecFromSubplotSpec(1, 2, outer[1], width_ratios=[1.12, 1.68], wspace=0.40)
botC = GridSpecFromSubplotSpec(1, 2, bot[0], width_ratios=[1.0, 0.95], wspace=0.14)

axA1 = fig.add_subplot(topA[0]); axA2 = fig.add_subplot(topA[1], sharey=axA1)
axB = fig.add_subplot(top[1])
axC1 = fig.add_subplot(botC[0]); axC2 = fig.add_subplot(botC[1], sharey=axC1)
axD = fig.add_subplot(bot[1])

nP = len(POLYMER_ORDER); y = np.arange(nP)
YLABELS = [POLY_LABEL[p] for p in POLYMER_ORDER]

# ==================================================================================================
# 9. PANEL A
# ==================================================================================================
bands(axA2, nP)
left = np.zeros(nP)
for rc in RESPONSE_ORDER:
    v = FINGERPRINT[f'% {rc}'].to_numpy(float)
    axA1.barh(y, v, left=left, height=0.74, color=CLASS_COL[rc], edgecolor='white', lw=1.0, zorder=2)
    for yi, (l, w) in enumerate(zip(left, v)):
        if w >= 9:
            axA1.text(l + w / 2, yi, f'{w:.0f}', ha='center', va='center', fontsize=FS_BAR,
                      color='white', fontweight='bold', zorder=3)
    left += v
axA1.set_xlim(0, 100); axA1.set_ylim(nP - 0.5, -0.5)
axA1.set_yticks(y); axA1.set_yticklabels(YLABELS)
axA1.set_xlabel('Features in each response class (%)'); clean(axA1)

R = FINGERPRINT['Median R'].to_numpy(float)
lim = max(1.0, np.nanmax(np.abs(R))) * 1.0
axA2.axvline(0, color=INK, lw=0.9, zorder=1)
for yi, r in zip(y, R):
    col = C_IND if r > 0 else C_DEP
    axA2.hlines(yi, 0, r, color=col, lw=2.0, zorder=2)
    axA2.scatter(r, yi, s=62, color=col, edgecolor='white', lw=0.8, zorder=3)
    axA2.text(r + (0.14 * lim if r >= 0 else -0.14 * lim), yi, f'{r:+.2f}',
              ha='left' if r >= 0 else 'right', va='center', fontsize=FS_ANN, color=MID)
axA2.set_xlim(-lim * 1.55, lim * 1.75); axA2.tick_params(axis='y', labelleft=False)
axA2.set_xlabel('Median R'); clean(axA2)

# ==================================================================================================
# 10. PANEL B
# ==================================================================================================
nB = len(DETERMINANTS); yb = np.arange(nB)
bands(axB, nB)
axB.axvline(0, color=INK, lw=0.9, zorder=1)
for k, rc in enumerate(RESPONSE_ORDER):
    axB.scatter(DETERMINANTS[rc], yb + (k - 1) * 0.21, s=78, color=CLASS_COL[rc],
                edgecolor='white', lw=0.8, zorder=3)
mx = np.nanmax(np.abs(DETERMINANTS[RESPONSE_ORDER].to_numpy(float)))
mx = 0.3 if not np.isfinite(mx) or mx == 0 else mx
axB.set_xlim(-mx * 1.18, mx * 1.18); axB.set_ylim(nB - 0.5, -0.5)
axB.set_yticks(yb); axB.set_yticklabels(DETERMINANTS['property'])
axB.set_xlabel('Shift in class median from the overall\nmedian (in units of IQR)')
tr = blended_transform_factory(axB.transAxes, axB.transData)
for i, s in enumerate(DETERMINANTS['significance']):
    axB.text(1.04, i, s, transform=tr, ha='left', va='center', fontsize=FS_TICK,
             color=INK if s != 'ns' else MID, fontweight='bold' if s != 'ns' else 'normal')
axB.text(1.04, -0.5, 'FDR', transform=tr, ha='left', va='bottom', fontsize=FS_SMALL + 0.5, color=MID)
clean(axB)

# ==================================================================================================
# 11. PANEL C
# ==================================================================================================
bands(axC1, nP); bands(axC2, nP)
pc1 = C_SUMMARY['Induced formulas containing Cl (%)'].to_numpy(float)
pc2 = C_SUMMARY['Cl formulas that are induced (%)'].to_numpy(float)
for i in range(nP):
    if np.isfinite(pc1[i]) and np.isfinite(pc2[i]):
        axC1.hlines(i, min(pc1[i], pc2[i]), max(pc1[i], pc2[i]), color='#B3BBC2', lw=2.4, zorder=1)
axC1.scatter(pc1, y, s=70, color=C_IND, edgecolor='white', lw=0.8, zorder=3)
axC1.scatter(pc2, y, s=70, facecolor='none', edgecolor=C_IND, lw=1.8, zorder=4)   # open ring: a filled dot underneath stays visible
for i in range(nP):
    if not np.isfinite(pc2[i]):
        axC1.text(8, i, 'no Cl formulas', fontsize=FS_SMALL, color=MID, va='center', style='italic')
axC1.set_xlim(-4, 104); axC1.set_ylim(nP - 0.5, -0.9)
axC1.set_yticks(y); axC1.set_yticklabels(YLABELS)
axC1.set_xticks([0, 50, 100])
axC1.set_xlabel('Formulas (%)')
axC1.legend(handles=[Line2D([], [], marker='o', ls='', color=C_IND, markersize=8, label='Induced formulas with Cl'),
                     Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=C_IND, mew=1.8,
                            markersize=8, label='Cl formulas that are induced')],
            loc='lower left', bbox_to_anchor=(-0.03, 1.0), frameon=False, fontsize=FS_ANN,
            handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
clean(axC1)

orr = C_SUMMARY['Cl enrichment odds ratio'].to_numpy(float)
lo = C_SUMMARY['OR_CI_low'].to_numpy(float); hi = C_SUMMARY['OR_CI_high'].to_numpy(float)
axC2.set_xscale('log')
axC2.axvline(1, color=INK, lw=0.9, ls='--', zorder=1)
XL, XH = 0.1, 400
for i in range(nP):
    if not np.isfinite(orr[i]):
        axC2.text(1.0, i, 'not estimable', ha='center', va='center', fontsize=FS_SMALL, color=MID,
                  style='italic', zorder=4, bbox=dict(fc=BAND, ec='none', pad=2.0))
        continue
    sig = lo[i] > 1 or hi[i] < 1
    axC2.hlines(i, max(lo[i], XL), min(hi[i], XH), color='#6F777E', lw=1.5, zorder=2)
    axC2.scatter(orr[i], i, s=70, facecolor=NAVY_DK if sig else 'white', edgecolor=NAVY_DK, lw=1.6, zorder=3)
    axC2.text(orr[i], i - 0.25, f'{orr[i]:.1f}', ha='center', va='bottom', fontsize=FS_ANN, color=INK)
axC2.set_xlim(XL, XH); axC2.tick_params(axis='y', labelleft=False)
axC2.set_xticks([0.1, 1, 10, 100]); axC2.set_xticklabels(['0.1', '1', '10', '100'])
axC2.set_xlabel('Odds ratio')
axC2.legend(handles=[Line2D([], [], marker='o', ls='', color=NAVY_DK, markersize=8, label='95% CI excludes 1'),
                     Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=NAVY_DK, mew=1.6,
                            markersize=8, label='95% CI includes 1')],
            loc='lower right', bbox_to_anchor=(1.06, 1.0), frameon=False, fontsize=FS_ANN,
            handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
clean(axC2)
trc = blended_transform_factory(axC2.transAxes, axC2.transData)
axC2.text(1.06, -0.5, 'n (Cl)', transform=trc, ha='left', va='bottom', fontsize=FS_SMALL + 0.5, color=MID)
for i, nn in enumerate(C_SUMMARY['n_Cl']):
    axC2.text(1.06, i, f'{int(nn)}', transform=trc, ha='left', va='center', fontsize=FS_ANN, color=MID)

# ==================================================================================================
# 12. PANEL D  (bubble matrix)
# ==================================================================================================
nR, nS = len(D_ROW_ORDER), len(SIGNATURE_ORDER)
PMAX = max(1.0, float(D_PCT.to_numpy().max()))
S_MAX = 640.0
size = lambda pct: S_MAX * (pct / PMAX)
bands(axD, nR)
for i, rn in enumerate(D_ROW_ORDER):
    for j, sg in enumerate(SIGNATURE_ORDER):
        pct, c = D_PCT.loc[rn, sg], cnt.loc[rn, sg]
        col = NAVY_DK if rn == 'Overall' else NAVY
        if c == 0:
            axD.scatter(j, i, s=8, color='#B3BBC2', zorder=2)
        else:
            axD.scatter(j, i, s=size(pct), color=col, edgecolor='white', lw=0.8, zorder=3)
            if pct >= 11:
                axD.text(j, i, f'{pct:.0f}', ha='center', va='center', fontsize=FS_SMALL,
                         color='white', fontweight='bold', zorder=4)
axD.set_xlim(-0.65, nS - 0.35); axD.set_ylim(nR - 0.4, -0.6)
for xv in (2.5, 8.5):
    axD.axvline(xv, color=SEP, lw=1.0, zorder=1)
axD.axhline(nR - 1.5, color=SEP, lw=1.1, zorder=1)
DISPLAY_SIG = ['+Cl−H', '+2Cl−2H', '+H+O+Cl', '+O', '+2O', '+O−H₂', '−H₂', '+H₂O', '−H₂O',
               '−CH₂O', '−CH₂', '−C₂H₄', '−C₃H₆', '−CO₂']
axD.set_xticks(range(nS)); axD.set_xticklabels(DISPLAY_SIG, rotation=40, ha='right', rotation_mode='anchor',
                                                fontsize=FS_TICK)
axD.set_yticks(range(nR)); axD.set_yticklabels([POLY_LABEL.get(r, r) for r in D_ROW_ORDER])
axD.get_yticklabels()[-1].set_fontweight('bold')
axD.set_xlabel('Elemental formula-change signature', labelpad=8)
for span, lab in [((-0.4, 2.4), 'Chlorine-\nassociated'), ((2.6, 8.4), 'O/H changes'), ((8.6, 13.4), 'Carbon loss')]:
    axD.text(np.mean(span), -1.0, lab, ha='center', va='bottom', fontsize=FS_HEAD, fontweight='bold',
             clip_on=False, linespacing=1.0)
    axD.plot(span, [-0.8, -0.8], color=INK, lw=1.0, clip_on=False, solid_capstyle='butt')
axD.text(nS - 0.1, -0.8, 'n pairs', ha='left', va='bottom', fontsize=FS_SMALL + 0.5, color=MID, clip_on=False)
for i, rn in enumerate(D_ROW_ORDER):
    axD.text(nS - 0.1, i, f'{int(D_TOTAL[rn]):,}', ha='left', va='center', fontsize=FS_ANN, color=MID,
             fontweight='bold' if rn == 'Overall' else 'normal', clip_on=False)
for s in ['top', 'right', 'left', 'bottom']:
    axD.spines[s].set_visible(False)
axD.tick_params(length=0)
ref = [r for r in (2, 6, 12) if r <= PMAX * 1.05] or [PMAX]
axD.legend(handles=[Line2D([], [], marker='o', ls='', color=NAVY, markersize=np.sqrt(size(r)), label=f'{r}%')
                    for r in ref],
           title='Share of the polymer’s response-supported pairs', title_fontsize=FS_ANN, fontsize=FS_ANN,
           ncol=len(ref), frameon=False, loc='upper right', bbox_to_anchor=(1.04, -0.25),
           labelspacing=1.0, columnspacing=2.0, handletextpad=1.2)

# ==================================================================================================
# 13. SHARED LEGEND + PANEL LETTERS
# ==================================================================================================
fig.legend(handles=[Patch(facecolor=CLASS_COL[r], label=r) for r in RESPONSE_ORDER], ncol=3, frameon=False,
           loc='upper center', bbox_to_anchor=(0.45, 1.0), fontsize=FS_TICK, handlelength=1.3,
           columnspacing=2.0, title='Response class', title_fontsize=FS_TICK, alignment='left')

def letter(ax, txt, x_fig, dy):
    fig.text(x_fig, ax.get_position().y1 + dy, txt, fontsize=FS_LET, fontweight='bold', va='bottom', ha='left')
xl = 0.008
letter(axA1, 'A', xl, 0.030)
letter(axB, 'B', axB.get_position().x0 - 0.062, 0.030)
letter(axC1, 'C', xl, 0.058)
letter(axD, 'D', axD.get_position().x0 - 0.092, 0.058)

# ==================================================================================================
# 14. SAVE
# ==================================================================================================
check_panels(fig)
print('\nPanel A (response profile):'); print(FINGERPRINT.round(2).to_string(index=False))
print('\nPanel B (IQR-normalised shifts, Kruskal-Wallis + BH-FDR):')
print(DETERMINANTS[['property', *RESPONSE_ORDER, 'p', 'q_FDR', 'significance']].round(4).to_string(index=False))
print('\nPanel C (formula-level chlorine response):'); print(C_SUMMARY.round(3).to_string(index=False))
print('\nPanel D (response-supported pair counts per polymer; last row = overall):')
print(cnt.assign(total=D_TOTAL).to_string())

stem = OUTPUT_DIR / 'Figure2_FINAL'
fig.savefig(f'{stem}.png', dpi=DPI, bbox_inches='tight', facecolor='white')
fig.savefig(f'{stem}.pdf', bbox_inches='tight', facecolor='white')
fig.savefig(f'{stem}.svg', bbox_inches='tight', facecolor='white')
fig.savefig(f'{stem}.tiff', dpi=DPI, bbox_inches='tight', facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
report_fonts(fig)
plt.show()
print('Saved to:', OUTPUT_DIR)
print(C_SUMMARY.round(2).to_string(index=False))
