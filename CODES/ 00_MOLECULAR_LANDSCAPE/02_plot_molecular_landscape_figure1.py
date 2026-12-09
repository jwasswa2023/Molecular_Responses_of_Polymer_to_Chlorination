# Recovered original Figure 1 V12 from New Plastic_Paper_Plots.ipynb, code cell 6.
# Changes: portable paths, guarded Drive mount; scientific and plotting logic unchanged.
# ==================================================================================================
# FIGURE 1 — FINAL (v12)
#
#   A  UpSet plot of cross-polymer feature sharing, with the polymer-specific % (former panel B)
#      shown as a bar column on the SAME rows.  Intersections shared by >= 9 polymers are highlighted.
#   B  Elemental composition: Hydrolysis (blue) stacked over Chlorination (green), same 0-max scale;
#      a narrow column gives the change in Cl-containing share (chlorination - hydrolysis).
#      Stacking gives B the same top/bottom edges and similar cell proportions as C.
#   C  Chemical-class composition: each cell prints the % of the polymer's assigned features in that
#      class (shaded; no log scales).  A bold outline marks classes significantly over-represented in the
#      polymer (FDR < ALPHA).  Rows are filtered and ordered by the polymer where each class peaks.
#
# One polymer order everywhere (TPU Ester at the top ... PVC at the bottom / left to right).
# Plots existing result tables only.  No data are generated, simulated or filled in anywhere in this
# script; every plotted number is read from the CSV files below (same locations as the original code).
#
# SIGNIFICANCE IN PANEL C  (read from the class table, never invented)
# --------------------------------------------------------------------------------------------------
#   1) q / FDR / adjusted-p column present   -> used directly
#   2) raw p-value column present            -> Benjamini-Hochberg across all cells
#   3) a feature-count column present        -> Fisher's exact test (class vs. all other classes,
#                                               polymer vs. all other polymers) + BH across cells
#   4) none of the above                     -> no outline is drawn and a warning is printed
# Cells with fewer than MIN_COUNT features are never outlined.
# ==================================================================================================
import os, ast, textwrap, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle, Patch
from scipy.stats import fisher_exact

warnings.filterwarnings('ignore')
try:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').is_dir() and not os.environ.get('POLYMER_FIGURE1_SOURCE') and not os.environ.get('POLYMER_STUDY_DIR'):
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

# ------------------------------------------------------------------ 1. SETTINGS
ALPHA = 0.05            # FDR threshold for the outline in panel C
MIN_COUNT = 5           # minimum feature count for a cell to be outlined
TOP_N_INTERSECTIONS = 16
CORE_MIN_POLYMERS = 9   # intersections shared by at least this many polymers are highlighted
TOP_N_CLASSES = 22      # classes kept in panel C (plus any class significant in >= 1 polymer)
MAX_CLASSES = 28
LOW_N = 20              # polymers with fewer assigned features than this are faded in panel C
PCT_CAP = 15.0          # colour saturates at this within-polymer share (%)
SHOW_TITLES = True

STUDY_DIR = Path(os.environ.get('POLYMER_STUDY_DIR', '/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY'))
SOURCE_DIR = Path(os.environ.get('POLYMER_FIGURE1_SOURCE', str(STUDY_DIR / 'RESULTS/MANUSCRIPT_FINAL_FIGURES/FIGURE_1_MOLECULAR_LANDSCAPE_V2_REPRODUCED')))
OUTPUT_DIR = Path(os.environ.get('POLYMER_FIGURE1_OUTPUT', str(STUDY_DIR / 'RESULTS/MANUSCRIPT_FINAL_FIGURES/FIGURE_1_MOLECULAR_LANDSCAPE_FINAL_REPRODUCED')))
DPI = 600
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Panel C display:  'share'      -> each cell prints the % of the polymer's assigned features (default)
#                   'enrichment' -> diverging log2-enrichment heatmap (previous version)
PANEL_C_MODE = 'share'
ENR_LIMIT = 3.0         # colour limit for log2 enrichment (only used when PANEL_C_MODE = 'enrichment')

FILES = {'matrix': 'Figure1A_feature_presence_matrix.csv', 'inter': 'Figure1A_top_intersections.csv',
         'spec': 'Figure1B_polymer_specificity.csv', 'formula': 'Figure1C_elemental_composition.csv',
         'cls': 'Figure1D_chemical_class_landscape.csv'}
for f in FILES.values():
    if not (SOURCE_DIR / f).exists():
        raise FileNotFoundError(f'Required file not found:\n{SOURCE_DIR / f}')
FEATURE_MATRIX = pd.read_csv(SOURCE_DIR / FILES['matrix'])
INTERSECTIONS = pd.read_csv(SOURCE_DIR / FILES['inter'])
SPECIFICITY = pd.read_csv(SOURCE_DIR / FILES['spec'])
FORMULA = pd.read_csv(SOURCE_DIR / FILES['formula'])
CLS = pd.read_csv(SOURCE_DIR / FILES['cls'])

# ---- provenance: which exact input files produced this figure
import hashlib, datetime
def _md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
_loaded = {'matrix': FEATURE_MATRIX, 'inter': INTERSECTIONS, 'spec': SPECIFICITY, 'formula': FORMULA, 'cls': CLS}
PROVENANCE = pd.DataFrame([{
    'file': FILES[k], 'rows': len(_loaded[k]), 'columns': len(_loaded[k].columns),
    'modified': datetime.datetime.fromtimestamp((SOURCE_DIR / FILES[k]).stat().st_mtime).isoformat(timespec='seconds'),
    'md5': _md5(SOURCE_DIR / FILES[k])} for k in FILES])
PROVENANCE.to_csv(OUTPUT_DIR / 'Figure1_input_provenance.csv', index=False)
print('Input files used for Figure 1:'); print(PROVENANCE.to_string(index=False))

POLYMER_ORDER = ['TPU_Ester', 'TPU_Ether', 'TPU_Hard', 'PET', 'PCL', 'PA6', 'PS', 'PE', 'PP', 'PVC']
LABEL = {p: p.replace('_', ' ') for p in POLYMER_ORDER}
nP = len(POLYMER_ORDER)

for _name, _col in [('feature matrix', FEATURE_MATRIX.columns), ('specificity', SPECIFICITY['polymer']),
                    ('elemental composition', FORMULA['polymer']), ('class table', CLS['PLASTIC_DISPLAY'])]:
    _missing = [p for p in POLYMER_ORDER if p not in set(_col)]
    if _missing:
        print(f'[CHECK] polymers missing from {_name}: {_missing}')

# ==================================================================================================
# 2. PANEL A DATA
# ==================================================================================================
def parse_members(v):
    if isinstance(v, (tuple, list)):
        return tuple(v)
    if pd.isna(v):
        return tuple()
    try:
        p = ast.literal_eval(str(v))
        return (p,) if isinstance(p, str) else tuple(p)
    except Exception:
        return tuple()

INTERSECTIONS['members'] = INTERSECTIONS['members'].apply(parse_members)
INTERSECTIONS = (INTERSECTIONS.sort_values('size', ascending=False).head(TOP_N_INTERSECTIONS)
                 .reset_index(drop=True))
INTERSECTIONS['size'] = pd.to_numeric(INTERSECTIONS['size'], errors='coerce').fillna(0).astype(int)
INTERSECTIONS['n_polymers'] = INTERSECTIONS['members'].apply(len)

SET_SIZES = {}
for p in POLYMER_ORDER:
    s = FEATURE_MATRIX[p]
    if s.dtype != bool:
        s = (s.astype(str).str.strip().str.lower()
             .map({'true': True, 'false': False, '1': True, '0': False}).fillna(False).astype(bool))
    SET_SIZES[p] = int(s.sum())
SPEC = SPECIFICITY.set_index('polymer')['polymer_specific_percent'].reindex(POLYMER_ORDER)

# ==================================================================================================
# 3. PANEL B DATA
# ==================================================================================================
FORMULA_CATEGORIES = ['CHO', 'CHON', 'CHOS', 'CHOP', 'CHONS', 'CHONP', 'CH', 'Cl-containing', 'Other']
FORMULA_LABELS = ['CHO', 'CHON', 'CHOS', 'CHOP', 'CHONS', 'CHONP', 'CH', 'Cl-cont.', 'Other']
def comp_matrix(col):
    return (FORMULA.pivot(index='polymer', columns='formula_class', values=col)
            .reindex(POLYMER_ORDER).reindex(columns=FORMULA_CATEGORIES))
HYDRO, CHLOR = comp_matrix('hydrolysis_percent'), comp_matrix('chlorination_percent')
DELTA_CL = (CHLOR['Cl-containing'] - HYDRO['Cl-containing']).to_numpy(float)

# ==================================================================================================
# 4. PANEL C DATA — class x polymer heatmap with significance
# ==================================================================================================
def find_col(df, names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None

def benjamini_hochberg(pv):
    pv = np.asarray(pv, float); n = len(pv); order = np.argsort(pv)
    adj = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, pv[order[i]] * n / (i + 1)); adj[order[i]] = min(prev, 1.0)
    return adj

CLS = CLS.rename(columns={'CURATED_CLASS': 'cls', 'PLASTIC_DISPLAY': 'polymer'})
CLS = CLS[CLS['polymer'].isin(POLYMER_ORDER)].copy()
CLS['pct'] = pd.to_numeric(CLS['within_plastic_pct'], errors='coerce')
CLS['log2'] = pd.to_numeric(CLS['log2_enrichment'], errors='coerce')

q_col = find_col(CLS, ['q_value', 'qvalue', 'q_val', 'fdr', 'padj', 'p_adj', 'adj_p', 'p_adjusted', 'bh_q'])
p_col = find_col(CLS, ['p_value', 'pvalue', 'p_val', 'pval', 'p'])
n_col = find_col(CLS, ['count', 'n', 'n_features', 'feature_count', 'n_class', 'class_count', 'features'])

CLS['q'] = np.nan
SIG_METHOD = 'none'
if q_col is not None:
    CLS['q'] = pd.to_numeric(CLS[q_col], errors='coerce'); SIG_METHOD = f'column "{q_col}"'
elif p_col is not None:
    CLS['q'] = benjamini_hochberg(pd.to_numeric(CLS[p_col], errors='coerce').fillna(1).to_numpy())
    SIG_METHOD = f'BH-adjusted column "{p_col}"'
elif n_col is not None:
    CLS['count'] = pd.to_numeric(CLS[n_col], errors='coerce').fillna(0)
    tot_p = (CLS.assign(t=CLS['count'] / (CLS['pct'] / 100.0)).groupby('polymer')['t'].median())
    cls_tot = CLS.groupby('cls')['count'].sum(); all_tot = float(tot_p.sum())
    pvals = []
    for _, r in CLS.iterrows():
        a = float(r['count']); tp = float(tot_p[r['polymer']])
        ca = float(cls_tot[r['cls']]) - a; ct = all_tot - tp
        pvals.append(fisher_exact([[a, max(tp - a, 0)], [max(ca, 0), max(ct - ca, 0)]])[1])
    CLS['q'] = benjamini_hochberg(pvals)
    SIG_METHOD = f'Fisher exact test on "{n_col}" + BH-FDR'
SIG_AVAILABLE = SIG_METHOD != 'none'
if n_col is not None and 'count' not in CLS.columns:
    CLS['count'] = pd.to_numeric(CLS[n_col], errors='coerce')
if 'count' in CLS.columns:
    CLS['significant'] = (CLS['q'] < ALPHA) & (CLS['count'] >= MIN_COUNT)
else:
    CLS['significant'] = (CLS['q'] < ALPHA)
CLS['significant'] = CLS['significant'].fillna(False)
N_ASSIGNED = None
if 'count' in CLS.columns:
    _t = (CLS.assign(t=CLS['count'] / (CLS['pct'] / 100.0)).replace([np.inf, -np.inf], np.nan))
    N_ASSIGNED = _t.groupby('polymer')['t'].median().reindex(POLYMER_ORDER).round()
    _cov = pd.DataFrame({'assigned_features': N_ASSIGNED, 'features_in_polymer': pd.Series(SET_SIZES).reindex(POLYMER_ORDER)})
    _cov['coverage_percent'] = 100 * _cov['assigned_features'] / _cov['features_in_polymer']
    _cov.to_csv(OUTPUT_DIR / 'Figure1_panelC_assignment_coverage.csv')
    print('\nPanel C — chemical-class assignment coverage (features with a class / all features of the polymer):')
    print(_cov.round(1).to_string())
else:
    print('[Panel C] no count column in the class table: n assigned per polymer cannot be shown.')
print(f'[Panel C] significance: {SIG_METHOD}')
if not SIG_AVAILABLE:
    print('[Panel C] WARNING: no q/p/count column found in the class table; no significance outline drawn.')

ENR = CLS.pivot_table(index='cls', columns='polymer', values='log2', aggfunc='first').reindex(columns=POLYMER_ORDER)
PCT = CLS.pivot_table(index='cls', columns='polymer', values='pct', aggfunc='first').reindex(columns=POLYMER_ORDER)
PCT = PCT.mask(PCT <= 0)                  # a class absent from a polymer is 'not detected', not 0.0
ENR = ENR.where(PCT.notna())
SIG = (CLS.pivot_table(index='cls', columns='polymer', values='significant', aggfunc='first')
       .reindex(index=ENR.index, columns=POLYMER_ORDER).fillna(False).astype(bool))

SIG = SIG & (ENR > 0)    # outline only classes significantly OVER-represented in the polymer

# --- keep the most abundant classes + any class significant somewhere, then order by peak polymer
keep = set(PCT.max(axis=1).sort_values(ascending=False).head(TOP_N_CLASSES).index)
if SIG_AVAILABLE:
    keep |= set(SIG.index[SIG.any(axis=1)])
keep = list(PCT.loc[list(keep)].max(axis=1).sort_values(ascending=False).head(MAX_CLASSES).index)
ENR, PCT, SIG = ENR.loc[keep], PCT.loc[keep], SIG.loc[keep]

def peak_info(cls):
    e = ENR.loc[cls].copy()
    if SIG_AVAILABLE and SIG.loc[cls].any():
        e = e.where(SIG.loc[cls])
    e = e.fillna(-np.inf)
    j = int(np.argmax(e.to_numpy())); return j, float(e.iloc[j])
order = sorted(ENR.index, key=lambda c: (peak_info(c)[0], -peak_info(c)[1]))
ENR, PCT, SIG = ENR.loc[order], PCT.loc[order], SIG.loc[order]
nC = len(order)

(ENR.stack().rename('log2_enrichment').to_frame()
    .join(PCT.stack().rename('within_polymer_pct')).join(SIG.stack().rename('significantly_over_represented'))
    .reset_index().to_csv(OUTPUT_DIR / 'Figure1_panelC_class_heatmap_data.csv', index=False))
pd.concat([HYDRO.add_prefix('hydrolysis_'), CHLOR.add_prefix('chlorination_')], axis=1).to_csv(
    OUTPUT_DIR / 'Figure1_panelB_composition_data.csv')

def wrap_label(s, width=30):
    return '\n'.join(textwrap.wrap(str(s), width=width, break_long_words=False, break_on_hyphens=False))

# ==================================================================================================
# 5. STYLE  (one type scale for the whole figure)
# ==================================================================================================
INK, MID, BAND, SEP = '#1A1A1A', '#5F666D', '#F3F5F7', '#8A9199'
# manuscript signature palette (same hues as the other figures)
C_BLUE, C_GREEN, C_ORANGE = '#4C78A8', '#2E9E5B', '#E69F00'
CORE_BAND = '#FCEFD2'
FS_TICK, FS_LAB, FS_ANN, FS_SMALL, FS_LET, FS_TITLE = 11.5, 12.5, 10.5, 9.5, 24, 13.5
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
    'font.size': FS_TICK, 'axes.labelsize': FS_LAB, 'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_ANN, 'axes.linewidth': 0.9, 'xtick.major.width': 0.9, 'ytick.major.width': 0.9,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
# panel B: one sequential scale per treatment (same 0-C_MAX range); panel C: blue (depleted) - orange (enriched)
HYDRO_CMAP = LinearSegmentedColormap.from_list('hyd', ['#FFFFFF', C_BLUE])
CHLOR_CMAP = LinearSegmentedColormap.from_list('chl', ['#FFFFFF', C_GREEN])
ENR_CMAP = LinearSegmentedColormap.from_list(
    'enr', [(0.0, '#2F5C8C'), (0.22, C_BLUE), (0.5, '#FFFFFF'), (0.78, C_ORANGE), (1.0, '#B87800')])
ENR_CMAP.set_bad('#F1F3F5')
DELTA_CMAP = ENR_CMAP

# 6. LAYOUT
# ==================================================================================================
fig = plt.figure(figsize=(14.6, 12.8))
MAIN = GridSpec(2, 1, figure=fig, height_ratios=[0.68, 1.32], hspace=0.30,
                left=0.075, right=0.985, top=0.945, bottom=0.075)
A_GRID = GridSpecFromSubplotSpec(2, 4, MAIN[0], height_ratios=[0.44, 0.56], width_ratios=[0.17, 0.095, 0.60, 0.15],
                                 hspace=0.12, wspace=0.03)
ax_top, ax_sets = fig.add_subplot(A_GRID[0, 2]), fig.add_subplot(A_GRID[1, 0])
ax_names, ax_mat, ax_spec = (fig.add_subplot(A_GRID[1, 1]), fig.add_subplot(A_GRID[1, 2]),
                             fig.add_subplot(A_GRID[1, 3]))
BOT = GridSpecFromSubplotSpec(1, 2, MAIN[1], width_ratios=[0.80, 1.0], wspace=0.58)
# panel B is stacked (Hydrolysis over Chlorination) so that its top/bottom edges match panel C exactly
B_BLOCK = GridSpecFromSubplotSpec(2, 3, BOT[0], height_ratios=[1, 1], width_ratios=[1, 0.105, 0.05],
                                  hspace=0.20, wspace=0.07)
axBh, axBc, axBd = fig.add_subplot(B_BLOCK[0, 0]), fig.add_subplot(B_BLOCK[1, 0]), fig.add_subplot(B_BLOCK[1, 1])
axB_cbh, axB_cbc = fig.add_subplot(B_BLOCK[0, 2]), fig.add_subplot(B_BLOCK[1, 2])
fig.add_subplot(B_BLOCK[0, 1]).axis('off')
C_BLOCK = GridSpecFromSubplotSpec(1, 2, BOT[1], width_ratios=[1.0, 0.035], wspace=0.05)
axC, axC_cb = fig.add_subplot(C_BLOCK[0]), fig.add_subplot(C_BLOCK[1])

# ==================================================================================================
# 7. PANEL A
# ==================================================================================================
xs = np.arange(len(INTERSECTIONS)); vals = INTERSECTIONS['size'].to_numpy()
is_core = (INTERSECTIONS['n_polymers'] >= CORE_MIN_POLYMERS).to_numpy()
ymax = max(1, vals.max())
for xx in xs[is_core]:
    ax_top.axvspan(xx - 0.5, xx + 0.5, color=CORE_BAND, lw=0, zorder=0)
    ax_mat.axvspan(xx - 0.5, xx + 0.5, color=CORE_BAND, lw=0, zorder=0)
ax_top.bar(xs, vals, width=0.58, color=np.where(is_core, C_ORANGE, C_BLUE), zorder=2)
for xx, v in zip(xs, vals):
    ax_top.text(xx, v + 0.025 * ymax, f'{v:,}', ha='center', va='bottom', fontsize=FS_ANN)
if is_core.any():
    ax_top.text(xs[is_core].mean(), ymax * 0.50, f'shared by\n≥{CORE_MIN_POLYMERS} polymers', ha='center',
                va='bottom', fontsize=FS_SMALL + 0.5, color='#9A6A00', linespacing=1.05)
ax_top.set_ylabel('Intersection size', fontsize=FS_LAB - 0.5, labelpad=6)
ax_top.set_xticks([]); ax_top.set_xlim(-0.6, len(xs) - 0.4); ax_top.set_ylim(0, ymax * 1.22)
for s in ('top', 'right', 'bottom'):
    ax_top.spines[s].set_visible(False)

yP = np.arange(nP)
for yi in yP[1::2]:
    ax_mat.axhspan(yi - 0.5, yi + 0.5, color=BAND, zorder=0)
    ax_spec.axhspan(yi - 0.5, yi + 0.5, color=BAND, zorder=0)
for xx in xs:
    ax_mat.scatter(np.full(nP, xx), yP, s=46, color='#D3D7DB', edgecolors='none', zorder=1)
for xx, members in enumerate(INTERSECTIONS['members']):
    act = [POLYMER_ORDER.index(m) for m in members if m in POLYMER_ORDER]
    col = C_ORANGE if is_core[xx] else C_BLUE
    if len(act) > 1:
        ax_mat.plot([xx, xx], [min(act), max(act)], color=col, lw=1.6, zorder=2)
    if act:
        ax_mat.scatter(np.full(len(act), xx), act, s=60, color=col, edgecolors='none', zorder=3)
ax_mat.set_xlim(-0.6, len(xs) - 0.4); ax_mat.set_ylim(nP - 0.5, -0.5); ax_mat.axis('off')

ax_names.set_xlim(0, 1); ax_names.set_ylim(nP - 0.5, -0.5)
for yi, p in enumerate(POLYMER_ORDER):
    ax_names.text(0.5, yi, LABEL[p], ha='center', va='center', fontsize=FS_TICK)
ax_names.axis('off')

set_vals = np.array([SET_SIZES[p] for p in POLYMER_ORDER]); mset = set_vals.max()
for yi in yP[1::2]:
    ax_sets.axhspan(yi - 0.5, yi + 0.5, color=BAND, zorder=0)
ax_sets.barh(yP, set_vals, height=0.52, color=C_BLUE, zorder=2)
for yi, v in zip(yP, set_vals):
    ax_sets.text(v + mset * 0.03, yi, f'{v:,}', ha='right', va='center', fontsize=FS_ANN)
ax_sets.set_xlim(mset * 1.30, 0); ax_sets.set_ylim(nP - 0.5, -0.5); ax_sets.set_yticks([])
ax_sets.set_xticks([0, 1000, 2000]); ax_sets.set_xticklabels(['0', '1,000', '2,000'], fontsize=FS_SMALL + 0.5)
ax_sets.set_xlabel('Features per polymer', fontsize=FS_LAB)
for s in ('top', 'right', 'left'):
    ax_sets.spines[s].set_visible(False)

sv = SPEC.to_numpy(float)
ax_spec.barh(yP, sv, height=0.52, color=C_GREEN, zorder=2)
for yi, v in zip(yP, sv):
    ax_spec.text(v + 2.0, yi, f'{v:.1f}%', ha='left', va='center', fontsize=FS_ANN)
ax_spec.set_xlim(0, 112); ax_spec.set_ylim(nP - 0.5, -0.5); ax_spec.set_yticks([])
ax_spec.set_xticks([0, 50, 100]); ax_spec.tick_params(axis='x', labelsize=FS_SMALL + 0.5)
ax_spec.set_xlabel('Polymer-specific (%)', fontsize=FS_LAB)
for s in ('top', 'right', 'left'):
    ax_spec.spines[s].set_visible(False)

# 8. PANEL B — composition (stacked; same row height scale as panel C)
# ==================================================================================================
C_MAX = float(np.ceil(np.nanmax([HYDRO.values, CHLOR.values]) / 10) * 10)
comp_norm = Normalize(0, C_MAX)

def draw_comp(ax, Mx, cmap, ttl, color, xlabels, white_above):
    ax.imshow(Mx.values, aspect='auto', interpolation='nearest', cmap=cmap, norm=comp_norm)
    for r in range(nP):
        for c in range(len(FORMULA_CATEGORIES)):
            v = Mx.values[r, c]
            if np.isfinite(v) and v >= 1:
                ax.text(c, r, f'{v:.0f}', ha='center', va='center', fontsize=FS_ANN - 0.3,
                        color='white' if v / C_MAX > white_above else INK)
    ax.set_yticks(range(nP)); ax.set_yticklabels([LABEL[p] for p in POLYMER_ORDER], fontsize=FS_TICK)
    ax.set_xticks(range(len(FORMULA_LABELS)))
    if xlabels:
        ax.set_xticklabels(FORMULA_LABELS, rotation=40, ha='right', rotation_mode='anchor', fontsize=FS_TICK)
    else:
        ax.set_xticklabels([])
    ax.tick_params(length=0)
    ax.set_title(ttl, loc='left', fontsize=FS_LAB, fontweight='bold', color=color, pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for k in range(1, nP):
        ax.axhline(k - 0.5, color='white', lw=1.1)
    for k in range(1, len(FORMULA_CATEGORIES)):
        ax.axvline(k - 0.5, color='white', lw=1.1)

draw_comp(axBh, HYDRO, HYDRO_CMAP, 'Hydrolysis', C_BLUE, xlabels=False, white_above=0.85)
draw_comp(axBc, CHLOR, CHLOR_CMAP, 'Chlorination', C_GREEN, xlabels=True, white_above=9.9)

dl = DELTA_CL.reshape(-1, 1); dmax = max(1.0, np.nanmax(np.abs(dl)))
axBd.imshow(dl, aspect='auto', interpolation='nearest', cmap=DELTA_CMAP,
            norm=TwoSlopeNorm(vmin=-dmax, vcenter=0, vmax=dmax))
for r, v in enumerate(DELTA_CL):
    if np.isfinite(v):
        axBd.text(0, r, f'{v:+.1f}'.replace('-', '−'), ha='center', va='center', fontsize=FS_ANN - 0.3,
                  color='white' if abs(v) / dmax > 0.62 else INK, fontweight='bold')
axBd.set_xticks([]); axBd.set_yticks([]); axBd.tick_params(length=0)
axBd.set_title('Δ Cl-cont.\n(pp)', fontsize=FS_SMALL + 0.3, fontweight='bold', pad=5, linespacing=1.0)
for sp in axBd.spines.values():
    sp.set_visible(False)
for k in range(1, nP):
    axBd.axhline(k - 0.5, color='white', lw=1.1)

for cax_, cmap_, col_ in [(axB_cbh, HYDRO_CMAP, C_BLUE), (axB_cbc, CHLOR_CMAP, C_GREEN)]:
    cb_ = fig.colorbar(ScalarMappable(norm=comp_norm, cmap=cmap_), cax=cax_)
    cb_.outline.set_linewidth(0.5); cb_.ax.tick_params(labelsize=FS_SMALL + 0.3, length=2)
    cb_.set_label('Within-treatment share (%)', fontsize=FS_SMALL + 1.0, labelpad=6)

# ==================================================================================================
# 9. PANEL C — chemical classes per polymer
# ==================================================================================================
Cmode_share = (PANEL_C_MODE == 'share')
if Cmode_share:
    cmapC = LinearSegmentedColormap.from_list('share', ['#FFFFFF', '#FBE3A8', C_ORANGE, '#B87800'])
    cmapC.set_bad('#F1F3F5'); normC = Normalize(0, PCT_CAP)
    Mc = np.ma.masked_invalid(PCT.to_numpy(float))
else:
    cmapC = ENR_CMAP; normC = TwoSlopeNorm(vmin=-ENR_LIMIT, vcenter=0, vmax=ENR_LIMIT)
    Mc = np.ma.masked_invalid(np.clip(ENR.to_numpy(float), -ENR_LIMIT, ENR_LIMIT))
imC = axC.imshow(Mc, aspect='auto', interpolation='nearest', cmap=cmapC, norm=normC)
for k in range(1, nC):
    axC.axhline(k - 0.5, color='white', lw=1.1)
for k in range(1, nP):
    axC.axvline(k - 0.5, color='white', lw=1.1)
for i in range(nC):
    for j in range(nP):
        v, e = PCT.iloc[i, j], ENR.iloc[i, j]
        sig = bool(SIG.iloc[i, j]) if SIG_AVAILABLE else False
        if Cmode_share:
            if np.isfinite(v):
                axC.text(j, i, f'{v:.0f}' if v >= 10 else f'{v:.1f}', ha='center', va='center',
                         fontsize=FS_SMALL, fontweight='bold' if sig else 'normal',
                         color='white' if v / PCT_CAP > 0.78 else INK, zorder=5)
        elif sig and np.isfinite(v):
            axC.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=FS_SMALL - 0.5,
                     color='white' if abs(e) > 1.9 else INK, zorder=5)
        if sig:
            axC.add_patch(Rectangle((j - 0.5 + 0.06, i - 0.5 + 0.06), 0.88, 0.88, fill=False,
                                    ec=INK, lw=1.7, zorder=4))
if N_ASSIGNED is not None:
    for j, p in enumerate(POLYMER_ORDER):
        n_j = N_ASSIGNED.get(p, np.nan)
        if np.isfinite(n_j):
            low = n_j < LOW_N
            if low:
                axC.add_patch(Rectangle((j - 0.5, -0.5), 1, nC, fc='white', ec='none', alpha=0.5, zorder=6))
            axC.text(j, -0.62, f'{int(n_j):,}', ha='center', va='bottom', fontsize=FS_SMALL + 0.5,
                     color='#9A6A00' if low else MID, fontweight='bold' if low else 'normal', clip_on=False)
    axC.text(-0.62, -0.62, 'n assigned', ha='right', va='bottom', fontsize=FS_SMALL + 0.5, color=MID, clip_on=False)
axC.set_xticks(range(nP)); axC.set_xticklabels([LABEL[p] for p in POLYMER_ORDER], rotation=40, ha='right',
                                               rotation_mode='anchor', fontsize=FS_TICK)
axC.set_yticks(range(nC)); axC.set_yticklabels([wrap_label(c, width=80) for c in ENR.index], fontsize=FS_ANN + 0.3)
axC.tick_params(length=0)
for sp in axC.spines.values():
    sp.set_visible(False)
cbC = fig.colorbar(imC, cax=axC_cb)
if Cmode_share:
    cbC.set_ticks([0, 5, 10, PCT_CAP]); cbC.set_ticklabels(['0', '5', '10', f'≥{PCT_CAP:.0f}'])
    cbC.set_label('Share of the polymer’s assigned features (%)', fontsize=FS_ANN + 0.5, labelpad=8)
else:
    cbC.set_label('Class enrichment  log$_2$(polymer / overall)', fontsize=FS_ANN + 0.5, labelpad=8)
cbC.ax.tick_params(labelsize=FS_SMALL + 0.5, length=2); cbC.outline.set_linewidth(0.5)
handles = []
if SIG_AVAILABLE:
    handles.append(Patch(fc='none', ec=INK, lw=1.7,
                         label=f'significantly over-represented in this polymer (FDR < {ALPHA:g})'))
handles.append(Patch(fc='#F1F3F5', ec='none', label='not detected'))
axC.legend(handles=handles, loc='upper right', bbox_to_anchor=(1.0, -0.15), frameon=False, fontsize=FS_ANN,
           handlelength=1.4, borderaxespad=0.2, ncol=len(handles), columnspacing=1.6)

# ==================================================================================================
# 10. PANEL LETTERS / TITLES
# ==================================================================================================
def head(x_letter, y, letter, title=None, x_title=None):
    fig.text(x_letter, y, letter, fontsize=FS_LET, fontweight='bold', va='top', ha='left')
    if SHOW_TITLES and title:
        fig.text(x_title, y - 0.004, title, fontsize=FS_TITLE, fontweight='bold', va='top', ha='left')
head(0.006, 0.992, 'A', 'Cross-polymer feature sharing and polymer specificity', 0.034)
yb = axBh.get_position().y1 + 0.055
head(0.006, yb, 'B', 'Elemental composition', 0.034)
pc = axC.get_position()
head(pc.x0 - 0.205, yb, 'C', 'Chemical-class composition of each polymer' if Cmode_share else 'Assigned chemical-class landscape', pc.x0 - 0.176)

# ==================================================================================================
# 11. SAVE
# ==================================================================================================
check_panels(fig)
# ---- numbers you can check against your own tables
print('\nPanel A — set sizes:', {p: SET_SIZES[p] for p in POLYMER_ORDER})
print('Panel A — intersections shown:'); print(INTERSECTIONS[['size', 'n_polymers', 'members']].to_string(index=False))
print('\nPanel C — significance route:', SIG_METHOD)
_sig = (PCT.where(SIG).stack().rename('within_polymer_pct').reset_index()
        .rename(columns={'cls': 'chemical_class'}))
_sig.to_csv(OUTPUT_DIR / 'Figure1_panelC_outlined_cells.csv', index=False)
print(f'Panel C — {len(_sig)} outlined cells (saved to Figure1_panelC_outlined_cells.csv)')
print(_sig.sort_values(['polymer', 'within_polymer_pct'], ascending=[True, False]).to_string(index=False))

stem = OUTPUT_DIR / 'Figure1_FINAL'
fig.savefig(f'{stem}.png', dpi=DPI, bbox_inches='tight', facecolor='white')
fig.savefig(f'{stem}.pdf', bbox_inches='tight', facecolor='white')
fig.savefig(f'{stem}.svg', bbox_inches='tight', facecolor='white')
fig.savefig(f'{stem}.tiff', dpi=DPI, bbox_inches='tight', facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
report_fonts(fig)
plt.show()
print('Saved to:', OUTPUT_DIR)
