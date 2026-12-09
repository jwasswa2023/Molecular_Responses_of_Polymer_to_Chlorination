# CODE 3B/3C (V5): MS1 + MS/MS MIRROR FIGURE — publication layout, NUMERICALLY VALIDATED +Cl-H shifts shown
# Run in Google Colab. Reads Code 3A outputs; no re-extraction required.
# The ANALYSIS (spectrum selection, M/M+2 screen, one-to-one peak matching, modified cosine) is unchanged.
# Only the FIGURE is rebuilt:
#   * drawn at final print size (FIG_WIDTH_IN, default 7.2 in = double-column), so font sizes are true point sizes
#   * one compound per row: narrow MS1 panel + full-width mirror spectrum (more room for the crowded 85-135 region)
#   * header for each row on its own line (no overlap with column titles)
#   * collision-free fragment labels on BOTH halves (greedy placement with leader lines)
#   * legend at the top, away from the axes; FONT_SCALE to enlarge everything at once
#   * V6: ONLY numerically validated +Cl-H shifted pairs are marked and labelled on both halves (all panels, incl. PE),
#     joined by a dashed connector; shared-fragment labels stay limited to the strongest ones
# IMPORTANT: spectral similarity is evidence of related fragmentation, not proof of identity.

from pathlib import Path
import os, json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator


ROOT = Path(os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA')))
RAW_MZML_DIR = Path(os.environ.get('RAW_MZML_DIR', str(ROOT)))
BASE = ROOT / '55_COMPOUNDS_MS2_COMPARISON'
SRC = BASE / 'STEP3A_SPECTRAL_EXTRACTION'
OUT = BASE / 'FIGURE_FOUR_ADDITIVE_PAIRS_V6_VALIDATED_SHIFTS'   # new folder; earlier outputs are left untouched

# Matching tolerances (unchanged)
FRAGMENT_TOL_DA = 0.025  # shared-ion matching only
SHIFT_TOL_PPM = 10.0
SHIFT_MAX_ABS_DA = 0.003  # additional cap for low m/z fragments
CHLORINATION_SHIFT = 33.96102765
MS1_PEAK_TOL_DA = 0.012
ISOTOPE_SHIFT = 1.99705
MIN_M1_RELATIVE = 0.002
PRECURSOR_EXCLUSION_DA = 1.0
# For spectra with no RT recorded, the selected scan is provisional (flagged in the metrics CSV).

PRECURSOR_NAME = '4-(phenylamino)phenol'
PAIRS = [
    ('A', 'PP',  'PAIR_0002', 186.091, 220.052150),
    ('B', 'PVC', 'PAIR_0007', 186.091, 220.052030),
    ('C', 'PCL', 'PAIR_0010', 186.091, 220.051990),
    ('D', 'PE', 'MONOCHLORO_PE', 274.274, 308.235),
]

# ---------------- display settings (edit these) ----------------
FIG_WIDTH_IN = 7.2          # 7.2 in = double-column journal width; use e.g. 10 for slides
FONT_SCALE = 1.0            # multiply every font size (1.15-1.3 for slides/posters)
SHOW_TITLE = True           # journals usually put the title in the caption -> set False
TOP_SHARED_ANNOTATIONS = 5  # strongest SHARED fragments labelled per panel (shifted pairs: always all)
SHOW_SHIFT_CONNECTORS = True  # dashed line joining each precursor fragment to its +Cl-H product fragment
LABEL_SHARED_ON_PRECURSOR = False   # True also labels shared fragments on the precursor (bottom) half
MS1_WINDOW = (-0.4, 2.7)    # MS1 x-range relative to the product m/z

TEXT = '#000000'
RED = '#c74b43'
BLUE = '#397cb7'
TEAL = '#0c8a7d'
ORANGE = '#cf8900'
ORANGE_TXT = '#9a6500'          # darker orange for text (readability)
PURPLE = '#7651ac'
GRAY = '#a7b3bf'
GRID = '#ececec'


def load_csv(filename):
    p = SRC / filename
    if not p.exists():
        raise FileNotFoundError(f'Missing {p}. Run Code 3A first.')
    return pd.read_csv(p, low_memory=False)


def col(df, *choices):
    lookup = {str(c).lower().strip(): c for c in df.columns}
    for ch in choices:
        if ch.lower() in lookup:
            return lookup[ch.lower()]
    raise KeyError(f'None of {choices} found. Columns: {list(df.columns)}')


def as_number(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


# ============================ ANALYSIS (unchanged) ============================
def peak_arrays(peaks, record_id):
    part = peaks.loc[peaks['record_id'].astype(str) == str(record_id)]
    if part.empty:
        return np.array([]), np.array([])
    m = pd.to_numeric(part['mz'], errors='coerce').to_numpy(dtype=float)
    i = pd.to_numeric(part['intensity'], errors='coerce').to_numpy(dtype=float)
    ok = np.isfinite(m) & np.isfinite(i) & (i > 0)
    order = np.argsort(m[ok])
    return m[ok][order], i[ok][order]


def nearest_peak(mz, inten, expected, tol):
    idx = np.flatnonzero(np.abs(mz - expected) <= tol)
    if len(idx) == 0:
        return None
    j = idx[np.argmax(inten[idx])]
    return float(mz[j]), float(inten[j])


def best_ms2(rep, peaks, polymer, role, expected):
    subset = rep[(rep['polymer'].astype(str).str.upper() == polymer) &
                 (rep['role'].astype(str).str.upper() == role) &
                 (rep['ms_level'].astype(str).str.upper() == 'MS2')].copy()
    if 'target_mz' in subset:
        subset = subset[np.abs(pd.to_numeric(subset['target_mz'], errors='coerce') - expected) <= 0.02]
    if subset.empty:
        return None
    subset['rank'] = pd.to_numeric(subset.get('representative_rank', 99), errors='coerce').fillna(99)
    subset['err'] = np.abs(pd.to_numeric(subset.get('observed_precursor_mz', np.nan), errors='coerce') - expected)
    subset = subset.sort_values(['rank', 'err'])
    for _, r in subset.iterrows():
        m, i = peak_arrays(peaks, r['record_id'])
        if len(m):
            return dict(row=r, mz=m, intensity=i)
    return None


def best_ms1(rep, peaks, polymer, expected, ms2):
    subset = rep[(rep['polymer'].astype(str).str.upper() == polymer) &
                 (rep['role'].astype(str).str.upper() == 'CANDIDATE') &
                 (rep['ms_level'].astype(str).str.upper() == 'MS1')].copy()
    if 'target_mz' in subset:
        subset = subset[np.abs(pd.to_numeric(subset['target_mz'], errors='coerce') - expected) <= 0.02]
    if subset.empty:
        return None
    options = []
    for _, r in subset.iterrows():
        mz, it = peak_arrays(peaks, r['record_id'])
        if not len(mz):
            continue
        M = nearest_peak(mz, it, expected, MS1_PEAK_TOL_DA)
        M2 = nearest_peak(mz, it, expected + ISOTOPE_SHIFT, MS1_PEAK_TOL_DA)
        if M is None or M2 is None:
            continue
        ratio = M2[1] / M[1]
        # Loose ratio screen: prevents labeling obvious unrelated peaks as chlorine isotope evidence.
        if not (0.12 <= ratio <= 0.55):
            continue
        same_file = str(r.get('spectrum_file', '')) == str(ms2['row'].get('spectrum_file', ''))
        rt1 = as_number(r.get('observed_rt_seconds', np.nan))
        rt2 = as_number(ms2['row'].get('observed_rt_seconds', np.nan))
        rt_diff = abs(rt1 - rt2) if np.isfinite(rt1) and np.isfinite(rt2) else np.inf
        options.append((not same_file, rt_diff, -M[1], r, mz, it, M, M2, ratio))
    if not options:
        return None
    options.sort(key=lambda x: (x[0], x[1], x[2]))
    _, rt_diff, _, r, mz, it, M, M2, ratio = options[0]
    return dict(row=r, mz=mz, intensity=it, M=M, M2=M2,
                ratio=ratio, rt_difference=rt_diff)


def normalized_fragments(spec, precursor):
    mz = spec['mz'].copy()
    inten = spec['intensity'].copy()
    valid = (mz >= 40) & (mz <= precursor - PRECURSOR_EXCLUSION_DA)
    mz, inten = mz[valid], inten[valid]
    if len(inten):
        inten = inten / inten.max()
    return mz, inten


def match_pairs(m1, i1, m2, i2, shift):
    # Greedy one-to-one peak matching. A peak cannot contribute to two matches.
    proposals = []
    for a, x in enumerate(m1):
        for b in np.flatnonzero(np.abs(m2 - (x + shift)) <= FRAGMENT_TOL_DA):
            error = abs(m2[b] - x - shift)
            weight = float(i1[a] * i2[b])
            proposals.append((error, -weight, a, int(b)))
    proposals.sort()
    used_a, used_b, out = set(), set(), []
    for err, neg_weight, a, b in proposals:
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        out.append((a, b))
    return out


def shift_error(precursor_fragment, product_fragment):
    """Full precision positive +Cl-H shift; error referenced to product fragment."""
    delta = float(product_fragment - precursor_fragment)
    err_da = delta - CHLORINATION_SHIFT
    ppm = 1e6 * err_da / float(product_fragment)
    tol_da = min(SHIFT_MAX_ABS_DA, SHIFT_TOL_PPM * product_fragment / 1e6)
    return delta, err_da, ppm, tol_da, bool(abs(err_da) <= tol_da)


def modified_cosine(m1, i1, m2, i2):
    """Original L2 intensity cosine, with stricter validated shifted-ion matching.

    m1=precursor (lower), m2=product (upper). Shared-ion tolerance
    remains 0.025 Da as in V5; shifted ions require 10 ppm and 0.003 Da cap.
    """
    a = i1 / max(np.linalg.norm(i1), 1e-12)
    b = i2 / max(np.linalg.norm(i2), 1e-12)
    candidates = []
    for j, x in enumerate(m1):
        for k in np.flatnonzero(np.abs(m2 - x) <= FRAGMENT_TOL_DA):
            w = float(a[j] * b[k])
            candidates.append((-w, abs(m2[k] - x), j, int(k), 'shared'))
        for k in np.flatnonzero(np.abs(m2 - (x + CHLORINATION_SHIFT)) <= SHIFT_MAX_ABS_DA):
            _, err_da, _, _, passed = shift_error(x, m2[k])
            if passed:
                w = float(a[j] * b[k])
                candidates.append((-w, abs(err_da), j, int(k), 'shifted'))
    candidates.sort()
    used1, used2, chosen = set(), set(), []
    for neg_w, err, j, k, typ in candidates:
        if j in used1 or k in used2:
            continue
        used1.add(j)
        used2.add(k)
        chosen.append((j, k, typ, -neg_w))
    return min(1.0, sum(v for _, _, _, v in chosen)), chosen


# PE spectra are extracted ONLY from the two scan IDs already validated in Code 4B.
PE_RAW_FILE = 'PE_Chloro_3.mzML'
PE_ORIGINAL_SCAN = '4659'
PE_PRODUCT_SCAN = '4706'
PE_MS1_WINDOW_SECONDS = 20.0


def scan_number(s):
    m = re.search(r'scan=(\d+)', str(s.get('id', '')), flags=re.I)
    return m.group(1) if m else str(s.get('id', ''))


def scan_time(s):
    try:
        v = s['scanList']['scan'][0]['scan start time']
        u = str(getattr(v, 'unit_info', '')).lower()
        f = float(v)
        if 'minute' in u: return f * 60
        if 'second' in u: return f
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    return np.nan


def _raw_pe_spectra():
    try:
        from pyteomics import mzml
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, '-m', 'pip', '-q', 'install', 'pyteomics'])
        from pyteomics import mzml
    candidates = sorted(RAW_MZML_DIR.rglob(PE_RAW_FILE))
    if not candidates:
        raise FileNotFoundError('Cannot locate '+PE_RAW_FILE+' under '+str(RAW_MZML_DIR))
    path = next((p for p in candidates if OUT not in p.parents), candidates[0])
    selected = {}
    ms1scans = []
    with mzml.read(str(path)) as reader:
        for s in reader:
            sn = scan_number(s)
            level = int(s.get('ms level', 0))
            if level == 2 and sn in (PE_ORIGINAL_SCAN, PE_PRODUCT_SCAN):
                m = np.asarray(s.get('m/z array', []), float)
                i = np.asarray(s.get('intensity array', []), float)
                ok = np.isfinite(m) & np.isfinite(i) & (i > 0)
                selected[sn] = dict(mz=m[ok], intensity=i[ok],
                                    row=pd.Series({'scan_id':sn,'spectrum_file':path.name,
                                                   'observed_rt_seconds':scan_time(s)}))
            elif level == 1:
                ms1scans.append((scan_time(s), np.asarray(s.get('m/z array', []), float),
                                 np.asarray(s.get('intensity array', []), float), sn))
    if PE_ORIGINAL_SCAN not in selected or PE_PRODUCT_SCAN not in selected:
        raise RuntimeError('Missing PE selected scans. Available: '+str(list(selected)))
    prod = selected[PE_PRODUCT_SCAN]
    rt = float(prod['row']['observed_rt_seconds'])
    options = []
    for rt1, m, i, sn in ms1scans:
        if not np.isfinite(rt) or not np.isfinite(rt1) or abs(rt1-rt)>PE_MS1_WINDOW_SECONDS:
            continue
        M = nearest_peak(m, i, 308.235, MS1_PEAK_TOL_DA)
        M2 = nearest_peak(m, i, 308.235+ISOTOPE_SHIFT, MS1_PEAK_TOL_DA)
        if M is None or M2 is None or M[1] <= 0: continue
        ratio = M2[1]/M[1]
        if not 0.12 <= ratio <= 0.55: continue
        options.append((abs(rt1-rt), -M[1], dict(mz=m, intensity=i, M=M, M2=M2, ratio=ratio,
                rt_difference=abs(rt1-rt), row=pd.Series({'scan_id':sn,'spectrum_file':path.name,
                'observed_rt_seconds':rt1}))))
    options.sort(key=lambda x:(x[0],x[1]))
    return selected[PE_ORIGINAL_SCAN], prod, (options[0][2] if options else None)


# The selected PE scan arrays are deposited so no mzML/MGF re-extraction is
# required for figure reproduction. Set RAW_MZML_DIR to independently replay
# the original scan selection from the raw file.
def raw_pe_spectra():
    cache = ROOT / 'SELECTED_SPECTRA' / 'PE_selected_MS1_MS2.json'
    if not os.environ.get('RAW_MZML_DIR') and cache.exists():
        values = json.loads(cache.read_text())
        return tuple(None if d is None else {**d, 'mz': np.asarray(d['mz'], float),
                     'intensity': np.asarray(d['intensity'], float),
                     'row': pd.Series(d['row'])} for d in values)
    values = _raw_pe_spectra()
    out = []
    for d in values:
        if d is None: out.append(None); continue
        out.append({**d, 'mz': d['mz'].tolist(), 'intensity': d['intensity'].tolist(),
                    'row': d['row'].to_dict()})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, allow_nan=False))
    return values

# ============================ FIGURE (rebuilt in V4) ============================
plt.rcParams.update({
    'font.family':'sans-serif', 'font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':0.7,
    'xtick.major.width':0.7, 'ytick.major.width':0.7,
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    'savefig.facecolor':'white', 'figure.facecolor':'white', 'axes.facecolor':'white'
})
_BASE_FS = dict(title=11, letter=12, header=9, coltitle=9, metrics=8.5, tick=8,
                label=8.8, peak=7.4, mark=8.5, inner=8, legend=8.5, note=7.5)
FS = {k: v*FONT_SCALE for k, v in _BASE_FS.items()}

# Layout in inches (scaled with the figure width)
_S = FIG_WIDTH_IN / 7.2
MS1_LEFT, MS1_W = 0.60*_S, 1.20*_S
MIR_LEFT = 2.45*_S
MIR_W = FIG_WIDTH_IN - MIR_LEFT - 0.10*_S
AX_H = 1.65*_S            # height of each row's axes
HEAD = 0.30*_S*FONT_SCALE # header band above each row
GAP = 0.30*_S*FONT_SCALE  # space for tick labels below each row
BOTTOM = 0.72*_S*FONT_SCALE   # x-axis labels + footnote
TOP = (0.95 if SHOW_TITLE else 0.65)*_S*FONT_SCALE   # title + legend + column titles


class LabelPlacer:
    """Greedy, collision-free text placement inside one axes (display coordinates)."""

    def __init__(self, ax, renderer):
        self.ax, self.r = ax, renderer
        self.pt = ax.figure.dpi / 72.0
        bb = ax.get_window_extent(renderer)
        self.axbox = (bb.x0, bb.y0, bb.x1, bb.y1)
        self.base_py = ax.transData.transform((0, 0))[1]
        self.boxes = []

    def _overlaps(self, box):
        pad = 1.2 * self.pt
        for b in self.boxes:
            if not (box[2] + pad < b[0] or b[2] + pad < box[0] or
                    box[3] + pad < b[1] or b[3] + pad < box[1]):
                return True
        return False

    def obstacle_text(self, t):
        bb = t.get_window_extent(self.r)
        self.boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))

    def obstacle_point(self, x, y, radius_pt=3.0):
        px, py = self.ax.transData.transform((x, y))
        rr = radius_pt * self.pt
        self.boxes.append((px - rr, py - rr, px + rr, py + rr))

    def obstacle_stem(self, x, y):
        px0, py0 = self.ax.transData.transform((x, 0))
        px1, py1 = self.ax.transData.transform((x, y))
        hw = 0.6 * self.pt
        self.boxes.append((px0 - hw, min(py0, py1), px0 + hw, max(py0, py1)))

    def _measure(self, s, fs):
        t = self.ax.text(0, 0, s, fontsize=fs)
        bb = t.get_window_extent(self.r)
        t.remove()
        return bb.width + 2*self.pt, bb.height + 1*self.pt

    def place(self, x, y, s, color, fs, direction):
        """Place label s for the peak tip (x, y). direction=+1 above, -1 below."""
        w, h = self._measure(s, fs)
        px, py = self.ax.transData.transform((x, y))
        gap = 5.0 * self.pt
        cands = []
        for lev in range(9):
            for k in (0, 1, -1, 2, -2, 3, -3, 4, -4):
                cands.append((abs(k)*0.8 + lev, k*0.55*w, lev*(h + 1.0*self.pt)))
        cands.sort(key=lambda c: c[0])
        chosen = None
        for _, dx, dy in cands:
            cx = px + dx
            if direction > 0:
                y0 = py + gap + dy; y1 = y0 + h
            else:
                y1 = py - gap - dy; y0 = y1 - h
            box = (cx - w/2, y0, cx + w/2, y1)
            ax0, ay0, ax1, ay1 = self.axbox
            if box[0] < ax0 + 1 or box[2] > ax1 - 1 or box[1] < ay0 or box[3] > ay1:
                continue
            if direction > 0 and box[1] < self.base_py + 1:
                continue
            if direction < 0 and box[3] > self.base_py - 1:
                continue
            if not self._overlaps(box):
                chosen = (dx, dy, box)
                break
        if chosen is None:                        # fall back to the default spot
            dx, dy = 0.0, 0.0
            y0 = py + gap if direction > 0 else py - gap - h
            chosen = (dx, dy, (px - w/2, y0, px + w/2, y0 + h))
        dx, dy, box = chosen
        self.boxes.append(box)
        anchor_disp = (px + dx, box[1] if direction > 0 else box[3])
        ax_, ay_ = self.ax.transData.inverted().transform(anchor_disp)
        self.ax.text(ax_, ay_, s, ha='center', va='bottom' if direction > 0 else 'top',
                     fontsize=fs, color=color, zorder=7,
                     bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none', alpha=0.85))
        if abs(dx) > 0.5 or dy > 0.5:            # leader line back to the peak
            _, tip_y = self.ax.transData.inverted().transform((px, py + direction*1.5*self.pt))
            self.ax.plot([x, ax_], [tip_y, ay_], color=color, lw=0.5, alpha=0.7, zorder=6)


def _axes_in(fig, left, bottom, width, height):
    W, H = fig.get_size_inches()
    return fig.add_axes([left/W, bottom/H, width/W, height/H])


def _text_in(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    return fig.text(x/W, y/H, s, **kw)


def _renderer(fig):
    if hasattr(fig.canvas, 'get_renderer'):
        return fig.canvas.get_renderer()
    return fig._get_renderer()


def plot_ms1(ax, spec, target):
    lo, hi = target + MS1_WINDOW[0], target + MS1_WINDOW[1]
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 50, 100])
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f}'))
    if spec is None:
        ax.text(.5, .5, 'No verified MS1', transform=ax.transAxes, ha='center', va='center',
                fontsize=FS['label'])
        return np.nan
    m, i = spec['mz'], spec['intensity']
    mask = (m >= lo) & (m <= hi) & np.isfinite(m) & np.isfinite(i)
    ax.vlines(m[mask], 0, 100*i[mask]/spec['M'][1], color=GRAY, lw=.8)
    ax.vlines(spec['M'][0], 0, 100, color=RED, lw=2.4)
    ax.vlines(spec['M2'][0], 0, 100*spec['ratio'], color=PURPLE, lw=2.4)
    ax.text(spec['M'][0], 103, 'M', ha='center', va='bottom', fontsize=FS['mark'], weight='bold')
    ax.text(spec['M2'][0], 100*spec['ratio'] + 4, f'M+2\n{spec["ratio"]:.1%}', ha='center',
            va='bottom', fontsize=FS['mark'], weight='bold', color=PURPLE, linespacing=1.05)
    return spec['ratio']


def mirror(ax, original, product, orig_mz, prod_mz, renderer, panel, polymer):
    om, oi = normalized_fragments(original, orig_mz)
    cm, ci = normalized_fragments(product, prod_mz)
    score, matched = modified_cosine(om, oi, cm, ci)
    ax.vlines(cm, 0, ci*100, color=RED, lw=0.9)
    ax.vlines(om, 0, -oi*100, color=BLUE, lw=0.9)
    ax.axhline(0, color='#333333', lw=.7)
    ax.set_xlim(45, max(235, prod_mz + 7))
    ax.set_ylim(-135, 135)
    ax.set_yticks([-100, -50, 0, 50, 100]); ax.set_yticklabels(['100', '50', '0', '50', '100'])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]))

    placer = LabelPlacer(ax, renderer)
    # Fixed labels inside the axes become obstacles for the fragment labels.
    t1 = ax.text(0.008, 0.985, 'Product', transform=ax.transAxes, ha='left', va='top',
                 color=RED, fontsize=FS['inner'], weight='bold')
    t2 = ax.text(0.008, 0.015, 'Precursor', transform=ax.transAxes, ha='left', va='bottom',
                 color=BLUE, fontsize=FS['inner'], weight='bold')
    placer.obstacle_text(t1); placer.obstacle_text(t2)
    for x, v in zip(cm, ci):
        if v >= 0.04: placer.obstacle_stem(x, 100*v)
    for x, v in zip(om, oi):
        if v >= 0.04: placer.obstacle_stem(x, -100*v)

    # Every shifted (+Cl-H) pair is shown; shared fragments only the strongest few.
    shifted = sorted((t for t in matched if t[2] == 'shifted'), key=lambda t: t[3], reverse=True)
    shared = sorted((t for t in matched if t[2] == 'shared'), key=lambda t: t[3], reverse=True)
    shown = shifted + shared[:TOP_SHARED_ANNOTATIONS]
    audit = []
    for j, k, _, weight in shifted:
        delta, err_da, err_ppm, tolerance, passed = shift_error(om[j], cm[k])
        if not passed:
            raise AssertionError("Invalid shifted pair reached plotting stage")
        audit.append(dict(panel=panel, polymer=polymer,
                          precursor_fragment_mz=float(om[j]),
                          product_fragment_mz=float(cm[k]),
                          precursor_relative_intensity=float(oi[j]),
                          product_relative_intensity=float(ci[k]),
                          observed_shift_da=delta,
                          expected_shift_da=CHLORINATION_SHIFT,
                          error_da=err_da, error_ppm=err_ppm,
                          allowed_error_da=tolerance,
                          numerical_validation='PASS',
                          plotted=bool(SHOW_SHIFT_CONNECTORS),
                          cosine_match_weight=weight))

    if SHOW_SHIFT_CONNECTORS:
        for j, k, _, _ in shifted:
            ax.plot([om[j], cm[k]], [-100*oi[j], 100*ci[k]], color=ORANGE, lw=0.7,
                    ls=(0, (2.5, 1.8)), alpha=0.8, zorder=4)
    for j, k, typ, _ in shown:
        color = TEAL if typ == 'shared' else ORANGE
        size = 24 if typ == 'shifted' else 18
        ax.scatter([cm[k], om[j]], [100*ci[k], -100*oi[j]], s=size, c=color, zorder=8,
                   edgecolors='white', linewidths=.45)
        placer.obstacle_point(cm[k], 100*ci[k]); placer.obstacle_point(om[j], -100*oi[j])

    # Shifted pairs are placed first so they always get the nearest free label slot.
    for j, k, _, _ in shifted:
        placer.place(cm[k], 100*ci[k], f'{cm[k]:.3f}', ORANGE_TXT, FS['peak'], +1)
        placer.place(om[j], -100*oi[j], f'{om[j]:.3f}', ORANGE_TXT, FS['peak'], -1)
    for j, k, _, _ in shared[:TOP_SHARED_ANNOTATIONS]:
        placer.place(cm[k], 100*ci[k], f'{cm[k]:.3f}', TEAL, FS['peak'], +1)
        if LABEL_SHARED_ON_PRECURSOR:
            placer.place(om[j], -100*oi[j], f'{om[j]:.3f}', TEAL, FS['peak'], -1)
    return dict(cosine=score, shared=sum(t[2] == 'shared' for t in matched),
                shifted=len(audit)), audit


def build_figure(panels):
    n = len(panels)
    H = TOP + n*(HEAD + AX_H) + (n - 1)*GAP + BOTTOM
    fig = plt.figure(figsize=(FIG_WIDTH_IN, H))
    renderer = _renderer(fig)
    results = []
    all_shift_audit = []
    first_top = None
    for ix, p in enumerate(panels):
        y = BOTTOM + (n - 1 - ix)*(HEAD + AX_H + GAP)
        ax1 = _axes_in(fig, MS1_LEFT, y, MS1_W, AX_H)
        ax2 = _axes_in(fig, MIR_LEFT, y, MIR_W, AX_H)
        for a in (ax1, ax2):
            a.tick_params(labelsize=FS['tick'], length=2.5, pad=2)
            a.grid(axis='y', color=GRID, lw=.5)
            a.set_axisbelow(True)
            a.set_ylabel('Relative intensity (%)', fontsize=FS['label'], labelpad=2)
        ratio = plot_ms1(ax1, p['ms1'], p['cand_mz'])
        metrics, shift_audit = mirror(ax2, p['original'], p['candidate'], p['orig_mz'], p['cand_mz'], renderer, p['panel'], p['polymer'])
        all_shift_audit.extend(shift_audit)
        if ix == n - 1:
            ax1.set_xlabel('Precursor m/z', fontsize=FS['label'], labelpad=2)
            ax2.set_xlabel('Fragment m/z', fontsize=FS['label'], labelpad=2)

        # Row header: letter + polymer + pair description (left), similarity metrics (right)
        yh = y + AX_H + 0.07*_S
        t = _text_in(fig, 0.06*_S, yh, p['panel'], fontsize=FS['letter'], weight='bold', va='baseline')
        W = fig.get_size_inches()[0]
        x_next = t.get_window_extent(renderer).x1 / fig.dpi + 0.10*_S
        t = _text_in(fig, x_next, yh, p['polymer'], fontsize=FS['header'], weight='bold', va='baseline')
        x_next = t.get_window_extent(renderer).x1 / fig.dpi + 0.10*_S
        _text_in(fig, x_next, yh,
                 f"{p['precursor_name']} (m/z {p['orig_mz']:.3f})  \u2192  product m/z {p['cand_mz']:.3f}",
                 fontsize=FS['header'], va='baseline')
        _text_in(fig, MIR_LEFT + MIR_W, yh,
                 f"Modified cosine {metrics['cosine']:.2f}   |   {metrics['shared']} shared   |   "
                 f"{metrics['shifted']} +Cl\u2212H",
                 ha='right', fontsize=FS['metrics'], va='baseline')
        if first_top is None:
            first_top = y + AX_H + HEAD

        r = dict(panel=p['panel'], polymer=p['polymer'], precursor_name=p['precursor_name'],
                 precursor_mz=p['orig_mz'], product_mz=p['cand_mz'], M2_over_M=ratio, **metrics)
        for label, key in [('precursor', 'original'), ('product', 'candidate')]:
            row = p[key]['row']
            r[label+'_file'] = row.get('spectrum_file', '')
            r[label+'_scan'] = row.get('scan_id', '')
            r[label+'_rt_s'] = row.get('observed_rt_seconds', np.nan)
        results.append(r)

    # Column titles (once, above the first row)
    yc = first_top + 0.04*_S
    _text_in(fig, MS1_LEFT, yc, 'Product MS1', fontsize=FS['coltitle'], weight='bold', va='bottom')
    _text_in(fig, MIR_LEFT, yc, 'MS/MS mirror spectrum (product top, precursor bottom)',
             fontsize=FS['coltitle'], weight='bold', va='bottom')

    Wf, Hf = fig.get_size_inches()
    if SHOW_TITLE:
        fig.text(.5, 1 - 0.08*_S/Hf, 'Putative chlorinated products and potential additive precursors',
                 ha='center', va='top', fontsize=FS['title'], weight='bold')
    handles = [Line2D([0], [0], color=RED, lw=2, label='Putative chlorinated product'),
               Line2D([0], [0], color=BLUE, lw=2, label='Potential precursor'),
               Line2D([0], [0], color=PURPLE, lw=2, label='MS1 M+2 chlorine isotope'),
               Line2D([0], [0], marker='o', color=TEAL, ls='none', label='Shared fragment'),
               Line2D([0], [0], marker='o', color=ORANGE, ls='none', label='+Cl\u2212H shifted pair (dashed link)')]
    leg_top = Hf - (0.36 if SHOW_TITLE else 0.06)*_S*FONT_SCALE
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, leg_top/Hf),
               ncol=3, frameon=False, fontsize=FS['legend'], columnspacing=1.6,
               handlelength=1.6, handletextpad=0.5, borderaxespad=0, labelspacing=0.35)
    fig.text(.5, 0.06*_S/Hf,
             'Tentative precursor\u2013product relationships; modified cosine excludes precursor-region ions. '
             f'+Cl\u2212H links validated within {SHIFT_TOL_PPM:g} ppm (max {SHIFT_MAX_ABS_DA:g} Da); shared fragments: {TOP_SHARED_ANNOTATIONS} strongest.',
             ha='center', va='bottom', fontsize=FS['note'], color='#444444')
    return fig, results, all_shift_audit


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = load_csv('3A_05_REPRESENTATIVE_SPECTRA.csv')
    ms1peaks = load_csv('3A_06_MS1_PEAKS.csv')
    ms2peaks = load_csv('3A_07_MS2_PEAKS.csv')
    panels = []
    for panel, poly, pid, orig, cand in PAIRS[:3]:
        o = best_ms2(rep, ms2peaks, poly, 'ORIGINAL', orig)
        c = best_ms2(rep, ms2peaks, poly, 'CANDIDATE', cand)
        if o is None or c is None:
            raise RuntimeError(f'Missing Code 3A representative MS2 for {poly}: original={o is not None}, product={c is not None}')
        m = best_ms1(rep, ms1peaks, poly, cand, c)
        panels.append(dict(panel=panel, polymer=poly, precursor_name=PRECURSOR_NAME,
                           orig_mz=orig, cand_mz=cand, original=o, candidate=c, ms1=m))
    o, c, m = raw_pe_spectra()
    panels.append(dict(panel='D', polymer='PE', precursor_name='Lauryldiethanolamine',
                       orig_mz=274.274, cand_mz=308.235, original=o, candidate=c, ms1=m))
    fig, metrics, shift_audit = build_figure(panels)
    stem = OUT / 'FIGURE_FOUR_ADDITIVE_PAIRS_V6_VALIDATED_SHIFTS'
    fig.savefig(str(stem)+'.pdf')
    fig.savefig(str(stem)+'.png', dpi=int(os.environ.get('FIG_DPI','600')))
    fig.savefig(str(stem)+'.svg')
    pd.DataFrame(metrics).to_csv(OUT/'FOUR_PAIR_FIGURE_METRICS.csv', index=False)
    audit_columns = ['panel','polymer','precursor_fragment_mz','product_fragment_mz',
                     'precursor_relative_intensity','product_relative_intensity',
                     'observed_shift_da','expected_shift_da','error_da','error_ppm',
                     'allowed_error_da','numerical_validation','plotted','cosine_match_weight']
    pd.DataFrame(shift_audit, columns=audit_columns).to_csv(
        OUT/'VALIDATED_CL_H_FRAGMENT_PAIRS.csv', index=False, float_format='%.9f')
    print('Numerically validated orange pairs:', len(shift_audit))
    print('Validation table:', OUT/'VALIDATED_CL_H_FRAGMENT_PAIRS.csv')
    plt.show()
    print('\nSaved:', stem)
    print(pd.DataFrame(metrics)[['panel', 'polymer', 'cosine', 'shared', 'shifted', 'M2_over_M']].to_string(index=False))
    print('Note: PP/PVC/PCL use the original Code 3A representative spectra; PE uses the validated Code 4B scan IDs.')


if __name__ == '__main__':
    run()