"""Plot saved Code 9B and 10 results; audit original response data. No reprocessing.
v2 figure: manuscript palette (PALETTE dict), drawn at 7.2 in so font sizes are true print sizes,
shared LC50 axis for A and C, labelled diverging bars, direction-coloured paired lines and histogram."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from google.colab import drive
    from pathlib import Path as _DrivePath
    if not _DrivePath("/content/drive/MyDrive").is_dir():
        drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass
STUDY=Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY')
ROOT=STUDY/'TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT'
SRC=ROOT/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V2_CORRECTED'
OVER=ROOT/'06_GLOBAL_TOXICITY_ANALYSIS/CODE_09B_OVERALL_COMPARISON'
RESP=ROOT/'07_RESPONSE_TOXICITY_ANALYSIS/CODE_10_V1'
OUT=ROOT/'07_RESPONSE_TOXICITY_ANALYSIS/CODE_10B_COMBINED_FIGURE_VERIFIED'
H,C='Hydrolysis','Chlorination'
KEY=['polymer','feature_id']
LC='predicted_log10_LC50_candidate_mmol_L'
CLASSES=['depleted','persistent','induced']
def check(ok,msg):
    if not ok: raise ValueError(msg)
def flag(s):
    v=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    check(v.notna().all(),'Invalid flags'); return v.astype(bool)
def ids(d):
    d=d.copy(); d.feature_id=d.feature_id.astype(str).str.strip().str.replace(r'^([0-9]+)\.0+$',r'\1',regex=True); return d
def equal(a,b):
    return a.fillna('<missing>').astype(str).eq(b.fillna('<missing>').astype(str)).all()
def numeric(a,b):
    return np.allclose(pd.to_numeric(a),pd.to_numeric(b),rtol=0,atol=1e-10,equal_nan=True)
def quant(d,col):
    v=d[col].to_numpy(float); w=1/d.groupby('polymer')[col].transform('size').to_numpy(float); w/=w.sum(); i=np.argsort(v); return np.interp([.25,.5,.75],np.cumsum(w[i]),v[i])

# ================================ FIGURE (display only; data and audit above are unchanged) ================================
# Manuscript palette — edit here to match the other figures exactly.
PALETTE = dict(
    hydrolysis='#3C8DDE',      # manuscript blue (Figure 3)
    chlorination='#2DB45A',    # manuscript green (Figure 3)
    toxic='#C74B43',           # "more toxic / more active" direction
    neutral='#A7B0B9',         # opposite direction
    depleted='#E39601',        # response classes: same colours as the response-class panel A
    persistent='#396FA8',
    induced='#1A8E4B',
    ink='#000000', grid='#E6E8EA', muted='#000000')   # all text pure black
TREAT_COLORS = {H: PALETTE['hydrolysis'], C: PALETTE['chlorination']}
CLASS_COLORS = [PALETTE['depleted'], PALETTE['persistent'], PALETTE['induced']]
FONT_SCALE = 1.12                       # +12% for journal readability; 1.25 for slides
FIG_W, FIG_H = 7.2, 5.6                 # inches: double-column journal width, so font sizes are true print sizes
_FS = dict(base=7.6, label=7.8, tick=7.0, title=8.2, value=7.0, letter=11, note=6.4)
FS = {k: v * FONT_SCALE for k, v in _FS.items()}
LC_LABEL = 'Predicted log$_{10}$ LC$_{50}$\n(mmol L$^{-1}$)*'


def _sharp_inline_preview():
    try:
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats('retina')
    except Exception:
        pass


def _style():
    _sharp_inline_preview()
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FS['base'], 'axes.labelsize': FS['label'], 'axes.titlesize': FS['title'],
        'axes.titleweight': 'bold', 'axes.titlepad': 4,
        'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick'],
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
        'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
        'figure.dpi': 200, 'savefig.dpi': 600,          # crisp on-screen preview; 600 dpi raster files
        'path.simplify': False, 'lines.antialiased': True, 'patch.antialiased': True, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.edgecolor': PALETTE['ink'], 'text.color': PALETTE['ink'], 'axes.labelcolor': PALETTE['ink'],
        'xtick.color': PALETTE['ink'], 'ytick.color': PALETTE['ink'],
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})


def _grid(ax, axis='y'):
    ax.grid(axis=axis, color=PALETTE['grid'], lw=0.6)
    ax.set_axisbelow(True)


def _interval(ax, x, med, q25, q75, color, label_side=1):
    """Median (dot) with IQR (thick translucent bar + thin whisker caps), value printed beside it."""
    ax.vlines(x, q25, q75, color=color, lw=6, alpha=0.22, zorder=2, capstyle='round')
    ax.vlines(x, q25, q75, color=color, lw=1.0, zorder=3)
    ax.hlines([q25, q75], x - 0.07, x + 0.07, color=color, lw=1.0, zorder=3)
    ax.scatter([x], [med], s=34, color=color, edgecolor='white', linewidth=0.8, zorder=4)
    ax.annotate(f'{med:.2f}', (x, med), xytext=(7 * label_side, 0), textcoords='offset points',
                ha='left' if label_side > 0 else 'right', va='center', fontsize=FS['value'],
                color=PALETTE['ink'], fontweight='bold')


def plot_figure(r, p, a, s):
    _style()
    fig, ax = plt.subplots(2, 3, figsize=(FIG_W, FIG_H),
                           gridspec_kw=dict(width_ratios=[0.92, 1.08, 1.05], wspace=0.60, hspace=0.58,
                                            left=0.085, right=0.985, top=0.94, bottom=0.20))
    A, B, CX, D, E, F = ax.flat
    ink, muted = PALETTE['ink'], PALETTE['muted']

    # Shared LC50 range for A and C so the two toxicity panels are directly comparable
    lc_lo = min(r.weighted_q25.min(), s.LC_q25.min())
    lc_hi = max(r.weighted_q75.max(), s.LC_q75.max())
    pad = 0.08 * (lc_hi - lc_lo)
    lc_lim = (lc_lo - pad, lc_hi + pad)

    # ---- A: overall acute toxicity (median, IQR) ----
    for i, t in enumerate([H, C]):
        q = r.loc[t]
        _interval(A, i, q.weighted_median, q.weighted_q25, q.weighted_q75, TREAT_COLORS[t])
    A.set_xticks([0, 1]); A.set_xticklabels([H, C])
    A.set_xlim(-0.55, 1.65); A.set_ylim(*lc_lim)
    A.set_ylabel(LC_LABEL)
    A.set_title('Overall acute toxicity')
    A.text(0.02, 0.98, 'Median and IQR', transform=A.transAxes, va='top', fontsize=FS['note'], color=muted)
    A.text(0.98, 0.02, 'Lower = more toxic ↓', transform=A.transAxes, ha='right', fontsize=FS['note'],
           color=ink)
    _grid(A)

    # ---- B: polymer-specific shifts (C − H), diverging bars ----
    v = p.delta_log10_LC50.sort_values()
    y = np.arange(len(v))
    cols = np.where(v < 0, PALETTE['toxic'], PALETTE['neutral'])
    B.barh(y, v, height=0.68, color=cols, edgecolor='none', zorder=3)
    B.axvline(0, color=ink, lw=0.7, zorder=4)
    span = max(abs(v.min()), abs(v.max()))
    for yi, val in zip(y, v):
        txt = f'{val:+.3f}' if abs(val) < 0.01 else f'{val:+.2f}'   # small shifts keep a 3rd decimal
        B.text(val + (-1 if val < 0 else 1) * span * 0.03, yi, txt, va='center',
               ha='right' if val < 0 else 'left', fontsize=FS['value'] - 0.4, color=muted)
    B.set_yticks(y); B.set_yticklabels([k.replace('_', ' ') for k in v.index])
    B.tick_params(axis='y', length=0, pad=2)
    B.invert_yaxis()
    B.set_xlim(v.min() - span * 0.30, max(v.max(), 0) + span * 0.30)
    B.set_xlabel('Δ median log$_{10}$ LC$_{50}$ (Chlor. − Hydrol.)')
    B.set_title('Polymer-specific toxicity shifts')
    B.text(0.03, 0.03, '← more toxic\nafter chlorination', transform=B.transAxes, fontsize=FS['note'],
           color=ink, ha='left', va='bottom', linespacing=1.1)
    _grid(B, 'x')

    # ---- C: acute toxicity by response class ----
    for i, k in enumerate(CLASSES):
        q = s.loc[k]
        _interval(CX, i, q.LC_median, q.LC_q25, q.LC_q75, CLASS_COLORS[i])
    CX.set_xticks(range(3)); CX.set_xticklabels([k.capitalize() for k in CLASSES])
    CX.set_xlim(-0.45, 2.7); CX.set_ylim(*lc_lim)
    CX.set_ylabel(LC_LABEL)
    CX.set_title('Toxicity by response class')
    CX.text(0.98, 0.02, 'Lower = more toxic ↓', transform=CX.transAxes, ha='right', fontsize=FS['note'],
            color=ink)
    _grid(CX)

    # ---- D: overall biological activity, paired by assay ----
    for _, row in a.iterrows():
        up = row[C] > row[H]
        D.plot([0, 1], [row[H], row[C]], color=PALETTE['toxic'] if up else PALETTE['neutral'],
               alpha=0.28 if up else 0.35, lw=0.5, zorder=1)
    rng = np.random.default_rng(0)
    for i, t in enumerate([H, C]):
        jit = rng.uniform(-0.05, 0.05, len(a))
        D.scatter(i + jit, a[t], s=5, color=TREAT_COLORS[t], alpha=0.55, linewidth=0, zorder=2)
        m = a[t].mean()
        D.scatter(i, m, s=40, marker='D', color=TREAT_COLORS[t], edgecolor=ink, linewidth=0.7, zorder=5)
    D.set_xticks([0, 1]); D.set_xlim(-0.55, 1.55)
    D.set_xticklabels([f'{t}\nmean {a[t].mean():.1f}%' for t in [H, C]], linespacing=1.15)
    for lab, t in zip(D.get_xticklabels(), [H, C]):
        lab.set_color(ink)
    d_max = max(a[H].max(), a[C].max())
    D.set_ylim(0, d_max * 1.16)
    D.set_yticks(np.arange(0, d_max + 1e-9, 20))           # no tick label in the header band
    D.set_ylabel('Predicted active features (%)')
    D.set_title('Overall biological activity')
    D.text(0.5, 0.995, f'n = {len(a)}  ·  Δ mean {a[C].mean() - a[H].mean():+.2f} pp',
           transform=D.transAxes, ha='center', va='top',
           fontsize=FS['note'], color=muted)
    _grid(D)

    # ---- E: assay-level activity shifts ----
    z = a.delta_pp.to_numpy()
    lim = max(0.1, np.abs(z).max())
    edges = np.linspace(-lim, lim, 25)
    hist, edges = np.histogram(z, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    E.bar(centers, hist, width=np.diff(edges) * 0.86, edgecolor='none', zorder=3,
          color=np.where(centers > 0, PALETTE['toxic'], PALETTE['neutral']))
    E.axvline(0, color=ink, lw=0.7, zorder=4)
    E.axvline(z.mean(), color=ink, ls=(0, (3, 2)), lw=0.9, zorder=4)
    E.set_ylim(0, hist.max() * 1.08)
    E.set_xlim(-lim * 1.05, lim * 1.05)
    E.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, integer=True))
    E.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, integer=True))
    E.set_xlabel('Δ active fraction (percentage points)')
    E.set_ylabel('Number of assays')
    E.set_title('Assay-level activity shifts')
    n_up, n_dn = int((z > 0).sum()), int((z < 0).sum())
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    E.legend(handles=[Patch(color=PALETTE['toxic'], label=f'Increased active fraction ({n_up} assays)'),
                      Patch(color=PALETTE['neutral'], label=f'Decreased active fraction ({n_dn} assays)'),
                      Line2D([0], [0], color=ink, ls=(0, (3, 2)), lw=0.9, label=f'Mean {z.mean():+.2f} pp')],
             loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=1, frameon=False, fontsize=FS['note'],
             handlelength=1.4, handleheight=0.8, labelspacing=0.3, borderaxespad=0)
    _grid(E)

    # ---- F: activity by response class (lollipop from zero) ----
    vals = s.activity_mean.to_numpy(float)
    for i, val in enumerate(vals):
        F.vlines(i, 0, val, color=CLASS_COLORS[i], lw=5, alpha=0.30, zorder=2)
        F.scatter(i, val, s=40, color=CLASS_COLORS[i], edgecolor='white', linewidth=0.8, zorder=3)
        F.annotate(f'{val:.1f}%', (i, val), xytext=(0, 6), textcoords='offset points', ha='center',
                   fontsize=FS['value'], fontweight='bold', color=ink)
    F.set_xticks(range(3)); F.set_xticklabels([k.capitalize() for k in CLASSES])
    F.set_xlim(-0.6, 2.6); F.set_ylim(0, vals.max() * 1.22)
    F.set_ylabel('Mean predicted active assays (%)')
    F.set_title('Activity by response class')
    _grid(F)

    for x in ax.flat:
        x.tick_params(axis='x', length=0, pad=3)

    # Panel letters aligned per column / row
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, Hh = fig.bbox.width, fig.bbox.height
    for col in range(3):
        x0 = min(ax[0, col].get_tightbbox(rend).x0, ax[1, col].get_tightbbox(rend).x0) / W
        for row in range(2):
            y1 = min(a_.title.get_window_extent(rend).y0 for a_ in ax[row]) / Hh
            fig.text(x0, y1, 'ABCDEF'[row * 3 + col], fontsize=FS['letter'], fontweight='bold',
                     ha='left', va='bottom')
    fig.text(0.5, 0.005, '* LC$_{50}$ units provisional. IQR describes feature dispersion, not model uncertainty.',
             ha='center', va='bottom', fontsize=FS['note'], color=muted)
    return fig, v, z


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(STUDY/'RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv',low_memory=False)
    master=pd.read_parquet(SRC/'MASTER_DATA/MASTER_FEATURE_TREATMENT_DATA.parquet')
    check(len(master)==len(ref),'Original population mismatch')
    check(master.original_reference_row.is_unique,'Duplicate original row references')
    master=master.sort_values('original_reference_row').reset_index(drop=True)
    check(np.array_equal(master.original_reference_row,np.arange(len(ref))),'Original row index mismatch')
    audit={k:bool(numeric(master[k],ref[k])) for k in ['mz','rt','R','hydro_detect_n','chloro_detect_n']}
    audit.update({k:bool(equal(master[k],ref[k])) for k in ['polymer','response_class','classification_basis']})
    for t in ['hydro','chloro']:
        expected=flag(ref[t+'_reproducible']) if t+'_reproducible' in ref else ref[t+'_detect_n'].ge(2)
        audit[t+'_present']=bool(flag(master[t+'_present']).eq(expected).all())
    check(all(audit.values()),f'Original data audit failed: {audit}')
    m=ids(master.loc[flag(master.eligible),KEY+['R','response_class','classification_basis']]); d=ids(pd.read_parquet(RESP/'FEATURE_LEVEL_R_TOXICITY.parquet'))
    check(len(m)==len(d) and not m.duplicated(KEY).any() and not d.duplicated(KEY).any(),'Response linkage mismatch')
    z=m.merge(d,on=KEY,validate='one_to_one',suffixes=('_original','_code10'))
    check(len(z)==len(m),'Missing response features')
    for k in ['response_class','classification_basis']: check(equal(z[k+'_original'],z[k+'_code10']),k+' changed')
    check(numeric(z.R_original,z.R_code10),'Code 10 R changed')
    check(d.class_label.eq(d.response_class.str.strip().str.lower()).all(),'Response labels changed')
    r=pd.read_csv(OVER/'OVERALL_REGRESSION.csv').set_index('treatment').loc[[H,C]]
    p=pd.read_csv(OVER/'POLYMER_REGRESSION.csv').set_index('polymer')
    a=pd.read_csv(OVER/'OVERALL_ASSAY_COMPARISON.csv')
    s=pd.read_csv(RESP/'class_label_OVERALL.csv').set_index('group').loc[CLASSES]
    check(len(p)==10 and len(a)==111 and a.dataset_id.is_unique,'Incomplete saved summaries')
    check(np.allclose(p[C]-p[H],p.delta_log10_LC50),'Regression contrast mismatch')
    check(np.allclose(a[C]-a[H],a.delta_pp),'Assay contrast mismatch')
    # Fail closed if saved inputs differ from the verified Code 9B results.
    expected = json.loads((OVER/'OVERALL_SUMMARY.json').read_text())
    check(expected['weighting'] == 'equal polymer within treatment; equal assay for overall classification', 'Unexpected weighting')
    observed = dict(
        original_features=len(ref), linked_features=len(d),
        regression_weighted_median_H=float(r.loc[H,'weighted_median']),
        regression_weighted_median_C=float(r.loc[C,'weighted_median']),
        regression_weighted_median_delta=float(r.loc[C,'weighted_median']-r.loc[H,'weighted_median']),
        mean_active_fraction_H_percent=float(a[H].mean()),
        mean_active_fraction_C_percent=float(a[C].mean()),
        mean_activity_delta_pp=float(a.delta_pp.mean()),
        assays_increased=int(a.delta_pp.gt(0).sum()),
        assays_decreased=int(a.delta_pp.lt(0).sum()),
        assays_unchanged=int(a.delta_pp.eq(0).sum()),
        polymers_lower_LC50=int(p.delta_log10_LC50.lt(0).sum()),
        polymers_higher_LC50=int(p.delta_log10_LC50.gt(0).sum()))
    verified = dict(original_features=17447, linked_features=17436,
        regression_weighted_median_H=-1.294994686783114,
        regression_weighted_median_C=-1.3778216742109264,
        regression_weighted_median_delta=-0.08282698742781247,
        mean_active_fraction_H_percent=30.069400760445703,
        mean_active_fraction_C_percent=30.995461158224742,
        mean_activity_delta_pp=0.9260603977790461,
        assays_increased=89, assays_decreased=22, assays_unchanged=0,
        polymers_lower_LC50=6, polymers_higher_LC50=4)
    for k, val in observed.items():
        check(np.isclose(val, expected[k], rtol=0, atol=1e-8), f'Code 9B CSV/JSON mismatch: {k}: {val} vs {expected[k]}')
        check(np.isclose(val, verified[k], rtol=0, atol=1e-8), f'Verified result mismatch: {k}: {val} vs {verified[k]}')
    check(np.isfinite(a[[H,C,'delta_pp']].to_numpy(float)).all(), 'Nonfinite assay values')
    check(a[[H,C]].apply(lambda x: x.between(0,100)).all().all(), 'Invalid activity percentages')
    audit['verified_code9b_summary'] = observed
    print('Verified plotting values:', json.dumps(observed, indent=2))

    common=d.groupby(['polymer','class_label']).size().unstack(fill_value=0).reindex(columns=CLASSES,fill_value=0)
    common=common.index[common.gt(0).all(axis=1)]
    for k in CLASSES:
        x=d[d.polymer.isin(common)&d.class_label.eq(k)]
        check(len(x)==s.loc[k,'n_features'],'Class count mismatch')
        check(np.allclose(quant(x,LC),s.loc[k,['LC_q25','LC_median','LC_q75']].to_numpy(float)),'Class LC50 mismatch')
        check(np.isclose(x.groupby('polymer').active_pct.mean().mean(),s.loc[k,'activity_mean']),'Class activity mismatch')
    audit.update(code10_R_preserved=True,code10_classes_preserved=True,class_summaries_verified=True,linked_features=len(d),original_features=len(ref),common_class_polymers=list(common),structural_annotations_independently_verified=False)
    (OUT/'ORIGINAL_WORKFLOW_AUDIT.json').write_text(json.dumps(audit,indent=2))
    fig, v, z = plot_figure(r, p, a, s)
    for ext in ['pdf', 'png', 'tiff', 'svg']:
        kw = {'dpi': 600} if ext in ('png', 'tiff') else {}
        if ext == 'tiff':
            kw['pil_kwargs'] = {'compression': 'tiff_lzw'}
        fig.savefig(OUT/f'FIGURE_COMBINED_TOXICITY.{ext}', bbox_inches='tight', pad_inches=0.04, **kw)
    print('Displaying newly generated verified figure from:', OUT)
    plt.show(); plt.close(fig)

    summary={'original_features':len(ref),'linked_features':len(d),'polymers_lower_LC50':int((v<0).sum()),'mean_assay_shift_pp':float(z.mean()),'LC50_units_provisional':True,'statistical_inference':False,'original_workflow_audit_passed':True}
    (OUT/'FINAL_SUMMARY.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); print('Saved:',OUT)
    print('* LC50 units provisional. IQR describes feature dispersion, not model uncertainty. Shared features occur in both treatment populations. No mixture toxicity inference.')
if __name__=='__main__': main()