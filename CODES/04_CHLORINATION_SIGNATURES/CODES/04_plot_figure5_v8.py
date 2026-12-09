# -*- coding: utf-8 -*-
"""Figure 5 V8: polished, audited four-panel manuscript figure for CF + strictly matched SIRIUS + relaxed HS V2,
with the Tier 1A/1B cross-workflow comparison.
Run in Google Colab after the Figure 5 integration script and the corrected 128-vs-111 comparison script.
Does not rerun or change analyses.  Loading, validation and every audit are unchanged from V7; only the plotting is rebuilt.
A  workflow (independent evidence streams)      B  SIRIUS Cl formula and supported HS among CF features (+ n, + summary row)
C  homologous-series FEATURES by evidence level  D  Tier 1A/1B candidates: matched / unmatched across workflows
Missing HS for TPU is NOT zero.  All text black; HS shades are orange (dark orange = formula-supported subset);
Tier 1A = blue family, Tier 1B = teal family (dark = matched, light = unmatched).
"""
from pathlib import Path
import os
import hashlib
import datetime
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch


ROOT = Path(os.environ.get('PLASTIC_STUDY_DIR', str(Path(__file__).resolve().parent.parent / 'DATA')))
RESULTS = ROOT/'RESULTS'
INTEGRATED = Path(os.environ.get('FIG5_INTEGRATED_DIR', RESULTS/'FIGURE5_CF_SIRIUS_HS_V2_INTEGRATED'))
HS_DIR = Path(os.environ.get('FIG5_HS_DIR', RESULTS/'HS_REBUILT_RELAXED_FIGURE_READY_V2'))
RESPONSE_DIR = Path(os.environ.get('FIG5_RESPONSE_DIR', RESULTS/'MANUSCRIPT_FINAL_FIGURES'/'FIGURE_4_PARALLEL_PIPELINES'/'SI_DATA'))
OUT = Path(os.environ.get('FIG5_OUTPUT_DIR', RESULTS/'MANUSCRIPT_FINAL_FIGURES'/'FIGURE5_V8_POLISHED'))
MATCH_DIR = Path(os.environ.get('FIG5_MATCH_DIR', RESULTS/'COMPARE_TIER1_VS_CL_HS_CORRECTED'))
DPI = int(os.environ.get('FIG5_DPI', '600'))
ORDER = ['TPU_Ester','TPU_Ether','TPU_Hard','PET','PCL','PA6','PS','PE','PP','PVC']
HS_ORDER = ['PET','PCL','PA6','PS','PE','PP','PVC']
LABEL = {p:p.replace('_',' ') for p in ORDER}

# ---- palette (signature hues; HS family = oranges) ----------------------------------------------
GREEN='#2E9E5B'; DARK='#14502F'; ORANGE='#E69F00'; BLUE='#4C78A8'
PALE_ORANGE='#EFCF95'; DARK_ORANGE='#8F5A00'          # candidate | formula-supported (a subset of supported HS)
TRACK='#E9EDF0'; BAND='#F4F6F8'; GRID='#E5E9ED'; SEP='#8A9199'
D_COLORS={'matched_A':'#174D88','matched_B':'#15857B','only_A':'#A9C8E8','only_B':'#B5DCD6'}   # blue family = 1A, teal family = 1B
INK='#000000'                                          # ALL text is black

# ---- safeguards -----------------------------------------------------------------------------------
def log_inputs(files, out_dir, name):
    """Record exactly which input files produced the figure (path, modified time, md5)."""
    rows = []
    for label, path in files.items():
        path = Path(path)
        if not path.is_file():
            continue
        md5 = hashlib.md5()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                md5.update(chunk)
        rows.append({'input': label, 'file': str(path), 'md5': md5.hexdigest(),
                     'modified': datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec='seconds')})
    audit = pd.DataFrame(rows)
    audit.to_csv(Path(out_dir) / f'{name}_input_provenance.csv', index=False)
    print('\nInput files used:'); print(audit[['input', 'modified', 'md5']].to_string(index=False))
    return audit

def check_panels(fig):
    """Stop before saving if any visible axes is empty."""
    empty = [i for i, ax in enumerate(fig.axes)
             if ax.axison and not (len(ax.lines) + len(ax.patches) + len(ax.collections) + len(ax.images) + len(ax.texts))]
    if empty:
        raise RuntimeError(f'Figure not saved: empty axes detected: {empty}')
    print(f'[check] all {len(fig.axes)} axes contain content')

def report_fonts(fig, target_width_in=7.2):
    sizes = [t.get_fontsize() for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    w, h = fig.get_size_inches(); k = target_width_in / w
    print(f'[fonts] canvas {w:.1f} x {h:.1f} in; smallest text {min(sizes):.1f} pt; scaled to {target_width_in} in wide '
          f'(x{k:.2f}): smallest = {min(sizes) * k:.1f} pt, figure height = {h * k:.1f} in')

# ==================================================================================================
# DATA LOADING, VALIDATION AND FEATURE-LEVEL AUDIT  (unchanged from V7)
# ==================================================================================================
def load(path, cols):
    if not path.is_file():
        raise FileNotFoundError(f'Missing required file: {path}\nRun the V2 HS and integrated CF+SIRIUS+HS scripts first.')
    d=pd.read_csv(path,low_memory=False)
    absent=[c for c in cols if c not in d.columns]
    if absent: raise ValueError(f'{path.name}: missing required columns: {absent}')
    if d.polymer.duplicated().any(): raise ValueError(f'{path.name}: repeated polymer rows')
    return d.set_index('polymer')

C=load(INTEGRATED/'02_FIGURE5_POLYMER_COUNTS.csv',
       ['polymer','HS_evaluated','CF_prioritized','SIRIUS_Cl_formula','candidate_HS','supported_HS',
        'formula_supported_HS','SIRIUS_Cl_and_supported_HS','supported_HS_without_SIRIUS_Cl',
        'SIRIUS_Cl_without_supported_HS'])
H=load(HS_DIR/'07_FIGURE_READY_POLYMER_SUMMARY.csv',
       ['polymer','CF_prioritized','n_candidate_series','n_supported_series','n_formula_supported_series'])
if set(C.index)!=set(ORDER): raise ValueError('Integrated counts must contain exactly 10 polymers')
if set(H.index)!=set(HS_ORDER): raise ValueError('HS series summary must contain exactly 7 polymers')
C=C.reindex(ORDER); H=H.reindex(HS_ORDER)
for p in HS_ORDER:
    if int(C.loc[p,'CF_prioritized'])!=int(H.loc[p,'CF_prioritized']):
        raise ValueError(f'{p}: HS and integration CF counts disagree; do not plot mismatched datasets')
for p in ORDER:
    expected=p in HS_ORDER
    raw=str(C.loc[p,'HS_evaluated']).strip().lower() in ('true','1','yes')
    if raw!=expected: raise ValueError(f'{p}: HS_evaluated inconsistent with the evaluated polymer list')
for p in HS_ORDER:
    r=C.loc[p]
    cf=int(r.CF_prioritized); sir=int(r.SIRIUS_Cl_formula)
    cand=int(r.candidate_HS); sup=int(r.supported_HS); form=int(r.formula_supported_HS)
    both=int(r.SIRIUS_Cl_and_supported_HS)
    if not (0<=form<=sup<=cand<=cf and 0<=both<=min(sup,sir)):
        raise ValueError(f'{p}: invalid nested or overlapping feature counts')
    if int(r.supported_HS_without_SIRIUS_Cl)+both!=sup or int(r.SIRIUS_Cl_without_supported_HS)+both!=sir:
        raise ValueError(f'{p}: partition fails conservation')
    hs=H.loc[p]
    if not (0<=int(hs.n_formula_supported_series)<=int(hs.n_supported_series)<=int(hs.n_candidate_series)):
        raise ValueError(f'{p}: series categories are not nested')

# Independently verify every SIRIUS-Cl + supported-HS overlap against the
# feature-level integration, and compare with the original HS-V2 formula flag.
# The two sources are NOT interchangeable: V2 source formula vs strict SIRIUS.
MASTER_PATH = INTEGRATED/'01_MASTER_CF_SIRIUS_HS_V2_FEATURES.csv'
if not MASTER_PATH.exists():
    raise FileNotFoundError(f'Feature-level verification requires {MASTER_PATH}')
M = pd.read_csv(MASTER_PATH, low_memory=False)
required_master = ['polymer','HS_evaluated','SIRIUS_Cl_formula','supported_HS',
                   'HS_Cl_formula_V2_source','SIRIUS_Cl_and_supported_HS']
missing = [c for c in required_master if c not in M.columns]
if missing: raise ValueError(f'Master integration missing columns: {missing}')
def bool_series(v):
    return v.astype('string').str.strip().str.lower().isin(['true','1','yes']).fillna(False).astype(bool)
if len(M)!=int(C.CF_prioritized.sum()):
    raise ValueError('Master feature count differs from polymer summary')
if set(M.polymer.dropna().unique())!=set(ORDER):
    raise ValueError('Master does not contain exactly the expected ten polymers')
M['_strict_cl']=bool_series(M['SIRIUS_Cl_formula'])
M['_supported']=bool_series(M['supported_HS'])
M['_v2_cl']=bool_series(M['HS_Cl_formula_V2_source'])
M['_stored_overlap']=bool_series(M['SIRIUS_Cl_and_supported_HS'])
M['_recomputed_overlap']=M['_strict_cl'] & M['_supported']
if (M['_stored_overlap'] != M['_recomputed_overlap']).any():
    raise ValueError('Master overlap flag differs from independently recomputed intersection')
if M.duplicated(subset=['polymer','CF_row_number']).any() if 'CF_row_number' in M else False:
    raise ValueError('Duplicate polymer / CF row in integrated master')
audit_rows=[]
for p in ORDER:
    z=M[M.polymer.eq(p)]
    if len(z)!=int(C.loc[p,'CF_prioritized']):
        raise ValueError(f'{p}: master feature rows do not match count summary')
    strict_cl=int(z['_strict_cl'].sum())
    if strict_cl!=int(C.loc[p,'SIRIUS_Cl_formula']):
        raise ValueError(f'{p}: strict SIRIUS Cl count does not match master')
    if p in HS_ORDER:
        strict_both=int(z['_recomputed_overlap'].sum())
        v2_both=int((z['_v2_cl'] & z['_supported']).sum())
        v2_only=int((z['_v2_cl'] & ~z['_strict_cl'] & z['_supported']).sum())
        strict_only=int((~z['_v2_cl'] & z['_strict_cl'] & z['_supported']).sum())
        if strict_both!=int(C.loc[p,'SIRIUS_Cl_and_supported_HS']):
            raise ValueError(f'{p}: strict overlap count does not match summary')
        if int(z['_supported'].sum())!=int(C.loc[p,'supported_HS']):
            raise ValueError(f'{p}: supported HS count does not match summary')
    else:
        strict_both=v2_both=v2_only=strict_only=np.nan
        if z['_supported'].any() or z['_recomputed_overlap'].any():
            raise ValueError(f'{p}: HS not evaluated but HS flag is true')
    audit_rows.append({'polymer':p,'CF_features':len(z),'strict_SIRIUS_Cl':strict_cl,
                       'strict_SIRIUS_Cl_and_supported_HS':strict_both,
                       'V2_source_Cl_and_supported_HS':v2_both,
                       'V2_only_among_supported_HS':v2_only,
                       'strict_only_among_supported_HS':strict_only,
                       'net_V2_minus_strict':v2_both-strict_both if p in HS_ORDER else np.nan})
AUDIT=pd.DataFrame(audit_rows)
STRICT_TOTAL=int(AUDIT.strict_SIRIUS_Cl_and_supported_HS.sum())
V2_TOTAL=int(AUDIT.V2_source_Cl_and_supported_HS.sum())
if STRICT_TOTAL != int(C.loc[HS_ORDER,'SIRIUS_Cl_and_supported_HS'].sum()):
    raise ValueError('Grand total mismatch after feature-level audit')
OUT.mkdir(parents=True,exist_ok=True)
AUDIT.to_csv(OUT/'Figure5_V8_OVERLAP_AUDIT_BY_POLYMER.csv',index=False)
review=M.loc[M.polymer.isin(HS_ORDER) & M['_supported'] &
             (M['_strict_cl'] != M['_v2_cl'])].copy()
review['discrepancy_type']=np.where(review['_v2_cl'],'V2_formula_Cl_only','strict_SIRIUS_Cl_only')
review.to_csv(OUT/'Figure5_V8_OVERLAP_DISCORDANT_FEATURES.csv',index=False)
print('\n=== FEATURE-LEVEL CHLORINE / HS OVERLAP VERIFICATION ===')
print(AUDIT.to_string(index=False))
print(f'V2 source formula + supported HS: {V2_TOTAL}; strictly matched SIRIUS Cl + supported HS: {STRICT_TOTAL}')
print(f'Net difference: {V2_TOTAL-STRICT_TOTAL:+d}. Source-specific differences are exported for review.')
if V2_TOTAL != 113 or STRICT_TOTAL != 111:
    print('NOTE: counts differ from previously observed 113 and 111; current data are used, never forced.')

# Optional response workflow from the original plotting script, if it is available.
response_file=RESPONSE_DIR/'Figure4A_pipeline1_response_transformation.csv'
response=None
if response_file.is_file():
    d=pd.read_csv(response_file)
    if {'stage','count'}.issubset(d.columns):
        response=d.drop_duplicates('stage').set_index('stage')['count']
        required_stages=['Induced','Response-supported','Tier 1A/1B']
        if not all(s in response.index for s in required_stages): response=None

log_inputs({'integrated polymer counts': INTEGRATED/'02_FIGURE5_POLYMER_COUNTS.csv',
            'HS series summary': HS_DIR/'07_FIGURE_READY_POLYMER_SUMMARY.csv',
            'integrated master features': MASTER_PATH,
            'response workflow (optional)': response_file}, OUT, 'Figure5')

# ---- validated cross-workflow comparison (unchanged from V7) -------------------------------------
SUMMARY_FILE = MATCH_DIR/'07_OVERLAP_SUMMARY_BY_POLYMER.csv'
MATCH_FILE = MATCH_DIR/'04_ONE_TO_ONE_OVERLAP.csv'
TIER_FILE = MATCH_DIR/'01_TIER1A_1B_ALL.csv'
for path in (SUMMARY_FILE,MATCH_FILE,TIER_FILE):
    if not path.is_file():
        raise FileNotFoundError(f'Missing cross-workflow file: {path}\nRun the corrected 128-vs-111 comparison script first.')
S=pd.read_csv(SUMMARY_FILE,low_memory=False)
X=pd.read_csv(MATCH_FILE,low_memory=False)
T=pd.read_csv(TIER_FILE,low_memory=False)
for frame, columns, name in [(S,['polymer','tier1A','tier1B','tier1_total','clhs_total','overlap_all_matched','overlap_ambiguous_review'], 'summary'),
                             (X,['polymer','tier','ambiguous_match','tier_key','clhs_key'],'matched features'),
                             (T,['_polymer','revised_evidence_tier','_row_key'],'Tier features')]:
    absent=[c for c in columns if c not in frame.columns]
    if absent: raise ValueError(f'{name} missing required columns: {absent}')
if S.polymer.duplicated().any() or set(S.polymer)!=set(ORDER):
    raise ValueError('Comparison summary must have one row per polymer (all ten)')
S=S.set_index('polymer').reindex(ORDER)
if len(T)!=128 or len(X)!=30 or int(S.clhs_total.sum())!=111:
    raise ValueError(f'Comparison input counts differ: Tier={len(T)}, overlap={len(X)}, Cl+HS={int(S.clhs_total.sum())}; review inputs before plotting')
if X.tier_key.duplicated().any() or X.clhs_key.duplicated().any():
    raise ValueError('Cross-workflow matches must be one-to-one')
if X.ambiguous_match.astype(str).str.lower().isin(['true','1','yes']).any():
    raise ValueError('Ambiguous matched features present: manual review required before plotting')
if not set(X.tier_key).issubset(set(T._row_key)):
    raise ValueError('Matched Tier keys absent from Tier master')
if not (S.tier1_total == S.tier1A+S.tier1B).all():
    raise ValueError('Tier 1A/1B summary inconsistent')
if not (S.overlap_all_matched == X.groupby('polymer').size().reindex(ORDER,fill_value=0)).all():
    raise ValueError('Per-polymer overlap summary disagrees with matched-feature table')
# HS was not evaluated for TPU systems. The integrated summary intentionally
# stores NaN for their HS intersections; the comparison table stores 0 selected
# Cl+HS rows. Check evaluated polymers only, and audit TPU status separately.
fig5_clhs = pd.to_numeric(C['SIRIUS_Cl_and_supported_HS'], errors='coerce')
comparison_clhs = pd.to_numeric(S['clhs_total'], errors='coerce')
for p in HS_ORDER:
    expected = fig5_clhs.loc[p]
    observed = comparison_clhs.loc[p]
    if pd.isna(expected) or pd.isna(observed) or int(expected) != int(observed):
        raise ValueError(f'{p}: Cl+HS count mismatch: Figure5={expected}, comparison={observed}')
for p in [q for q in ORDER if q not in HS_ORDER]:
    if not pd.isna(fig5_clhs.loc[p]):
        raise ValueError(f'{p}: integrated HS intersection should be missing (HS not evaluated), not a measured count')
    if pd.isna(comparison_clhs.loc[p]) or int(comparison_clhs.loc[p]) != 0:
        raise ValueError(f'{p}: comparison selection should contain zero Cl+HS rows for unevaluated HS')
print('[check] Cl+HS counts agree for all 7 HS-evaluated polymers; TPU HS remains not evaluated')
if len(X)!=int(S.overlap_all_matched.sum()): raise ValueError('Overlap grand totals disagree')
if not set(X.tier).issubset({'Tier 1A','Tier 1B'}): raise ValueError('Unexpected Tier labels in matches')
if not (T.groupby('_polymer').size().reindex(ORDER,fill_value=0) == S.tier1_total).all():
    raise ValueError('Tier source rows disagree with summary')
matched_counts=X.groupby(['polymer','tier']).size()
D_COUNTS={}
for p in ORDER:
    ma=int(matched_counts.get((p,'Tier 1A'),0)); mb=int(matched_counts.get((p,'Tier 1B'),0))
    a=int(S.loc[p,'tier1A']); b=int(S.loc[p,'tier1B'])
    if ma>a or mb>b: raise ValueError(f'{p}: matched tier exceeds available features')
    D_COUNTS[p]={'matched_A':ma,'matched_B':mb,'only_A':a-ma,'only_B':b-mb,'total':a+b}
TOTAL_MATCH=len(X)
# Calculate tier composition from the actual matched-feature records; do not hard-code it.
MATCHED_A = sum(D_COUNTS[p]['matched_A'] for p in ORDER)
MATCHED_B = sum(D_COUNTS[p]['matched_B'] for p in ORDER)
if MATCHED_A + MATCHED_B != TOTAL_MATCH:
    raise ValueError(f'Matched tier partition fails: {MATCHED_A} + {MATCHED_B} != {TOTAL_MATCH}')
if sum(D_COUNTS[p]['total'] for p in ORDER) != len(T):
    raise ValueError('Panel D total candidates disagree with Tier input')
if sum(D_COUNTS[p]['only_A'] + D_COUNTS[p]['only_B'] for p in ORDER) != len(T) - TOTAL_MATCH:
    raise ValueError('Panel D unmatched partition fails')
print(f'Cross-workflow audit: {len(T)} Tier features; {int(S.clhs_total.sum())} Cl+HS; '
      f'{TOTAL_MATCH} one-to-one overlaps (Tier 1A={MATCHED_A}, Tier 1B={MATCHED_B}); '
      f'PA6={int(S.loc["PA6","overlap_all_matched"])}')
log_inputs({'comparison polymer summary':SUMMARY_FILE,'comparison matched features':MATCH_FILE,'comparison Tier features':TIER_FILE},OUT,'Figure5_convergence')

# ==================================================================================================
# PLOTTING (rebuilt in V8)
# ==================================================================================================
mpl.rcParams.update({'font.family':'sans-serif',
 'font.sans-serif':['Arial','Helvetica','Liberation Sans','Nimbus Sans','DejaVu Sans'],
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','hatch.linewidth':0.7,
 'figure.facecolor':'white','axes.facecolor':'white','axes.linewidth':0.8,
 'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK})

def text_width_in(strings, fontsize, weight='normal'):
    """Width (inches) of the widest string, measured with the current font settings."""
    tmp = plt.figure(figsize=(2, 2))
    try:
        renderer = tmp.canvas.get_renderer()
    except Exception:
        plt.close(tmp)
        return max((len(str(t)) for t in strings), default=0) * 0.0068 * fontsize
    w = max((tmp.text(0, 0, str(t), fontsize=fontsize, fontweight=weight).get_window_extent(renderer).width
             for t in strings), default=0.0) / tmp.dpi
    plt.close(tmp)
    return w

# ---- numbers used in the panels -------------------------------------------------------------------
cf_total=int(C.CF_prioritized.sum()); sir_total=int(C.SIRIUS_Cl_formula.sum())
hs_total=int(C.loc[HS_ORDER,'supported_HS'].sum())
formula_total=int(C.loc[HS_ORDER,'formula_supported_HS'].sum())
both_total=int(C.loc[HS_ORDER,'SIRIUS_Cl_and_supported_HS'].sum())
tpu_tier=sum(D_COUNTS[p]['total'] for p in ORDER if p not in HS_ORDER)       # Tier 1A/1B features of polymers without HS

# ---- layout (all sizes in inches): 10.8 in wide so that the text stays legible at journal width ---
FIG_W=10.8; MARGIN=0.12
CD_N=len(HS_ORDER); CD_ROW_IN=0.36; CD_AX_H=CD_ROW_IN*CD_N
CD_XLAB_IN, CD_LEGEND_IN, TITLE_IN = 0.50, 0.62, 0.30
SUM_Y=len(ORDER)+0.6; B_UNITS=SUM_Y+0.62+0.5; B_PITCH=0.30; B_AX_H=B_UNITS*B_PITCH
B_XLAB_IN, B_LEGEND_IN = 0.50, 0.48
ROW_GAP, TOP_MARGIN = 0.20, 0.12
y_cd_axes=MARGIN+CD_XLAB_IN
y_cd_legend=y_cd_axes+CD_AX_H
y_cd_title=y_cd_legend+CD_LEGEND_IN
bottom_row_top=y_cd_title+TITLE_IN
y_b_axes=bottom_row_top+ROW_GAP+B_XLAB_IN
y_b_legend=y_b_axes+B_AX_H
y_b_title=y_b_legend+B_LEGEND_IN
FIG_H=y_b_title+TITLE_IN+TOP_MARGIN
A_X0, A_W = MARGIN, 5.25
B_X0, B_NAMES_W = 5.67, 1.40
B_BARS_X=B_X0+B_NAMES_W; B_BARS_W=FIG_W-MARGIN-B_BARS_X
C_AX_X, C_AX_W = 0.75, 4.35
D_AX_X=5.95; D_AX_W=FIG_W-MARGIN-D_AX_X

fig=plt.figure(figsize=(FIG_W,FIG_H),facecolor='white')
def add_axes_in(left,bottom,width,height):
    return fig.add_axes([left/FIG_W,bottom/FIG_H,width/FIG_W,height/FIG_H])
axA=add_axes_in(A_X0,bottom_row_top+ROW_GAP,A_W,y_b_title-(bottom_row_top+ROW_GAP))
axBn=add_axes_in(B_X0,y_b_axes,B_NAMES_W,B_AX_H)
axB=add_axes_in(B_BARS_X,y_b_axes,B_BARS_W,B_AX_H)
axC=add_axes_in(C_AX_X,y_cd_axes,C_AX_W,CD_AX_H)
axD=add_axes_in(D_AX_X,y_cd_axes,D_AX_W,CD_AX_H)
axLegC=add_axes_in(C_AX_X,y_cd_legend,C_AX_W,CD_LEGEND_IN)
axLegD=add_axes_in(D_AX_X,y_cd_legend,D_AX_W,CD_LEGEND_IN)

LET_FS, TITLE_FS = 22, 11.5
def letter_title(letter,x_letter,x_title,y,title):
    fig.text(x_letter/FIG_W,y/FIG_H,letter,fontsize=LET_FS,fontweight='bold',ha='left',va='bottom')
    fig.text(x_title/FIG_W,(y+0.04)/FIG_H,title,fontsize=TITLE_FS,fontweight='bold',ha='left',va='bottom')
letter_title('A',0.05,0.50,y_b_title,'Independent evidence streams')
letter_title('B',5.40,5.85,y_b_title,'SIRIUS Cl and supported HS among CF features')
letter_title('C',0.05,0.50,y_cd_title,'Homologous-series features by evidence level')
letter_title('D',5.40,5.85,y_cd_title,'Tier 1A/1B candidates and cross-workflow overlap')

# ==================================================================================================
# A. workflow schematic (boxes tall enough for three lines; clean bracket to the cross-workflow count)
# ==================================================================================================
axA.set_xlim(0,100); axA.set_ylim(0,100); axA.axis('off')
A_PPU=A_W/100.0
def fit_fs(txt,fs,weight,max_in,floor=7.0):
    while fs>floor and text_width_in([txt],fs,weight)>max_in:
        fs-=0.2
    return fs
def wbox(x,y,w,h,title,main,note,color,emph=False):
    axA.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.8',
                                 fc=(color+'14') if emph else 'white',ec=color,lw=1.6 if emph else 1.0,zorder=2))
    inner=(w-3.6)*A_PPU
    offs=(3.4,9.6,15.2) if note else (4.8,12.0)
    axA.text(x+2.2,y+h-offs[0],title,fontsize=fit_fs(title,10.0,'bold',inner),fontweight='bold',va='top',zorder=4)
    axA.text(x+2.2,y+h-offs[1],main,fontsize=fit_fs(main,10.2,'bold',inner),fontweight='bold',va='top',zorder=4)
    if note:
        axA.text(x+2.2,y+h-offs[2],note,fontsize=fit_fs(note,8.4,'normal',inner),va='top',zorder=4)
def seg(xs,ys,color,arrow=False,lw=1.2):
    axA.plot(xs,ys,color=color,lw=lw,solid_capstyle='butt',zorder=1)
    if arrow:
        axA.annotate('',xy=(xs[-1],ys[-1]),xytext=(xs[-2],ys[-2]),zorder=4,
                     arrowprops=dict(arrowstyle='-|>',color=color,lw=lw,mutation_scale=9,shrinkA=0,shrinkB=0))

HH=20; LX,LW,RX,RW=3,38,47,52; Y1,Y2,Y3=71,45,19
CL,CR=LX+LW/2,RX+RW/2
for cx,x0,w,col,lab in [(CL,LX,LW,BLUE,'Response / transformation'),(CR,RX,RW,GREEN,'ChloroFinder / molecular')]:
    axA.text(cx,97.2,lab,ha='center',va='center',fontsize=10.8,fontweight='bold',color=col)
    axA.plot([x0,x0+w],[94.6,94.6],color=col,lw=1.7,solid_capstyle='butt')
if response is not None:
    induced=int(response['Induced']); resp=int(response['Response-supported']); tier=int(response['Tier 1A/1B'])
    if tier!=len(T): raise ValueError('Response pipeline Tier total differs from comparison input')
    wbox(LX,Y1,LW,HH,'Induced response',f'{induced:,} features',None,BLUE)
    wbox(LX,Y2,LW,HH,'Response-supported',f'{resp:,} features',None,BLUE)
    seg([CL,CL],[Y1,Y2+HH+0.4],BLUE,arrow=True); seg([CL,CL],[Y2,Y3+HH+0.4],BLUE,arrow=True)
else:
    wbox(LX,Y2,LW,HH,'Response / transformation','Summary unavailable',None,BLUE)
    seg([CL,CL],[Y2,Y3+HH+0.4],BLUE,arrow=True)
wbox(LX,Y3,LW,HH,'Tier 1A/1B',f'{len(T):,} candidates',None,BLUE,True)
BW=(RW-2)/2; SX,HX=RX,RX+RW-BW; SC,HC=SX+BW/2,HX+BW/2
wbox(RX,Y1,RW,HH,'ChloroFinder prioritization',f'{cf_total:,} features','10 polymers',GREEN)
seg([CR,CR],[Y1,Y1-3.0],GREEN); seg([SC,HC],[Y1-3.0,Y1-3.0],GREEN)
seg([SC,SC],[Y1-3.0,Y2+HH+0.4],GREEN,arrow=True); seg([HC,HC],[Y1-3.0,Y2+HH+0.4],ORANGE,arrow=True)
wbox(SX,Y2,BW,HH,'SIRIUS Cl',f'{sir_total:,} features','10 polymers',GREEN)
wbox(HX,Y2,BW,HH,'Supported HS',f'{hs_total:,} features',f'{formula_total:,} formula-supported',ORANGE)
seg([SC,SC],[Y2,Y2-2.6],GREEN); seg([HC,HC],[Y2,Y2-2.6],ORANGE); seg([SC,HC],[Y2-2.6,Y2-2.6],DARK)
seg([CR,CR],[Y2-2.6,Y3+HH+0.4],DARK,arrow=True)
wbox(RX,Y3,RW,HH,'SIRIUS Cl + supported HS',f'{both_total:,} features','7 HS-evaluated polymers',DARK,True)
# the two workflows meet: bracket from both Tier 1A/1B and the Cl + HS box to the matched-feature count
YB=11.2; XM=(CL+CR)/2
seg([CL,CL],[Y3,YB],BLUE); seg([CL,XM],[YB,YB],BLUE)
seg([CR,CR],[Y3,YB],DARK); seg([XM,CR],[YB,YB],DARK)
axA.text(XM,YB,f'{TOTAL_MATCH} matched features across workflows',ha='center',va='center',fontsize=9.8,fontweight='bold',zorder=6,
         bbox=dict(boxstyle='round,pad=0.4',facecolor='white',edgecolor='#75619B',lw=1.1))

# ==================================================================================================
# B. mutually exclusive stacked evidence among CF features (+ n column, + summary row)
# ==================================================================================================
sum_row={'n':int(C.loc[HS_ORDER,'CF_prioritized'].sum()),
         'sir_only':int(C.loc[HS_ORDER,'SIRIUS_Cl_without_supported_HS'].sum()),
         'both':both_total,
         'hs_only':int(C.loc[HS_ORDER,'supported_HS_without_SIRIUS_Cl'].sum())}
for ax in (axBn,axB):
    for i in range(0,len(ORDER),2):
        ax.axhspan(i-0.5,i+0.5,color=BAND,lw=0,zorder=0)
    ax.set_ylim(SUM_Y+0.62,-0.5)
    ax.axhline(len(ORDER)-0.5+0.12,color=SEP,lw=0.9,zorder=1)
    for s in ('top','right','left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
axBn.set_xlim(0,1); axBn.set_xticks([]); axBn.set_yticks([]); axBn.spines['bottom'].set_visible(False)
for i,p in enumerate(ORDER):
    axBn.text(0.64,i,LABEL[p],ha='right',va='center',fontsize=10)
    axBn.text(0.99,i,f"{int(C.loc[p,'CF_prioritized']):,}",ha='right',va='center',fontsize=10)
axBn.text(0.64,SUM_Y,'HS-evaluated (7)',ha='right',va='center',fontsize=10,fontweight='bold')
axBn.text(0.99,SUM_Y,f"{sum_row['n']:,}",ha='right',va='center',fontsize=10,fontweight='bold')
axBn.text(0.99,-0.78,'CF n',ha='right',va='bottom',fontsize=10,fontweight='bold')

BH=0.62
axB.set_xlim(0,100); axB.set_yticks([])
axB.set_xticks([0,25,50,75,100]); axB.tick_params(axis='x',length=3.5,labelsize=10,pad=3)
axB.spines['bottom'].set_visible(True)
axB.set_xlabel('Share of CF-prioritized features (%)',fontsize=10.5,labelpad=5)
axB.grid(axis='x',color=GRID,lw=0.7,zorder=0); axB.set_axisbelow(True)

def evidence_bar(y,n,sir_only,both,hs_only):
    axB.barh(y,100,color=TRACK,height=BH,zorder=1)
    x0=0.0; tiny=[]
    for v,name,color in ((sir_only,'SIRIUS only',GREEN),(both,'Both',DARK),(hs_only,'HS only',ORANGE)):
        if v<=0:
            continue
        w=100*v/n
        axB.barh(y,w,left=x0,height=BH,color=color,edgecolor='white',lw=0.6,zorder=3)
        if w/100*B_BARS_W>=text_width_in([f'{v:,}'],9.2,'bold')+0.05:         # label inside only if it really fits
            axB.text(x0+w/2,y,f'{v:,}',ha='center',va='center',fontsize=9.2,fontweight='bold',
                     color='white' if color==DARK else INK,zorder=4)
        else:
            tiny.append(f'{name} {v:,}')
        x0+=w
    if tiny:                                                                    # narrow segments are named just after the bar
        axB.text(x0+1.2,y,'  ·  '.join(tiny),ha='left',va='center',fontsize=8.6,zorder=5)
        if x0>65:
            print(f'[check] panel B row y={y:.1f}: bars fill {x0:.0f}% of the track; the small-segment label may run off the axes')
for i,p in enumerate(ORDER):
    r=C.loc[p]; n=int(r.CF_prioritized)
    if p in HS_ORDER:
        evidence_bar(i,n,int(r.SIRIUS_Cl_without_supported_HS),int(r.SIRIUS_Cl_and_supported_HS),int(r.supported_HS_without_SIRIUS_Cl))
    else:                                                                       # HS not evaluated: never plotted as zero
        v=int(r.SIRIUS_Cl_formula)
        axB.barh(i,100,color=TRACK,height=BH,zorder=1)
        if v>0:
            axB.barh(i,100*v/n,height=BH,color='#CBE9D7',edgecolor=GREEN,lw=0.8,hatch='////',zorder=3)
        axB.text(max(100*v/n+2.0,2.0),i,(f'{v:,} SIRIUS Cl  ·  ' if v>0 else '')+'HS not evaluated',ha='left',va='center',
                 fontsize=9.3,style='italic',zorder=4)
evidence_bar(SUM_Y,sum_row['n'],sum_row['sir_only'],sum_row['both'],sum_row['hs_only'])
axB.legend(handles=[Patch(facecolor=GREEN,label='SIRIUS Cl only'),Patch(facecolor=DARK,label='Both'),
                    Patch(facecolor=ORANGE,label='Supported HS only'),Patch(facecolor=TRACK,label='HS not evaluated')],
           ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0.05,1.0),fontsize=9.8,handlelength=1.3,
           columnspacing=1.6,handletextpad=0.5,labelspacing=0.3,borderaxespad=0.3)

# ==================================================================================================
# C and D (same row structure: the seven HS-evaluated polymers)
# ==================================================================================================
def style_cd(ax,xlabel,show_labels):
    for i in range(0,CD_N,2):
        ax.axhspan(i-0.5,i+0.5,color=BAND,lw=0,zorder=0)
    ax.set_ylim(CD_N-0.5,-0.5)
    ax.set_yticks(range(CD_N)); ax.set_yticklabels([LABEL[p] for p in HS_ORDER] if show_labels else [],fontsize=10.5)
    ax.tick_params(axis='y',length=0,pad=6); ax.tick_params(axis='x',length=3.5,labelsize=10,pad=3)
    ax.set_xlabel(xlabel,fontsize=10.5,labelpad=5)
    ax.grid(axis='x',color=GRID,lw=0.7,zorder=0); ax.set_axisbelow(True)
    for s in ('top','left','right'):
        ax.spines[s].set_visible(False)

# ---- C. HS features: nested (not stacked) -------------------------------------------------------
feat={p:[int(C.loc[p,'candidate_HS']),int(C.loc[p,'supported_HS']),int(C.loc[p,'formula_supported_HS'])] for p in HS_ORDER}
axC.set_xlim(0,max(max(v) for v in feat.values())*1.45)
style_cd(axC,'CF-prioritized features in homologous series',True)
offC=axC.get_xlim()[1]*0.018
for i,p in enumerate(HS_ORDER):
    vals=feat[p]
    for v,h,col,z in zip(vals,[0.74,0.50,0.26],[PALE_ORANGE,ORANGE,DARK_ORANGE],[2,3,4]):
        if v>0:
            axC.barh(i,v,height=h,color=col,edgecolor='none',zorder=z)
    axC.text(max(vals)+offC,i,f'{vals[0]:,} / {vals[1]:,} / {vals[2]:,}',ha='left',va='center',fontsize=9.5)

# ---- D. Tier 1A/1B: matched / unmatched across the two workflows (additive) --------------------
D_KEYS=('matched_A','matched_B','only_A','only_B')
D_LABELS={'matched_A':'Matched Tier 1A','matched_B':'Matched Tier 1B','only_A':'Tier 1A only','only_B':'Tier 1B only'}
max_total=max(D_COUNTS[p]['total'] for p in HS_ORDER)
axD.set_xlim(0,max(max_total*1.30,1))
style_cd(axD,'Tier 1A/1B candidates (number)',False)
for i,p in enumerate(HS_ORDER):
    c=D_COUNTS[p]
    if c['total']==0:
        axD.text(axD.get_xlim()[1]*0.012,i,'no Tier 1A/1B',ha='left',va='center',fontsize=9.3,style='italic')
        continue
    left=0
    for key in D_KEYS:
        val=c[key]
        if val<=0:
            continue
        axD.barh(i,val,left=left,height=0.66,color=D_COLORS[key],edgecolor='white',lw=0.6,zorder=3)
        if val/axD.get_xlim()[1]*D_AX_W>=text_width_in([str(val)],9.0,'bold')+0.05:
            axD.text(left+val/2,i,str(val),ha='center',va='center',fontsize=9.0,fontweight='bold',
                     color='white' if key.startswith('matched') else INK,zorder=4)
        left+=val
    matched=c['matched_A']+c['matched_B']
    axD.text(left+axD.get_xlim()[1]*0.015,i,f'{matched}/{left}',ha='left',va='center',fontsize=9.5,
             fontweight='bold' if p=='PA6' else 'normal')
if tpu_tier:
    axD.text(axD.get_xlim()[1]*0.995,CD_N-1,f'TPU: {tpu_tier} Tier 1A/1B features; HS not evaluated',ha='right',va='center',
             fontsize=8.8,style='italic')

# ---- legends and one-line keys (each in its own band, clear of the titles) ----------------------
for axL in (axLegC,axLegD):
    axL.axis('off'); axL.set_xlim(0,1); axL.set_ylim(0,1)
axLegC.legend(handles=[Patch(facecolor=PALE_ORANGE,label='Candidate'),Patch(facecolor=ORANGE,label='Supported'),
                       Patch(facecolor=DARK_ORANGE,label='Formula-supported')],
              loc='upper left',bbox_to_anchor=(0.0,1.0),ncol=3,frameon=False,fontsize=9.8,handlelength=1.4,
              columnspacing=1.8,borderaxespad=0.0)
axLegC.text(0.0,0.04,'Nested subsets (not additive); numbers: candidate / supported / formula-supported',
            ha='left',va='bottom',fontsize=8.8)
axLegD.legend(handles=[Patch(facecolor=D_COLORS[k],label=D_LABELS[k]) for k in D_KEYS],
              loc='upper left',bbox_to_anchor=(0.0,1.0),ncol=2,frameon=False,fontsize=9.8,handlelength=1.4,
              columnspacing=1.8,labelspacing=0.3,borderaxespad=0.0)
axLegD.text(0.0,0.04,'Numbers at the bar ends: matched / total Tier 1A/1B',ha='left',va='bottom',fontsize=8.8)

# ==================================================================================================
# CHECK, SAVE, EXPORT
# ==================================================================================================
check_panels(fig)
base=OUT/'Figure5_V8_POLISHED_FOUR_PANEL'
for ext in ['png','pdf','svg','tiff']:
    kw={'dpi':DPI,'facecolor':'white','bbox_inches':'tight','pad_inches':0.1}
    if ext=='tiff': kw['pil_kwargs']={'compression':'tiff_lzw'}
    fig.savefig(str(base)+'.'+ext,**kw)
report_fonts(fig)
plt.show()

plot=C.reset_index().rename(columns={'index':'polymer'})
for col in ['n_candidate_series','n_supported_series','n_formula_supported_series']:
    plot[col]=plot.polymer.map(H[col])
plot['supported_HS_no_formula_support']=plot.supported_HS-plot.formula_supported_HS
plot['candidate_HS_not_supported']=plot.candidate_HS-plot.supported_HS
keep=[c for c in ['polymer','tier1A','tier1B','tier1_total','clhs_total','overlap_all_matched','tier1_only','clhs_only'] if c in S.columns or c=='polymer']
plot=plot.merge(S.reset_index()[keep],on='polymer',how='left',validate='one_to_one')
plot['overlap_tier1A']=plot.polymer.map({p:D_COUNTS[p]['matched_A'] for p in ORDER})
plot['overlap_tier1B']=plot.polymer.map({p:D_COUNTS[p]['matched_B'] for p in ORDER})
plot.to_csv(OUT/'Figure5_ALL_PANEL_COUNTS.csv',index=False)
X.to_csv(OUT/'Figure5_PANEL_D_MATCHED_FEATURES.csv',index=False)
pd.DataFrame([{'row':'HS-evaluated (7)',**sum_row}]).to_csv(OUT/'Figure5_PANEL_B_SUMMARY_ROW.csv',index=False)
pd.DataFrame([{'polymer':p,**D_COUNTS[p]} for p in ORDER]).to_csv(OUT/'Figure5_PANEL_D_TIER_COUNTS_ALL_POLYMERS.csv',index=False)

caption_notes=('Panel C: candidate / supported / formula-supported HS features are nested subsets, not additive.\n'
               'Panel D: Tier 1A/1B matched and unmatched features are additive; bar-end labels give matched / total; matches are putative feature '
               'correspondences between workflows, not structural confirmation. '
               f'Tier 1A/1B features of the TPU polymers ({tpu_tier}) are not shown because HS was not evaluated for them.\n'
               'HS indicates polymer-repeat mass relationships. Formula-supported HS is a subset of supported HS; it is a '
               'series-level classification and does not imply every member has a formula.\n'
               'SIRIUS chlorine formulas are putative (strictly matched SIRIUS annotations), not experimental chlorine '
               'confirmation. HS association and chlorine-formula annotation do not establish polymer origin.\n'
               'TPU polymers: HS not evaluated (shown as not evaluated, never as zero).\n')
(OUT/'Figure5_caption_notes.txt').write_text(caption_notes,encoding='utf-8')
print('\nSaved four-panel figure (PNG, PDF, SVG, TIFF), audit CSVs, panel counts and caption notes to:',OUT)
print('\nFigure panel counts:')
cols=['polymer','CF_prioritized','SIRIUS_Cl_formula','candidate_HS','supported_HS','formula_supported_HS',
      'SIRIUS_Cl_and_supported_HS','n_candidate_series','n_supported_series','n_formula_supported_series']
print(plot[cols].to_string(index=False))
print('\nCaption notes saved separately:\n'+caption_notes)