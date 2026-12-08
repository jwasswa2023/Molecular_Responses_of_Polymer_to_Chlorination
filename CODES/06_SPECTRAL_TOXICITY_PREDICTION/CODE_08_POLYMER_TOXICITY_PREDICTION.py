# CODE 8 - Polymer MS/MS toxicity prediction, standard RAM Colab
# Original Code 6 feature functions reproduced verbatim below.
from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount('/content/drive')
import os, json, hashlib, gc, re
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy
import joblib
import lightgbm
import pyarrow as pa
import pyarrow.parquet as pq

MIN_FRAGMENT_MZ = 0.0

MAX_FRAGMENT_MZ = 1500.0

MIN_LOSS_MZ = 0.0

MAX_LOSS_MZ = 1500.0

FRAGMENT_BIN_WIDTH = 1.0

LOSS_BIN_WIDTH = 1.0

MIN_RELATIVE_INTENSITY = 0.0

MIN_VALID_PEAKS = 5

MIN_NEUTRAL_LOSS = 0.01

SQRT_INTENSITY_TRANSFORMATION = True

N_FRAGMENT_BINS = int(
    np.ceil(
        (MAX_FRAGMENT_MZ - MIN_FRAGMENT_MZ)
        / FRAGMENT_BIN_WIDTH
    )
)

N_LOSS_BINS = int(
    np.ceil(
        (MAX_LOSS_MZ - MIN_LOSS_MZ)
        / LOSS_BIN_WIDTH
    )
)

def safe_divide(a, b):

    if not np.isfinite(b) or b == 0:
        return 0.0

    return float(a / b)

def preprocess_spectrum(
    mz_values,
    intensity_values
):

    mz_values = np.asarray(
        mz_values,
        dtype=np.float64
    )

    intensity_values = np.asarray(
        intensity_values,
        dtype=np.float64
    )

    assert len(mz_values) == len(intensity_values)

    n_original = len(mz_values)

    valid = (

        np.isfinite(mz_values)

        & np.isfinite(intensity_values)

        & (mz_values > 0)

        & (intensity_values > 0)
    )

    mz_values = mz_values[valid]

    intensity_values = intensity_values[valid]

    n_invalid = n_original - len(mz_values)

    if len(mz_values) == 0:

        return (

            mz_values,

            intensity_values,

            intensity_values,

            {
                "n_original_peaks": n_original,
                "n_invalid_peaks": n_invalid,
                "n_retained_peaks": 0,
                "n_low_intensity_removed": 0
            }
        )

    # Merge exactly duplicated m/z entries.

    unique_mz, inverse = np.unique(

        mz_values,

        return_inverse=True
    )

    summed_intensity = np.bincount(

        inverse,

        weights=intensity_values
    )

    mz_values = unique_mz

    intensity_values = summed_intensity

    # Base-peak normalization.

    normalized = (
        intensity_values
        / intensity_values.max()
    )

    keep = (
        normalized >= MIN_RELATIVE_INTENSITY
    )

    n_low_removed = int((~keep).sum())

    mz_values = mz_values[keep]

    normalized = normalized[keep]

    if SQRT_INTENSITY_TRANSFORMATION:

        transformed = np.sqrt(normalized)

    else:

        transformed = normalized.copy()

    return (

        mz_values,

        normalized,

        transformed,

        {
            "n_original_peaks": n_original,
            "n_invalid_peaks": n_invalid,
            "n_retained_peaks": len(mz_values),
            "n_low_intensity_removed": n_low_removed
        }
    )

def bin_spectrum(
    values,
    intensities,
    minimum,
    maximum,
    bin_width,
    n_bins
):

    values = np.asarray(values)

    intensities = np.asarray(intensities)

    valid = (

        np.isfinite(values)

        & np.isfinite(intensities)

        & (values >= minimum)

        & (values < maximum)

        & (intensities > 0)
    )

    values = values[valid]

    intensities = intensities[valid]

    if len(values) == 0:

        return (

            np.array([], dtype=np.int32),

            np.array([], dtype=np.float32)
        )

    bins = np.floor(

        (values - minimum) / bin_width

    ).astype(np.int32)

    assert np.all(bins >= 0)
    assert np.all(bins < n_bins)

    unique_bins, inverse = np.unique(

        bins,

        return_inverse=True
    )

    binned_intensity = np.zeros(

        len(unique_bins),

        dtype=np.float32
    )

    # Maximum intensity within each bin.

    np.maximum.at(

        binned_intensity,

        inverse,

        intensities.astype(np.float32)
    )

    return unique_bins, binned_intensity

def calculate_neutral_losses(
    mz_values,
    intensities,
    precursor_mz
):

    if (
        not np.isfinite(precursor_mz)
        or precursor_mz <= 0
    ):

        return (

            np.array([], dtype=np.float64),

            np.array([], dtype=np.float64)
        )

    losses = precursor_mz - mz_values

    valid = (

        np.isfinite(losses)

        & (losses >= MIN_NEUTRAL_LOSS)
    )

    return losses[valid], intensities[valid]

DESCRIPTOR_NAMES = [

    "log1p_peak_count",
    "normalized_total_intensity",
    "mean_relative_intensity",
    "median_relative_intensity",
    "SD_relative_intensity",
    "spectral_entropy",
    "normalized_spectral_entropy",
    "effective_peak_count",
    "top1_intensity_fraction",
    "top3_intensity_fraction",
    "top5_intensity_fraction",
    "top10_intensity_fraction",
    "fraction_peaks_above_10pct",
    "fraction_peaks_above_50pct",

    "minimum_fragment_mz",
    "maximum_fragment_mz",
    "mean_fragment_mz",
    "median_fragment_mz",
    "SD_fragment_mz",
    "fragment_mz_range",
    "fragment_mz_Q25",
    "fragment_mz_Q75",
    "intensity_weighted_fragment_mz",
    "intensity_weighted_fragment_mz_SD",
    "base_peak_mz",
    "median_adjacent_peak_spacing",

    "base_peak_to_precursor_ratio",
    "weighted_fragment_to_precursor_ratio",
    "fraction_peaks_above_precursor",
    "intensity_fraction_above_precursor",
    "intensity_fraction_below_half_precursor",
    "intensity_fraction_near_precursor",

    "log1p_neutral_loss_count",
    "minimum_neutral_loss",
    "maximum_neutral_loss",
    "mean_neutral_loss",
    "median_neutral_loss",
    "SD_neutral_loss",
    "neutral_loss_Q25",
    "neutral_loss_Q75",
    "intensity_weighted_neutral_loss",
    "neutral_loss_entropy",
    "fraction_peaks_with_positive_loss",
    "neutral_loss_available"
]

def spectral_descriptors(
    mz_values,
    normalized,
    precursor_mz
):

    mz_values = np.asarray(
        mz_values,
        dtype=np.float64
    )

    normalized = np.asarray(
        normalized,
        dtype=np.float64
    )

    n = len(mz_values)

    if n == 0:

        raise ValueError(
            "Cannot describe an empty spectrum."
        )

    total = normalized.sum()

    probabilities = normalized / total

    sorted_intensity = np.sort(
        probabilities
    )[::-1]

    H = float(
        entropy(probabilities)
    )

    weighted_mean = float(
        np.sum(mz_values * probabilities)
    )

    weighted_sd = float(

        np.sqrt(

            np.sum(

                probabilities

                * (mz_values - weighted_mean) ** 2
            )
        )
    )

    base_peak_mz = float(
        mz_values[np.argmax(normalized)]
    )

    above_precursor = (
        mz_values > precursor_mz
    )

    below_half = (
        mz_values < 0.5 * precursor_mz
    )

    near_precursor = (
        np.abs(mz_values - precursor_mz) <= 1.0
    )

    losses, loss_intensity = (
        calculate_neutral_losses(
            mz_values,
            normalized,
            precursor_mz
        )
    )

    n_losses = len(losses)

    if n_losses:

        loss_probabilities = (
            loss_intensity
            / loss_intensity.sum()
        )

        loss_features = [

            np.log1p(n_losses),

            losses.min(),

            losses.max(),

            losses.mean(),

            np.median(losses),

            losses.std(),

            np.quantile(losses, 0.25),

            np.quantile(losses, 0.75),

            np.sum(losses * loss_probabilities),

            entropy(loss_probabilities),

            n_losses / n,

            1.0
        ]

    else:

        loss_features = [0.0] * 12

    features = [

        np.log1p(n),

        total,

        normalized.mean(),

        np.median(normalized),

        normalized.std(),

        H,

        safe_divide(H, np.log(n)),

        np.exp(H),

        sorted_intensity[:1].sum(),

        sorted_intensity[:3].sum(),

        sorted_intensity[:5].sum(),

        sorted_intensity[:10].sum(),

        np.mean(normalized >= 0.10),

        np.mean(normalized >= 0.50),

        mz_values.min(),

        mz_values.max(),

        mz_values.mean(),

        np.median(mz_values),

        mz_values.std(),

        mz_values.max() - mz_values.min(),

        np.quantile(mz_values, 0.25),

        np.quantile(mz_values, 0.75),

        weighted_mean,

        weighted_sd,

        base_peak_mz,

        (
            np.median(np.diff(mz_values))
            if n > 1 else 0.0
        ),

        safe_divide(
            base_peak_mz,
            precursor_mz
        ),

        safe_divide(
            weighted_mean,
            precursor_mz
        ),

        np.mean(above_precursor),

        probabilities[above_precursor].sum(),

        probabilities[below_half].sum(),

        probabilities[near_precursor].sum()

    ] + loss_features

    features = np.asarray(

        features,

        dtype=np.float32
    )

    assert len(features) == len(DESCRIPTOR_NAMES)

    assert np.isfinite(features).all()

    return features

class SparseMatrixBuilder:

    def __init__(self, n_columns):

        self.n_columns = n_columns

        self.indices = []

        self.values = []

        self.indptr = [0]

    def append(self, indices, values):

        indices = np.asarray(

            indices,

            dtype=np.int32
        )

        values = np.asarray(

            values,

            dtype=np.float32
        )

        assert len(indices) == len(values)

        self.indices.extend(
            indices.tolist()
        )

        self.values.extend(
            values.tolist()
        )

        self.indptr.append(
            len(self.indices)
        )

    def build(self):

        matrix = sp.csr_matrix(

            (

                np.asarray(
                    self.values,
                    dtype=np.float32
                ),

                np.asarray(
                    self.indices,
                    dtype=np.int32
                ),

                np.asarray(
                    self.indptr,
                    dtype=np.int64
                )
            ),

            shape=(

                len(self.indptr) - 1,

                self.n_columns
            )
        )

        matrix.sort_indices()

        matrix.eliminate_zeros()

        return matrix

PRECURSOR_NAMES = [

    "precursor_mz",

    "ion_mode_positive",

    "ion_mode_negative"
]

FRAGMENT_INTENSITY_NAMES = [

    f"fragment_intensity_{i:04d}"

    for i in range(N_FRAGMENT_BINS)
]

LOSS_INTENSITY_NAMES = [

    f"neutral_loss_intensity_{i:04d}"

    for i in range(N_LOSS_BINS)
]

COMBINED_NAMES = (

    PRECURSOR_NAMES

    + FRAGMENT_INTENSITY_NAMES

    + LOSS_INTENSITY_NAMES

    + DESCRIPTOR_NAMES
)

# Configuration: positive ESI confirmed by investigator.
TOX = Path('/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY/TOXICITY_STUDY')
ROOT = TOX / 'SPECTRAL_TOXICITY_MODEL_DEVELOPMENT'
INV = ROOT / '00_DATA_INVENTORY'
RUN = 'LIGHTGBM_TOXICITY_MODELS_V5_COLAB_STANDARD_RAM'
OUT = ROOT / '05_POLYMER_TOXICITY_PREDICTIONS' / 'CODE_08_V1'
for d in ['SPECTRAL_FEATURES','REGRESSION_PREDICTIONS','CLASSIFICATION_PREDICTIONS','POLYMER_SPECIFIC_RESULTS','APPLICABILITY_DIAGNOSTICS','QUALITY_CONTROL','SUMMARY']:
    (OUT/d).mkdir(parents=True,exist_ok=True)

def require(condition, message):
    if not condition: raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def readjson(p): return json.loads(Path(p).read_text())
def writejson(p,obj):
    p=Path(p); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(p)

cfg=readjson(INV/'LATEST_CODE_06_CONFIGURATION.json')
require(cfg['run_id']=='20261203_013051','Unexpected Code 6 run')
fm=pd.read_csv(cfg['feature_manifest'])
r=fm.loc[fm.representation_id=='F6_COMBINED'].iloc[0]
require(sha(r.matrix_file)==r.SHA256,'Training matrix checksum mismatch')
require(pd.read_csv(r.feature_names_file).feature_name.tolist()==COMBINED_NAMES,'Feature ordering mismatch')
require(len(COMBINED_NAMES)==3047,'Incorrect dimension')

# Build one sparse row using the original Code 6 functions.
def encode(mz,intensity,precursor,mode):
    mz,norm,trans,stats=preprocess_spectrum(mz,intensity)
    if len(mz)<MIN_VALID_PEAKS: return None,stats,'INSUFFICIENT_VALID_PEAKS'
    if not np.isfinite(precursor) or precursor<=0: return None,stats,'INVALID_PRECURSOR_MZ'
    if mode not in ('positive','negative'): return None,stats,'UNKNOWN_ION_MODE'
    fi,fv=bin_spectrum(mz,trans,MIN_FRAGMENT_MZ,MAX_FRAGMENT_MZ,FRAGMENT_BIN_WIDTH,N_FRAGMENT_BINS)
    losses,li=calculate_neutral_losses(mz,trans,precursor)
    ni,nv=bin_spectrum(losses,li,MIN_LOSS_MZ,MAX_LOSS_MZ,LOSS_BIN_WIDTH,N_LOSS_BINS)
    desc=spectral_descriptors(mz,norm,precursor)
    a=sp.csr_matrix(np.array([[precursor,float(mode=='positive'),float(mode=='negative')]],dtype=np.float32))
    b=sp.csr_matrix((fv.astype(np.float32),(np.zeros(len(fi),dtype=int),fi)),shape=(1,N_FRAGMENT_BINS))
    c=sp.csr_matrix((nv.astype(np.float32),(np.zeros(len(ni),dtype=int),ni)),shape=(1,N_LOSS_BINS))
    x=sp.hstack([a,b,c,sp.csr_matrix(desc.reshape(1,-1))],format='csr',dtype=np.float32)
    x.eliminate_zeros(); x.sort_indices()
    stats.update(n_fragment_bins=len(fi),n_neutral_loss_bins=len(ni),neutral_loss_available=bool(len(losses)))
    return x,stats,''

# Mandatory numerical replay of raw training spectra, both polarities.
print('Verifying exact Code 6 numerical reproduction')
reg=pd.read_csv(cfg['feature_row_registry'])
old=sp.load_npz(r.matrix_file).tocsr()
cfg5=readjson(INV/'LATEST_CODE_05_CONFIGURATION.json')
with np.load(cfg5['spectral_peak_arrays'],allow_pickle=False) as z:
    mz=z['mz']; intensity=z['intensity']; offsets=z['offsets']; ids=z['spectrum_ids']
    audit=[]
    for mode,g in reg.groupby('ion_mode'):
        for row in g.sample(min(100,len(g)),random_state=42).itertuples(index=False):
            i=int(row.original_peak_array_index); a,b=int(offsets[i]),int(offsets[i+1])
            require(str(ids[i])==str(row.spectrum_id),'Training spectrum ID mismatch')
            x,_,reason=encode(mz[a:b],intensity[a:b],float(row.precursor_mz),mode)
            require(x is not None,reason)
            expected=old[int(row.feature_row)].toarray(); actual=x.toarray()
            ok=np.allclose(expected,actual,rtol=1e-6,atol=1e-6)
            audit.append(dict(spectrum_id=row.spectrum_id,ion_mode=mode,passed=bool(ok),max_absolute_difference=float(np.max(np.abs(expected-actual)))))
    pd.DataFrame(audit).to_csv(OUT/'QUALITY_CONTROL/TRAINING_FEATURE_REPLAY.csv',index=False)
    require(all(a['passed'] for a in audit),'Code 6 numerical replay failed; predictions blocked')
del old,mz,intensity,offsets,ids,reg; gc.collect()

# Strict MGF parser; explicit FEATURE_ID only, no inferred row numbering.
POLYMERS={'TPU_Ester':('ESTER_2.mgf',2814),'TPU_Ether':('Ether_2.mgf',1793),'TPU_Hard':('Hard_2.mgf',1756),'PA6':('PA6_2.mgf',1717),'PCL':('PCL_2.mgf',1702),'PE':('PE_2.mgf',1791),'PET':('PET_2.mgf',1372),'PP':('PP_2.mgf',1601),'PS':('PS_2.mgf',1373),'PVC':('PVC_2.mgf',2171)}
def mgf_records(path):
    meta=None
    with open(path,encoding='utf-8-sig') as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith(('#',';','!')): continue
            if line.upper()=='BEGIN IONS':
                require(meta is None,'Nested MGF block'); meta={}; mz=[]; it=[]
            elif line.upper()=='END IONS':
                require(meta is not None,'Unmatched END IONS'); yield meta,mz,it; meta=None
            elif meta is not None:
                if '=' in line:
                    k,v=line.split('=',1); meta[k.strip().upper()]=v.strip()
                else:
                    fields=line.split()
                    try: mz.append(float(fields[0])); it.append(float(fields[1]))
                    except (ValueError,IndexError):
                        if len(mz)>len(it): mz.pop()
                        raise ValueError(f'Malformed peak in {path}: {line}')
    require(meta is None,'Unclosed MGF block')

rows=[]; matrices=[]; input_hashes={}
for polymer,(filename,expected_count) in POLYMERS.items():
    path=TOX/'01_INPUT_DATA/MSMS_SPECTRA'/polymer/filename
    input_hashes[polymer]=sha(path); seen=set()
    for meta,mz,it in mgf_records(path):
        fid=meta.get('FEATURE_ID','').strip()
        require(bool(fid),f'Missing FEATURE_ID in {path}')
        require(fid not in seen,f'Duplicate feature {polymer}/{fid}'); seen.add(fid)
        charge=meta.get('CHARGE',''); polarity=meta.get('IONMODE',meta.get('ION_MODE',meta.get('POLARITY',''))).lower()
        require(not ('-' in charge or polarity in ('negative','neg','-','negative mode')),f'Polarity conflict {polymer}/{fid}')
        try: precursor=float(meta.get('PEPMASS','').split()[0])
        except (ValueError,IndexError): precursor=float('nan')
        x,stats,reason=encode(mz,it,precursor,'positive')
        index=len(matrices) if x is not None else -1
        if x is not None: matrices.append(x)
        rows.append(dict(polymer=polymer,feature_id=fid,precursor_mz=precursor,ion_mode='positive',feature_row=index,eligible=x is not None,exclusion_reason=reason,**stats))
    require(len(seen)==expected_count,f'{polymer}: expected {expected_count}, found {len(seen)}')
    print(polymer,len(seen),'spectra processed')
meta=pd.DataFrame(rows); eligible=meta[meta.eligible].reset_index(drop=True)
require(len(meta)==18090 and len(eligible)>0,'Unexpected spectrum count')
X=sp.vstack(matrices,format='csr',dtype=np.float32); del matrices; gc.collect()
require(X.shape==(len(eligible),3047) and np.isfinite(X.data).all(),'Invalid polymer matrix')
meta.to_csv(OUT/'QUALITY_CONTROL/ALL_POLYMER_SPECTRAL_METADATA.csv',index=False)
meta[~meta.eligible].to_csv(OUT/'QUALITY_CONTROL/EXCLUDED_SPECTRA.csv',index=False)
sp.save_npz(OUT/'SPECTRAL_FEATURES/POLYMER_F6_FEATURE_MATRIX.npz',X)
pd.DataFrame({'feature_name':COMBINED_NAMES}).to_csv(OUT/'SPECTRAL_FEATURES/FEATURE_NAMES.csv',index=False)

# Apply one verified model at a time; stream long-format outputs.
manifest_path=ROOT/'04_LIGHTGBM_MODEL_DEVELOPMENT'/RUN/'FINAL_MODELS/MANIFEST_RECOMMENDED_MODELS.csv'
manifest=pd.read_csv(manifest_path)
require(len(manifest)==112 and manifest.dataset_id.is_unique,'Expected 112 unique models')
require(manifest.task.value_counts().to_dict()=={'classification':111,'regression':1},'Unexpected task counts')
require(set(manifest.loc[manifest.task=='regression','dataset_id'])=={'REG_fish_flow_LC50'},'Unexpected regression endpoint')
base=eligible[['polymer','feature_id','feature_row','precursor_mz','ion_mode']].copy()
summary=[]; writers={}; temp_paths={}; final_paths={}
for task in ['regression','classification']:
    folder=OUT/('REGRESSION_PREDICTIONS' if task=='regression' else 'CLASSIFICATION_PREDICTIONS')
    final_paths[task]=folder/('ALL_POLYMER_LC50_PREDICTIONS.parquet' if task=='regression' else 'ALL_POLYMER_BIOACTIVITY_PREDICTIONS.parquet')
    temp_paths[task]=final_paths[task].with_suffix('.partial.parquet')
try:
    for j,m in enumerate(manifest.itertuples(index=False),1):
        require(sha(m.model_file)==m.model_SHA256,f'Model checksum mismatch {m.dataset_id}')
        b=joblib.load(m.model_file)
        require(b['dataset_id']==m.dataset_id and b['task']==m.task and b['quality_screening_passed'],'Model identity/screen mismatch')
        require(b['code06_run_id']==cfg['run_id'] and list(b['all_feature_names'])==COMBINED_NAMES,'Model feature provenance mismatch')
        require(b['preprocessing_configuration_SHA256']==sha(cfg['preprocessing_configuration']),'Preprocessing checksum mismatch')
        sel=np.asarray(b['selected_feature_indices'],dtype=int)
        require(len(set(sel))==len(sel) and np.all((sel>=0)&(sel<3047)),'Invalid feature indices')
        require([COMBINED_NAMES[i] for i in sel]==list(b['selected_feature_names']),'Selected feature order mismatch')
        model=b['model']; lo=np.asarray(b['training_feature_min']).ravel(); hi=np.asarray(b['training_feature_max']).ravel()
        require(len(lo)==len(hi)==len(sel),'Training range dimension mismatch')
        for start in range(0,len(base),1024):
            end=min(start+1024,len(base)); xx=X[start:end,sel].tocsr(); d=base.iloc[start:end].copy()
            dense=xx.toarray(); outside=(dense<lo-1e-6)|(dense>hi+1e-6)
            d['fraction_selected_features_outside_training_range']=outside.mean(axis=1)
            pr=b.get('precursor_reference',{}); p=d.precursor_mz.to_numpy()
            d['precursor_outside_training_range']=(p<pr.get('minimum',-np.inf))|(p>pr.get('maximum',np.inf))
            d['precursor_range_available']=bool('minimum' in pr and 'maximum' in pr)
            d['ion_mode_seen_in_training']='positive' in b['training_ion_modes']
            d['dataset_id']=m.dataset_id; d['endpoint_name']=str(m.endpoint_name)
            if m.task=='regression':
                pred=np.asarray(model.predict(xx,num_threads=2),dtype=float)
                d['predicted_log10_LC50_candidate_mmol_L']=pred
                d['prediction_outside_training_target_range']=(pred<b['training_target_min'])|(pred>b['training_target_max'])
                d['target_documentation_verified']=False
            else:
                pos=np.flatnonzero(np.asarray(model.classes_)==1); require(len(pos)==1,'Positive class missing')
                pred=model.predict_proba(xx,num_threads=2)[:,pos[0]]
                threshold=float(b['classification_threshold']); require(0<=threshold<=1,'Invalid threshold')
                require(np.all((pred>=0)&(pred<=1)),'Invalid activity score')
                d['activity_score']=pred; d['predicted_active']=(pred>=threshold).astype('int8'); d['validation_threshold']=threshold
                d['probability_calibrated']=False
            require(np.isfinite(pred).all(),'Nonfinite prediction')
            table=pa.Table.from_pandas(d,preserve_index=False)
            if m.task not in writers: writers[m.task]=pq.ParquetWriter(temp_paths[m.task],table.schema,compression='snappy')
            writers[m.task].write_table(table)
        summary.append(dict(dataset_id=m.dataset_id,task=m.task,n_predictions=len(base),model_SHA256=m.model_SHA256))
        print(f'{j}/112 {m.dataset_id}: {len(base)} predictions')
        del b,model,xx,d,dense,outside,table; gc.collect()
finally:
    for w in writers.values(): w.close()
require(len(summary)==112,'Incomplete prediction run')
for task,p in temp_paths.items():
    expected=len(base)*(111 if task=='classification' else 1)
    require(pq.ParquetFile(p).metadata.num_rows==expected,'Prediction count mismatch')
    p.replace(final_paths[task])
# Export per-polymer results and diagnostic summaries without loading full table.
for task,p in final_paths.items():
    pf=pq.ParquetFile(p); ws={}; diag=[]
    try:
        for batch in pf.iter_batches(batch_size=32768):
            df=batch.to_pandas()
            for polymer,g in df.groupby('polymer',sort=False):
                t=pa.Table.from_pandas(g,preserve_index=False)
                if polymer not in ws: ws[polymer]=pq.ParquetWriter(OUT/'POLYMER_SPECIFIC_RESULTS'/f'{polymer}_{task}.parquet',t.schema,compression='snappy')
                ws[polymer].write_table(t)
            diag.append(df.groupby(['polymer','dataset_id']).agg(n=('feature_id','size'),outside_sum=('fraction_selected_features_outside_training_range','sum'),precursor_outside=('precursor_outside_training_range','sum'),mode_seen=('ion_mode_seen_in_training','sum')).reset_index())
    finally:
        for w in ws.values(): w.close()
    q=pd.concat(diag).groupby(['polymer','dataset_id'],as_index=False).sum(numeric_only=True)
    q['mean_fraction_features_outside_range']=q.outside_sum/q.n
    q.to_csv(OUT/'APPLICABILITY_DIAGNOSTICS'/f'{task}_DOMAIN_SUMMARY.csv',index=False)
coverage=meta.groupby('polymer').eligible.agg(total='size',eligible='sum').reset_index(); coverage['coverage_fraction']=coverage.eligible/coverage.total
coverage.to_csv(OUT/'SUMMARY/POLYMER_PREDICTION_COVERAGE.csv',index=False)
pd.DataFrame(summary).to_csv(OUT/'SUMMARY/MODEL_APPLICATION_MANIFEST.csv',index=False)
report=dict(status='COMPLETE',code06_run_id=cfg['run_id'],code07_run_id=RUN,total_spectra=len(meta),eligible_spectra=len(base),excluded_spectra=len(meta)-len(base),models_applied=112,regression_predictions=len(base),classification_predictions=111*len(base),total_predictions=112*len(base),training_replay_passed=True,positive_ESI_confirmed=True,model_training_performed=False,classification_probabilities_calibrated=False,experimental_documentation_review_pending=True,applicability_is_range_diagnostic_not_validated_domain=True,input_SHA256=input_hashes,model_manifest_SHA256=sha(manifest_path),output_directory=str(OUT),spectral_metadata=str(OUT/'QUALITY_CONTROL/ALL_POLYMER_SPECTRAL_METADATA.csv'),regression_predictions_file=str(final_paths['regression']),classification_predictions_file=str(final_paths['classification']))
writejson(OUT/'SUMMARY/FINAL_CODE_08_SUMMARY.json',report)
writejson(INV/'LATEST_CODE_08_CONFIGURATION.json',report)
print(coverage.to_string(index=False)); print(json.dumps(report,indent=2)); print('CODE 8 COMPLETE - ready for treatment linkage and Code 9')
