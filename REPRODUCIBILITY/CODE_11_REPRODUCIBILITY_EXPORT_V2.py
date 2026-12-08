"""
CODE 11 | Polymer chlorination and spectral toxicity reproducibility export.
Run in Colab: %run /content/CODE_11_REPRODUCIBILITY_EXPORT_V2.py
Also supports pasting the complete source into a Colab notebook cell.
Read-only source collection. No training, prediction, download or Git push.
The full ZIP is private; the code-review ZIP is a candidate repository only.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import zipfile
from importlib import metadata

# The entire study tree is preserved, including older run versions.
DEFAULT_STUDY = "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY"
DEV = "TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT"
POLYMERS = {
    "TPU_Ester": "ESTER_2_quant.csv",
    "TPU_Ether": "Ether_2_quant_v2.csv",
    "TPU_Hard": "Hard_quant_v2.csv",
    "PET": "PET_2_quant_V2.csv", "PCL": "PCL_2_quant_v2.csv",
    "PA6": "PA6_2_quantv2.csv", "PS": "PS_2_quant_V2.csv",
    "PE": "PE_2_quant_V2.csv", "PP": "PP_2_quant_V2.csv",
    "PVC": "PVC_2_quant_v2.csv",
}
EXPECTED = {
    "MS2Tox experimental toxicity": DEV+"/01_EXPERIMENTAL_TOXICITY_DATA/MS2Tox",
    "MLinvitroTox experimental toxicity": DEV+"/01_EXPERIMENTAL_TOXICITY_DATA/MLinvitroTox",
    "MS2Tox recovered spectra": DEV+"/02_MASSBANK_SPECTRA/MS2Tox",
    "MLinvitroTox recovered spectra": DEV+"/02_MASSBANK_SPECTRA/MLinvitroTox",
    "Shared experimental spectra": DEV+"/02_MASSBANK_SPECTRA/SHARED_BULK_LIBRARY",
    "MS2Tox paired datasets": DEV+"/06_SPECTRAL_VALIDATION/MS2Tox",
    "MLinvitroTox paired datasets": DEV+"/06_SPECTRAL_VALIDATION/MLinvitroTox",
    "Code 5 configuration": DEV+"/00_DATA_INVENTORY/LATEST_CODE_05_CONFIGURATION.json",
    "Code 6 configuration": DEV+"/00_DATA_INVENTORY/LATEST_CODE_06_CONFIGURATION.json",
    "Code 6 spectral matrices": DEV+"/03_SPECTRAL_FEATURES/20261203_013051",
    "Code 7 final models": DEV+"/04_LIGHTGBM_MODEL_DEVELOPMENT/LIGHTGBM_TOXICITY_MODELS_V5_COLAB_STANDARD_RAM/FINAL_MODELS",
    "Code 7 tuning": DEV+"/04_LIGHTGBM_MODEL_DEVELOPMENT/LIGHTGBM_TOXICITY_MODELS_V5_COLAB_STANDARD_RAM/HYPERPARAMETER_TUNING",
    "Code 7 metrics": DEV+"/04_LIGHTGBM_MODEL_DEVELOPMENT/LIGHTGBM_TOXICITY_MODELS_V5_COLAB_STANDARD_RAM/METRICS",
    "Code 8 polymer predictions": DEV+"/05_POLYMER_TOXICITY_PREDICTIONS/CODE_08_V1",
    "Code 9 verified linkage": DEV+"/06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V2_CORRECTED",
    "Code 9B overall figures": DEV+"/06_GLOBAL_TOXICITY_ANALYSIS/CODE_09B_OVERALL_COMPARISON",
    "Code 10 response analysis": DEV+"/07_RESPONSE_TOXICITY_ANALYSIS/CODE_10_V1",
    "Code 10B manuscript figure": DEV+"/07_RESPONSE_TOXICITY_ANALYSIS/CODE_10B_COMBINED_FIGURE_VERIFIED",
    "Original feature response": "RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv",
    "Original polymer MGF root": "TOXICITY_STUDY/01_INPUT_DATA/MSMS_SPECTRA",
    "Cleaned polymer inputs": "CLEANED_INPUTS",
    "Original source repository snapshot (if saved here)": DEV+"/11_ORIGINAL_REPOSITORIES",
}
# Explicitly add additional data/code paths from elsewhere in Drive, if required.
# Repeat --extra /absolute/path on the command line, or edit this list.
EXTRA_PATHS = []
# Known temporary reference archive from Code 3A; may no longer exist.
OPTIONAL_RUNTIME = [Path("/content/MASSBANK_CODE_03A/MassBank-data-2026.11.zip")]
CODE_EXT = {".py", ".ipynb", ".r", ".rmd", ".qmd", ".sh", ".m", ".jl", ".sql"}
IGNORE_NAMES = {".git", "__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".mypy_cache", ".venv", "venv", "node_modules", ".DS_Store", "Thumbs.db"}
# Do not export known credentials. No automated filter can guarantee absence of secrets.
SECRET_NAMES = {".env", ".netrc", "credentials.json", "token.json", "id_rsa", "id_ed25519"}
SECRET_EXT = {".pem", ".key", ".p12", ".pfx"}
CHUNK = 4*1024*1024
GIT_LIMIT = 95_000_000  # conservative size threshold, bytes
def utc():
    return datetime.now(timezone.utc).isoformat()
def excluded(p):
    name = p.name
    return (name in IGNORE_NAMES or name.lower() in SECRET_NAMES
            or name.lower().startswith(".env.") or p.suffix.lower() in SECRET_EXT
            or p.is_symlink() or name.endswith(".partial"))
def csv_bytes(rows, fields):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
    return f.getvalue().encode("utf-8")
def add_file(z, file, name):
    stat = file.stat()
    h = hashlib.sha256(); size = 0
    # ZIP64 + streaming: no large matrix or archive is loaded into RAM.
    info = zipfile.ZipInfo.from_file(file, name)
    info.compress_type = zipfile.ZIP_STORED if file.suffix.lower() in {".zip",".gz",".npz",".parquet",".png",".jpg",".7z",".bz2",".xz",".pdf",".xlsx",".pptx"} else zipfile.ZIP_DEFLATED
    with file.open("rb") as src, z.open(info, "w", force_zip64=True) as dst:
        while True:
            b = src.read(CHUNK)
            if not b: break
            h.update(b); size += len(b); dst.write(b)
    after = file.stat()
    if size != stat.st_size or after.st_size != stat.st_size or after.st_mtime_ns != stat.st_mtime_ns:
        raise RuntimeError(f"File changed during export: {file}. Stop other jobs and rerun.")
    return {"archive_path":name,"bytes":size,"sha256":h.hexdigest()}
def add_bytes(z, name, data):
    z.writestr(name, data)
    return {"archive_path":name,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
def verify(zpath, manifest):
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        if len(names) != len(set(names)): raise RuntimeError("Duplicate ZIP entries")
        for i, row in enumerate(manifest,1):
            h=hashlib.sha256(); n=0
            with z.open(row["archive_path"]) as f:
                for b in iter(lambda:f.read(CHUNK),b""):
                    h.update(b); n+=len(b)
            if n!=row["bytes"] or h.hexdigest()!=row["sha256"]:
                raise RuntimeError("Archive verification failed: "+row["archive_path"])
            if i%500==0: print(f"  Verified {i:,}/{len(manifest):,} files",flush=True)
        # Reading each member to EOF also verifies its CRC. Verify the
        # manifest member itself, without rereading all the large data.
        for name in set(names)-{r["archive_path"] for r in manifest}:
            with z.open(name) as f:
                for _ in iter(lambda:f.read(CHUNK),b""): pass
def matches_code(p):
    return p.suffix.lower() in CODE_EXT
def first_party_candidate(name):
    lower=name.lower()
    return not any(x in lower for x in ("original_repositor","massbank","/ms2tox/","/mlinvitrotox/","/vendor/","/third_party/"))
def collect(root, prefix, entries, skipped, seen):
    if not root.exists():
        skipped.append({"path":str(root),"reason":"not_found"}); return
    def add(p,n):
        if excluded(p):
            skipped.append({"path":str(p),"reason":"excluded_cache_credential_symlink_or_partial"}); return
        k=str(p.resolve())
        if k in seen: return
        seen.add(k)
        if not p.is_file(): return
        entries.append((p,n))
    if root.is_file(): add(root,prefix+"/"+root.name); return
    def walk_error(err): raise err
    for d, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        d=Path(d)
        for child in list(dirs):
            if excluded(d/child):
                skipped.append({"path":str(d/child),"reason":"excluded_directory"})
                dirs.remove(child)
        for f in sorted(files):
            p=d/f
            add(p,prefix+"/"+p.relative_to(root).as_posix())
        dirs.sort()
def exporter_source():
    """Recover this script from a file or the current notebook cell."""
    filename = globals().get("__file__")
    if filename:
        try:
            source = Path(filename).read_bytes()
            if b"RECOVERED_CODE_ZIP = (" in source and b"CODE 11 | Polymer chlorination" in source:
                return source
        except OSError:
            pass
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None:
            for cell in reversed(shell.history_manager.input_hist_raw):
                if "RECOVERED_CODE_ZIP = (" in cell and "CODE 11 | Polymer chlorination" in cell:
                    return cell.encode("utf-8")
    except (ImportError, AttributeError, TypeError):
        pass
    return None

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("--study",default=DEFAULT_STUDY)
    ap.add_argument("--output",default=None,help="Output parent, outside study directory")
    ap.add_argument("--extra",action="append",default=[])
    ap.add_argument("--inventory-only",action="store_true",help="Write inventory, no ZIP")
    # Jupyter/Colab passes -f <kernel.json> when code is pasted into a cell.
    # Recognize only that known argument; retain strict parsing for other flags.
    ap.add_argument("-f", "--f", dest="_kernel_file", default=None,
                    help=argparse.SUPPRESS)
    args=ap.parse_args(argv)
    study=Path(args.study)
    if str(study).startswith("/content/drive/"):
        try:
            from google.colab import drive
            drive.mount("/content/drive",force_remount=False)
        except ImportError: pass
    study=study.resolve()
    if not (study/DEV).is_dir(): raise FileNotFoundError(f"Missing development root: {study/DEV}")
    outbase=Path(args.output).resolve() if args.output else study.parent/"POLYMER_CHLORINATION_REPRODUCIBILITY_EXPORTS"
    if outbase==study or study in outbase.parents:
        raise ValueError("Output must be outside source study tree.")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out=outbase/stamp; out.mkdir(parents=True,exist_ok=False)
    print("="*80+"\nCODE 11 | COMPLETE REPRODUCIBILITY EXPORT\n"+"="*80)
    print("Study:",study,"\nOutput:",out)
    entries=[]; skipped=[]; seen=set()
    collect(study,"NEW PLASTIC STUDY",entries,skipped,seen)
    # Notebook files at the parent level may not be attributable by filename.
    # List them for review; copy only clearly associated names and explicit extras.
    pat=re.compile(r"polymer|plastic|chlorin|hydrolysis|ms2tox|mlinvitrotox|spectral.tox|toxicity", re.I)
    notebook_review=[]
    for p in sorted(study.parent.iterdir()):
        if p.is_file() and matches_code(p):
            selected=bool(pat.search(p.name))
            # Recover generically named notebooks that explicitly reference
            # this project's paths or source model datasets. Read only text.
            if not selected and p.stat().st_size <= 50_000_000:
                try:
                    raw=p.read_text(encoding="utf-8",errors="replace").lower()
                    selected=any(t in raw for t in (
                        "new plastic study","spectral_toxicity_model_development",
                        "polymer_toxicity","ms2tox","mlinvitrotox"))
                except OSError:
                    pass
            notebook_review.append({"filename":p.name,"auto_included":selected})
            if selected: collect(p,"EXTERNAL_NOTEBOOKS",entries,skipped,seen)
    for i,p in enumerate([*map(Path,EXTRA_PATHS),*map(Path,args.extra),*OPTIONAL_RUNTIME]):
        p=p.expanduser().resolve()
        if p.is_dir() and (p==outbase or p in outbase.parents):
            raise ValueError(f"Extra path would contain output directory: {p}")
        if p.exists(): collect(p,f"EXTRA_INPUTS/{i:02d}_{p.name}",entries,skipped,seen)
        else: skipped.append({"path":str(p),"reason":"optional_or_extra_missing"})
    entries.sort(key=lambda x:x[1])
    if len({n for _,n in entries})!=len(entries): raise RuntimeError("Archive path collision")
    inv=[{"archive_path":n,"bytes":p.stat().st_size} for p,n in entries]
    checks=[]
    for label, rel in EXPECTED.items():
        n="NEW PLASTIC STUDY/"+rel
        count=sum(r["archive_path"]==n or r["archive_path"].startswith(n+"/") for r in inv)
        checks.append({"item":label,"path":rel,"file_count":count,"status":"PRESENT" if count else "MISSING_OR_EMPTY"})
    for polymer, f in POLYMERS.items():
        for label,rel in [("raw quant",f),("cleaned quant","CLEANED_INPUTS/"+f),("MGF","TOXICITY_STUDY/01_INPUT_DATA/MSMS_SPECTRA/"+polymer)]:
            n="NEW PLASTIC STUDY/"+rel
            count=sum((r["archive_path"]==n or r["archive_path"].startswith(n+"/")) and (label!="MGF" or r["archive_path"].lower().endswith(".mgf")) for r in inv)
            checks.append({"item":polymer+" "+label,"path":rel,"file_count":count,"status":"PRESENT" if count else "MISSING_OR_EMPTY"})
    (out/"SOURCE_INVENTORY.csv").write_bytes(csv_bytes(inv,["archive_path","bytes"]))
    (out/"REQUIRED_INPUT_AUDIT.csv").write_bytes(csv_bytes(checks,["item","path","file_count","status"]))
    (out/"EXCLUDED_OR_MISSING_PATHS.csv").write_bytes(csv_bytes(skipped,["path","reason"]))
    (out/"OTHER_NOTEBOOKS_REVIEW.csv").write_bytes(csv_bytes(notebook_review,["filename","auto_included"]))
    total=sum(r["bytes"] for r in inv)
    print(f"Source files: {len(entries):,}; uncompressed bytes: {total:,}")
    for r in checks:
        print(f"{r['status']:17} {r['item']} ({r['file_count']:,})")
    if args.inventory_only:
        print("Inventory-only export:",out); return
    # Conservative capacity estimate. Drive mount may not expose accurate quota.
    free=shutil.disk_usage(out).free
    if free < total + 32*1024*1024:
        raise RuntimeError(f"Reported free space {free:,} bytes below conservative estimate {total:,}. Inventory saved at {out}.")
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(RECOVERED_CODE_ZIP))) as rz:
        recovered={n:rz.read(n) for n in rz.namelist()}
    source = exporter_source()
    if source is not None:
        recovered["CODE_11_REPRODUCIBILITY_EXPORT_V2.py"] = source
    else:
        print("WARNING: Could not recover the exporter source from notebook history. "
              "Keep the downloaded Code 11 V2 file alongside the archives.", flush=True)
    env={"python":sys.version,"platform":platform.platform(),"captured_utc":utc(),
         "note":"Export runtime only; not a reconstruction of original training environment.",
         "packages":{d.metadata["Name"]:d.version for d in metadata.distributions() if d.metadata.get("Name")}}
    env_bytes=json.dumps(env,indent=2,sort_keys=True).encode()
    readme="""# Polymer chlorination and spectral toxicity study
Private reproducibility snapshot. The NEW PLASTIC STUDY directory preserves
original relative paths; scripts may contain absolute Colab paths. Restore the
original tree at the expected path or explicitly adapt configurations on a copy.
The final workflow uses Code 5 (20261203_004655), Code 6 (20261203_013051),
LightGBM Code 7 V5 (60 randomized trials/endpoint), Code 8 V1, Code 9 V2
corrected, Code 9B, Code 10 V1 and verified Code 10B.
The complete archive also preserves earlier runs, not just manuscript results.
Recovered scripts are verbatim chat attachments (Code 6 copied from pasted
Python); earlier acquisition scripts must be recovered from original notebooks
if they are absent from this snapshot. No script is executed by the exporter.
The 415 trained endpoints and 112 retained models are reported study results;
check archived manifests to confirm them. Predictions are descriptive hazard
indicators, not measured mixture toxicity. Do not distribute third-party files
until licenses, provenance and permissions have been reviewed.
"""
    private=out/"POLYMER_CHLORINATION_FULL_PRIVATE_ARCHIVE.zip"
    candidate=out/"GITHUB_CODE_REVIEW.zip"
    ptmp=private.with_suffix(".zip.partial")
    ctmp=candidate.with_suffix(".zip.partial")
    manifest=[]; code_manifest=[]; withheld=[]
    fields=["archive_path","bytes","sha256"]
    with zipfile.ZipFile(ptmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z, zipfile.ZipFile(ctmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as g:
        for i,(p,n) in enumerate(entries,1):
            row=add_file(z,p,n); manifest.append(row)
            if matches_code(p) and first_party_candidate(n) and row["bytes"]<GIT_LIMIT:
                crow=add_file(g,p,"code/drive_snapshot/"+n)
                if crow["sha256"]!=row["sha256"]: raise RuntimeError("Source changed between archival copies: "+str(p))
                code_manifest.append(crow)
            else:
                withheld.append({"archive_path":n,"bytes":row["bytes"],"reason":"large_file" if row["bytes"]>=GIT_LIMIT else "data_or_third_party_or_noncode"})
            if i%250==0 or i==len(entries): print(f"Archived {i:,}/{len(entries):,} source files",flush=True)
        for n,data in sorted(recovered.items()):
            manifest.append(add_bytes(z,"RECOVERED_CHAT_CODES/"+n,data))
            code_manifest.append(add_bytes(g,"code/recovered_chat/"+n,data))
        generated={"README.md":readme.encode(),"MANIFESTS/EXPORT_ENVIRONMENT.json":env_bytes}
        for n in ("SOURCE_INVENTORY.csv","REQUIRED_INPUT_AUDIT.csv","EXCLUDED_OR_MISSING_PATHS.csv","OTHER_NOTEBOOKS_REVIEW.csv"):
            generated["MANIFESTS/"+n]=(out/n).read_bytes()
        for n,data in generated.items(): manifest.append(add_bytes(z,n,data))
        code_manifest.append(add_bytes(g,"README.md",(readme+"\n# Repository review\nThis ZIP is a code-only starting point, NOT cleared for publication. Review every notebook and script for credentials, private paths and third-party code. Add approved data and model artifacts separately, with licenses and citations. No automatic Git commit or push has occurred.\n").encode()))
        code_manifest.append(add_bytes(g,".gitignore",b"__pycache__/\n.ipynb_checkpoints/\n.env\n.env.*\n*.pem\n*.key\n*.zip\n*.joblib\n*.pkl\n*.npz\n*.parquet\n"))
        code_manifest.append(add_bytes(g,"DATA_AVAILABILITY.md",b"# Data availability\nMS2Tox, MLinvitroTox, EPA assay data and MassBank: record original citations, versions, licenses and source URLs before public release. Add a DOI or repository link for approved polymer data, model inputs and trained models. No redistribution permission is assumed.\n"))
        code_manifest.append(add_bytes(g,"manifests/DATA_AND_MODEL_INVENTORY.csv",csv_bytes(withheld,["archive_path","bytes","reason"])))
        code_manifest.append(add_bytes(g,"manifests/REQUIRED_INPUT_AUDIT.csv",generated["MANIFESTS/REQUIRED_INPUT_AUDIT.csv"]))
        code_manifest.append(add_bytes(g,"manifests/EXPORT_ENVIRONMENT.json",env_bytes))
        z.writestr("MANIFESTS/SHA256_MANIFEST.csv",csv_bytes(manifest,fields))
        g.writestr("manifests/SHA256_MANIFEST.csv",csv_bytes(code_manifest,fields))
    print("Verifying private archive against SHA256 manifest...")
    verify(ptmp,manifest)
    print("Verifying code-review archive...")
    verify(ctmp,code_manifest)
    ptmp.rename(private); ctmp.rename(candidate)
    (out/"SHA256_MANIFEST.csv").write_bytes(csv_bytes(manifest,fields))
    (out/"GITHUB_CODE_SHA256_MANIFEST.csv").write_bytes(csv_bytes(code_manifest,fields))
    (out/"GITHUB_WITHHELD_FILES.csv").write_bytes(csv_bytes(withheld,["archive_path","bytes","reason"]))
    missing=[r["item"] for r in checks if r["status"]!="PRESENT"]
    report={"status":"VERIFIED_WITH_AUDIT_GAPS" if missing else "VERIFIED_EXPECTED_PATHS_PRESENT",
            "private_archive":str(private),"code_review_archive":str(candidate),
            "source_files":len(entries),"source_bytes":total,"private_archive_bytes":private.stat().st_size,
            "recovered_chat_files_including_exporter":len(recovered),
            "exporter_source_archived":source is not None,
            "code_review_entries":len(code_manifest),"missing_or_empty_expected_items":missing,
            "archived_files_sha256_verified":True,"github_publication_performed":False,
            "training_performed":False,"original_files_modified":False,
            "caveat":"Presence checks are not scientific validation. Unsaved notebooks and vanished temporary runtime files cannot be recovered."}
    (out/"EXPORT_SUMMARY.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print("CODE 11 COMPLETE. No files uploaded to GitHub.")

# RECOVERED_CODE_ZIP is an embedded ZIP of original saved chat code attachments.
RECOVERED_CODE_ZIP = (
    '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'
    'qaEBAAAA'
)

if __name__ == "__main__":
    main()
