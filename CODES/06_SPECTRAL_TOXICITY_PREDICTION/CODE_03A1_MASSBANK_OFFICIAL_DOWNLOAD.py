# CODE 3A-1: Corrected official MassBank bulk download.
# Transcribed from the supplied chat code; formatting compacted.
from pathlib import Path
from google.colab import drive
import requests, hashlib, zipfile, shutil, json, time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib.parse import quote

START = time.time()
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")
DEV_DIR = Path("/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY/TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT")
assert DEV_DIR.exists(), "Study directory not found."
ARCHIVE_DIR = DEV_DIR / "02_MASSBANK_SPECTRA" / "SHARED_BULK_LIBRARY" / "OFFICIAL_RELEASES"
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DIR = Path("/content/MASSBANK_CODE_03A")
LOCAL_DIR.mkdir(parents=True, exist_ok=True)
RECORD_ID = "24082491"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=3, status_forcelist=[429,500,502,503,504], allowed_methods=["GET"])))

def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

print("RETRIEVING OFFICIAL ZENODO RELEASE METADATA")
response = SESSION.get(API_URL, timeout=120)
response.raise_for_status()
record = response.json()
with open(ARCHIVE_DIR / "ZENODO_24082491_METADATA.json", "w") as f:
    json.dump(record, f, indent=2)
for key in ["title","version","doi"]:
    print(key, record["metadata"].get(key))
for item in record["files"]:
    print(item["key"], item.get("size"), item.get("checksum"))
candidates = [item for item in record["files"] if item["key"].lower().endswith(".zip") and "massbank-data" in item["key"].lower()]
assert len(candidates) == 1, "Could not uniquely identify the MassBank archive."
item = candidates[0]
OFFICIAL_KEY = item["key"]
EXPECTED_SIZE = int(item["size"])
algorithm, EXPECTED_MD5 = item["checksum"].split(":", 1)
assert algorithm.lower() == "md5"
DOWNLOAD_URL = item["links"].get("content") or item["links"].get("self") or (f"https://zenodo.org/records/{RECORD_ID}/files/" + quote(OFFICIAL_KEY,safe="") + "?download=1")
ARCHIVE_NAME = Path(OFFICIAL_KEY).name
LOCAL_ARCHIVE = LOCAL_DIR / ARCHIVE_NAME
PERSISTENT_ARCHIVE = ARCHIVE_DIR / ARCHIVE_NAME
print("Verified filename:", OFFICIAL_KEY, "Expected bytes:", EXPECTED_SIZE, "Published MD5:", EXPECTED_MD5, "URL:", DOWNLOAD_URL)
def valid_archive(path):
    return path.is_file() and path.stat().st_size == EXPECTED_SIZE and md5sum(path) == EXPECTED_MD5 and zipfile.is_zipfile(path)
if valid_archive(PERSISTENT_ARCHIVE):
    shutil.copy2(PERSISTENT_ARCHIVE, LOCAL_ARCHIVE)
elif valid_archive(LOCAL_ARCHIVE):
    print("Verified local archive already exists.")
else:
    temporary = LOCAL_ARCHIVE.with_suffix(".zip.part")
    downloaded = last_report = 0
    with SESSION.get(DOWNLOAD_URL, stream=True, timeout=(60,300)) as response:
        response.raise_for_status()
        with open(temporary,"wb") as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded-last_report >= 20*1024**2:
                    print(f"Downloaded {downloaded/1e6:.1f} MB / {EXPECTED_SIZE/1e6:.1f} MB ({100*downloaded/EXPECTED_SIZE:.1f}%)")
                    last_report = downloaded
    assert valid_archive(temporary), "Archive verification failed."
    temporary.replace(LOCAL_ARCHIVE)
assert valid_archive(LOCAL_ARCHIVE)
if not valid_archive(PERSISTENT_ARCHIVE):
    shutil.copy2(LOCAL_ARCHIVE,PERSISTENT_ARCHIVE)
assert valid_archive(PERSISTENT_ARCHIVE)
with zipfile.ZipFile(LOCAL_ARCHIVE) as z:
    members = [m for m in z.infolist() if not m.is_dir()]
    text_members = [m for m in members if m.filename.lower().endswith(".txt")]
    print("Archive files:",len(members),"Text files:",len(text_members))
    for m in text_members[:10]:
        print(m.filename)
    verified_examples = 0
    for member in text_members[:100]:
        text = z.read(member).decode("utf-8",errors="replace")
        if "ACCESSION:" in text and "PK$PEAK:" in text:
            verified_examples += 1
    assert verified_examples > 0, "No recognizable MassBank records in sample."
SUMMARY = {
    "zenodo_record":RECORD_ID,"doi":record["metadata"].get("doi"),"version":record["metadata"].get("version"),
    "official_filename":OFFICIAL_KEY,"download_url":DOWNLOAD_URL,"archive_bytes":EXPECTED_SIZE,
    "published_md5":EXPECTED_MD5,"actual_md5":md5sum(PERSISTENT_ARCHIVE),"checksum_verified":True,
    "archive_files":len(members),"text_files":len(text_members),"recognizable_record_examples":verified_examples,
    "persistent_archive":str(PERSISTENT_ARCHIVE),"local_archive":str(LOCAL_ARCHIVE),
    "chemical_matching_performed":False,"model_training_performed":False,"runtime_minutes":round((time.time()-START)/60,2)
}
with open(ARCHIVE_DIR / "VERIFIED_MASSBANK_ARCHIVE.json","w") as f:
    json.dump(SUMMARY,f,indent=2)
for key,value in SUMMARY.items():
    print(f"{key}: {value}")
print("MASSBANK BULK DOWNLOAD COMPLETED SUCCESSFULLY")
