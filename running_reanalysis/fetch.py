"""Fetch the original running recordings, recording availability and OSF SHA-256."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
API = "https://api.osf.io/v2/nodes/r7s9b/files/osfstorage/"


def request(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=100) as response:
                return response.read()
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def listing(folder):
    url = API + folder + "/?page%5Bsize%5D=100"
    result = {}
    while url:
        data = json.loads(request(url))
        result.update({f["attributes"]["name"]: f for f in data["data"]})
        url = data["links"]["next"]
    return result


def subject(item):
    name, entry = item
    dest = ROOT / "data" / name
    dest.mkdir(parents=True, exist_ok=True)
    done = dest / "manifest.json"
    if done.exists():
        record = json.loads(done.read_text())
        if all((dest / f["local"]).exists() and hashlib.sha256((dest / f["local"]).read_bytes()).hexdigest() == f["sha256"] for f in record["files"]):
            return record
    session = listing(entry["id"]).get("ses-05")
    record = {"subject": name, "session": "ses-05", "files": []}
    if session:
        for group, folder in listing(session["id"]).items():
            if group not in ["imu", "eeg"]:
                continue
            for filename, f in listing(folder["id"]).items():
                if "task-SSVEP_" not in filename:
                    continue
                attr = f["attributes"]
                target = dest / (group + "_" + filename)
                expected = attr["extra"]["hashes"]["sha256"]
                cached = ROOT.parent / "running_pilot" / name / target.name
                if not target.exists() and cached.exists():
                    shutil.copyfile(cached, target)
                if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                    data = request(f["links"]["download"])
                    assert len(data) == attr["size"] and hashlib.sha256(data).hexdigest() == expected
                    target.write_bytes(data)
                record["files"].append({"name":filename, "local":target.name, "path": attr.get("materialized_path"), "sha256":expected, "url":f["links"]["download"]})
    done.write_text(json.dumps(record, indent=2))
    print(name, len(record["files"]), flush=True)
    return record


if __name__ == "__main__":
    raw = listing("60fe48260c4cba0107bc7d11")
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        records = list(pool.map(subject, sorted(raw.items())))
    (ROOT / "osf_manifest.json").write_text(json.dumps(records, indent=2))
