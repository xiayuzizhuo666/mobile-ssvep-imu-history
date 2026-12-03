"""Fetch original SSVEP recordings from OSF r7s9b. Running is cached separately."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "running_reanalysis"
sys.path.insert(0,str(RUN))
from fetch import listing, request


def download(item):
    subject, session, entry = item
    directory = ROOT/"data"/session/subject
    directory.mkdir(parents=True,exist_ok=True)
    manifest = directory/"manifest.json"
    if manifest.exists():
        doc = json.loads(manifest.read_text())
        if all(hashlib.sha256((directory/f["local"]).read_bytes()).hexdigest()==f["sha256"] for f in doc["files"]):
            return doc
    doc = {"subject":subject,"session":session,"files":[]}
    if entry:
        for mod,folder in listing(entry["id"]).items():
            if mod not in ("eeg","imu"):
                continue
            for name,info in listing(folder["id"]).items():
                if "task-SSVEP_" not in name:
                    continue
                a=info["attributes"]
                file=directory/(mod+"_"+name)
                sha=a["extra"]["hashes"]["sha256"]
                if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
                    data=request(info["links"]["download"])
                    assert len(data)==a["size"] and hashlib.sha256(data).hexdigest()==sha
                    file.write_bytes(data)
                doc["files"].append(dict(local=file.name,sha256=sha,url=info["links"]["download"]))
    temp=manifest.with_suffix(".partial")
    temp.write_text(json.dumps(doc,indent=2))
    temp.replace(manifest)
    print(subject,session,len(doc["files"]),flush=True)
    return doc


if __name__=="__main__":
    raw=listing("60fe48260c4cba0107bc7d11")
    with ThreadPoolExecutor(max_workers=8) as pool:
        subs=sorted(raw)
        entries=dict(zip(subs,pool.map(lambda s:listing(raw[s]["id"]),subs)))
        jobs=[(s,ses,entries[s].get(ses)) for s in subs for ses in ["ses-02","ses-03","ses-04"]]
        docs=list(pool.map(download,jobs))
    docs+=json.loads((RUN/"osf_manifest.json").read_text())
    (ROOT/"manifest.json").write_text(json.dumps(docs,indent=2))
