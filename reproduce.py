"""Restore the archived input inventory and run the offline or timing analyses."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from shutil import copyfileobj

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'running_reanalysis'
ALL = ROOT / 'all_speeds'
ARCHIVE = ROOT / 'archived_timing'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(fetch=False):
    manifest = json.loads((ALL/'manifest.json').read_text())
    failures = []
    count = 0
    for doc in manifest:
        session, subject = doc['session'], doc['subject']
        parent = RUN/'data' if session=='ses-05' else ALL/'data'/session
        dest = parent/subject
        if fetch:
            dest.mkdir(parents=True,exist_ok=True)
        for f in doc['files']:
            if Path(f['local']).name != f['local']:
                raise ValueError(f['local'])
            path = dest/f['local']
            if path.exists() and sha(path)==f['sha256']:
                count+=1
                continue
            if not fetch or path.exists():
                failures.append(str(path))
                continue
            with tempfile.NamedTemporaryFile(dir=dest,delete=False) as tmp:
                with urlopen(f['url'],timeout=180) as source:
                    copyfileobj(source,tmp)
            downloaded=Path(tmp.name)
            if sha(downloaded)!=f['sha256']:
                raise ValueError(f'Archive checksum differs for {path}')
            downloaded.rename(path)
            count+=1
        if fetch and not failures:
            (dest/'manifest.json').write_text(json.dumps(doc,indent=2))
    if failures:
        raise ValueError(f'Missing or mismatched files: {failures}')
    print(f'{count} input files verified',flush=True)


def step(path,*args):
    subprocess.run([sys.executable,str(ROOT/path),*args],check=True,cwd=ROOT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fetch','verify','offline','ablation','historical-timing','new-timing'])
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    workers=['--workers',str(args.workers)]
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if args.stage in ('fetch','verify','offline'):
        inputs(fetch=args.stage=='fetch')
    if args.stage=='offline':
        step('running_reanalysis/analyze.py',*workers)
        step('running_reanalysis/summarize.py')
        step('all_speeds/evaluate.py',*workers)
        step('all_speeds/summarize.py')
        step('reviewer_revision/mixed_sensitivity.py')
        step('reviewer_revision/running_controls.py')
    if args.stage=='ablation':
        step('running_reanalysis/ablation.py',*workers)
        step('running_reanalysis/ablation.py','--summary')
        step('running_reanalysis/plot_results.py')
        step('running_reanalysis/window_sensitivity.py',*workers)
    if args.stage=='historical-timing':
        # Run the same aggregation on the archived logs without overwriting them.
        sys.path.insert(0,str(ALL))
        import summarize
        summarize.ROOT=ARCHIVE
        summarize.timing('replay')
        summarize.timing('paced')
    if args.stage=='new-timing':
        step('all_speeds/replay.py')
        step('all_speeds/replay.py','--paced')
        step('all_speeds/summarize.py')

