"""Fetch pinned public Debug/Main IntPhys2 videos; no heldout download."""
import csv
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import time
import requests
from run_threeway_videophy import ROOT,read,save,sha

def main():
    base=ROOT/'evaluation/data/intphys2';revision=read(base/'download_provenance.json')['revision']
    jobs=[]
    for split in ['Debug','Main']:
        for r in csv.DictReader((base/split/'metadata.csv').open()):
            rel=Path(r['file_name']);assert len(rel.parts)==2 and rel.parts[0]=='Videos' and rel.suffix=='.mp4'
            jobs.append((split,rel))
    def get(job):
        split,rel=job;dest=base/split/rel;dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            url=f'https://huggingface.co/datasets/facebook/IntPhys2/resolve/{revision}/{split}/{rel.as_posix()}'
            for attempt in range(4):
                try:
                    with requests.get(url,stream=True,timeout=(30,120)) as response:
                        response.raise_for_status()
                        with dest.with_suffix('.partial').open('wb') as f:
                            for chunk in response.iter_content(1024**2):f.write(chunk)
                    dest.with_suffix('.partial').replace(dest);break
                except requests.RequestException:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        with dest.open('rb') as f:assert b'ftyp' in f.read(32),str(dest)
        return dict(path=str(dest),bytes=dest.stat().st_size,sha256=sha(dest))
    results=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(get,j) for j in jobs]):
            results.append(future.result())
            if len(results)%20==0:save(base/'download_status.json',dict(state='running',completed=len(results),total=len(jobs)));print(len(results),flush=True)
    save(base/'video_hashes.json',results);save(base/'download_status.json',dict(state='complete',completed=len(results),total=len(jobs)))

if __name__=='__main__':main()
