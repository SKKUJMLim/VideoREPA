"""User-requested removal of superseded renders and consolidation of exact duplicates."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile
from run_threeway_videophy import ROOT,read,save,sha,stamp

RUNS=ROOT/'runs'
AUDIT=RUNS/'media_cleanup_20261203.json'


def plan():
    pairs=RUNS/'5b-videophy-pair-gpu3-20261127'
    full=RUNS/'5b-perturbation-guide5-full-gpu3-20261130'
    freq=RUNS/'5b-perturbation-frequency-after-dataset-20261127'
    joint=RUNS/'5b-joint-model-guidance-analysis-20261130'
    assert read(full/'status.json')['state']=='complete'
    assert read(RUNS/'5b-guide5-full-evaluation-20261203/analysis.json')['state']=='complete'
    deletes=[];protected={}
    def protect(f,digest=None):
        h=sha(f)
        if digest is not None:assert h==digest,str(f)
        protected[str(f)]=h
    def remove(f,reason,replacement=None):
        assert f.is_file() and not f.is_symlink()
        deletes.append(dict(path=str(f),sha256=sha(f),bytes=f.stat().st_size,reason=reason,replacement=str(replacement) if replacement else None))
    for scene in read(full/'experiment.json')['scenes']:
        name=f'line_{scene["line_1based"]:04d}';d=full/name
        comparison=read(d/'comparison.json');protect(d/'comparison.mp4',comparison['sha256'])
        expected=[]
        for folder in [pairs/name/'cogvideox',pairs/name/'videorepa',d/'guide5']:
            m=read(folder/'manifest.json');assert m['status']=='complete';sample=m['samples'][0]
            assert sample['prompt']==scene['prompt'] and sample['seed']==42
            f=folder/sample['file'];protect(f,sample['sha256']);expected.append(sample['sha256'])
        assert comparison['inputs_sha256']==expected
        remove(pairs/name/'comparison.mp4','Superseded by completed three-condition comparison with the same two source videos',d/'comparison.mp4')
    for scene in read(freq/'experiment.json')['scenes']:
        name=f'line_{scene["line_1based"]:04d}';r=read(joint/name/'review_artifacts.json');lookup={x['method']:x for x in r['conditions']}
        protect(joint/name/'comparison.mp4',r['comparison_sha256'])
        for method in ['baseline','guide5','guide50']:
            m=read(freq/name/method/'manifest.json');s=m['samples'][0];protect(freq/name/method/s['file'],s['sha256'])
            assert lookup['cogvideox' if method=='baseline' else method]['video_sha256']==s['sha256']
        remove(freq/name/'comparison.mp4','Superseded by four-condition comparison preserving the same baseline/guide5/guide50 videos',joint/name/'comparison.mp4')
    assert read(freq/'preflight/summary.json')['state']=='passed'
    for method in ['baseline','audit','guided']:
        d=freq/'preflight'/method;m=read(d/'manifest.json');assert m['status']=='complete' and m['config']['num_inference_steps']==2
        remove(d/m['samples'][0]['file'],'Completed two-step execution smoke video; retain manifest, parity summary, source snapshots and logs')
    removed={x['path'] for x in deletes};links=[p for p in RUNS.rglob('*') if p.is_symlink()]
    for p in links:assert str(p.resolve()) not in removed,'Inbound link to deletion: '+str(p)
    groups=defaultdict(list)
    for p in RUNS.rglob('*.mp4'):
        if not p.is_symlink() and p.is_file() and str(p) not in removed:groups[(p.stat().st_size,sha(p))].append(p)
    dedup=[]
    for (_,h),files in groups.items():
        if len(files)<2:continue
        def priority(f):return (0 if full in f.parents else 1 if pairs in f.parents else 2,str(f))
        files.sort(key=priority);canonical=files[0];seen={(canonical.stat().st_dev,canonical.stat().st_ino)}
        for f in files[1:]:
            st=f.stat();identity=(st.st_dev,st.st_ino)
            # Already-shared old groups need no rewrite. Consolidate independent
            # copies with one link so every path and content hash remains valid.
            if identity in seen:continue
            if st.st_dev!=canonical.stat().st_dev:continue
            if st.st_nlink!=1:continue
            dedup.append(dict(path=str(f),canonical=str(canonical),sha256=h,bytes=st.st_size));seen.add(identity)
    return dict(state='planned',created_at_utc=stamp(),scope='Only runs media; preserve all unique full-generation/research samples, negative results and all non-media artifacts.',deletions=deletes,exact_duplicate_consolidations=dedup,protected=protected,symlinks_before=len(links),broken_links_before=[str(p) for p in links if not p.exists()])


def apply(p):
    assert p['state']=='planned'
    for f,h in p['protected'].items():assert sha(f)==h,f
    for r in p['deletions']+p['exact_duplicate_consolidations']:assert sha(r['path'])==r['sha256']
    for r in p['exact_duplicate_consolidations']:assert sha(r['canonical'])==r['sha256']
    p.update(state='applying',operations=[]);save(AUDIT,p);freed=0
    for r in p['deletions']:
        f=Path(r['path']);st=f.stat();released=st.st_blocks*512 if st.st_nlink==1 else 0
        f.unlink();freed+=released;p['operations'].append(dict(action='delete',path=str(f),released_allocated_bytes=released));save(AUDIT,p)
    for r in p['exact_duplicate_consolidations']:
        f=Path(r['path']);st=f.stat();assert st.st_nlink==1
        fd,tmp=tempfile.mkstemp(prefix='.media-consolidation-',dir=f.parent);os.close(fd);os.unlink(tmp)
        try:
            os.link(r['canonical'],tmp);assert sha(tmp)==r['sha256'];os.replace(tmp,f)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        freed+=st.st_blocks*512;p['operations'].append(dict(action='hardlink_exact_duplicate',path=str(f),canonical=r['canonical'],released_allocated_bytes=st.st_blocks*512));save(AUDIT,p)
    for f,h in p['protected'].items():assert sha(f)==h,f
    for r in p['exact_duplicate_consolidations']:assert sha(r['path'])==r['sha256']
    broken=[str(f) for f in RUNS.rglob('*') if f.is_symlink() and not f.exists()]
    assert broken==p['broken_links_before']
    p.update(state='complete',finished_at_utc=stamp(),released_allocated_bytes=freed,protected_hashes_verified=len(p['protected']),broken_links_after=broken)
    save(AUDIT,p)
    print(json.dumps({k:p[k] for k in ['state','released_allocated_bytes','protected_hashes_verified','broken_links_after']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['plan','apply']);args=parser.parse_args()
    if args.action=='plan':
        assert not AUDIT.exists();p=plan();save(AUDIT,p)
        print(json.dumps(dict(deletions=len(p['deletions']),duplicate_consolidations=len(p['exact_duplicate_consolidations']),deleted_logical_bytes=sum(r['bytes'] for r in p['deletions']),dedup_logical_bytes=sum(r['bytes'] for r in p['exact_duplicate_consolidations']),protected=len(p['protected']))))
    else:apply(read(AUDIT))
