"""Combine preserved evaluation prefix and verified overlapping suffix."""
import argparse
from pathlib import Path
import shutil
from run_threeway_videophy import read,save,sha,stamp


def main(out):
    ev=out/'evaluation';prefix=ev/'videocon.interrupted_01';suffix=out/'evaluation_resume/videocon'
    assert read(suffix/'status.json')['state']=='complete'
    protocol=read(out/'evaluation_resume_protocol.json')
    assert sha(prefix/'scores.json')==protocol['partial_scores_sha256']
    a=read(prefix/'provenance.json');b=read(suffix/'provenance.json')
    for k in a:
        if k!='experiment_sha256':assert a[k]==b[k],k
    old=read(ev/'experiment.json')['scenes'];new=read(out/'evaluation_resume/experiment.json')['scenes']
    assert old[263:]==new
    merged={(r['scene'],r['metric']):r for r in read(prefix/'scores.json')};overlap=[]
    for r in read(suffix/'scores.json'):
        r=dict(r,scene=r['scene']+263);key=(r['scene'],r['metric'])
        if key in merged:
            for k in ['video_sha256','processed_video_sha256','score','score_fp32','yes_logit','no_logit']:
                assert r[k]==merged[key][k],(key,k)
            overlap.append(key)
        else:merged[key]=r
    assert len(merged)==668 and len(overlap)==3
    scores=[merged[(i,m)] for i in range(1,335) for m in ['pc','sa']]
    for i in range(334):
        pc,sa=scores[2*i:2*i+2]
        assert pc['video_sha256']==sa['video_sha256']==old[i]['video_sha256']
        assert pc['processed_video_sha256']==sa['processed_video_sha256']
    dest=ev/'videocon';dest.mkdir(exist_ok=False)
    for name in ['inputs.csv']:shutil.copy2(prefix/name,dest/name)
    a['resume_segments']=dict(prefix=str(prefix),suffix=str(suffix),prefix_scores_sha256=sha(prefix/'scores.json'),suffix_scores_sha256=sha(suffix/'scores.json'),overlap_exact=overlap)
    save(dest/'provenance.json',a);save(dest/'scores.json',scores)
    save(dest/'status.json',dict(state='complete',completed=668,total=668,completion_mode='Verified prefix+suffix merge',overlap_exact_records=3,completed_at_utc=stamp()))
    print('Merged668 scores;3 overlap records match exactly')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);main(parser.parse_args().output.resolve())
