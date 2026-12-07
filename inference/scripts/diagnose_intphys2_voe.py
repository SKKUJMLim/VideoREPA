"""Descriptive numerical/temporal audits; never select or replace frozen metrics."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from run_threeway_videophy import read, save, sha


def main(out):
    assert read(out/'status.json')['state']=='complete'
    protocol=read(out/'protocol.json');analysis=read(out/'prediction_analysis.json')
    digest=sha(out/'protocol.json');records={};timings={};audits={}
    for row in protocol['rows']:
        key=row['split']+'_'+row['name']
        a=read(out/'sensitivity/scores'/f'{key}.json')
        b=read(out/'prediction/scores'/f'{key}.json')
        assert a['protocol_sha256']==b['protocol_sha256']==digest
        assert a['details']['input_sha256']==b['global_input_sha256']
        assert a['video_sha256']==b['video_sha256']==row['video_sha256']
        assert all(np.isfinite(w['loss']) for w in b['windows'])
        assert max(w['loss'] for w in b['windows'])==b['prediction_window_max']
        records[(row['split'],row['SceneIndex'],row['type'])]=(row,a,b)
    for split in ['Debug','Main']:
        videos=[(a,b) for (s,_,_),(row,a,b) in records.items() if s==split]
        winners=[max(b['windows'],key=lambda w:w['loss']) for a,b in videos]
        audits[split]=dict(videos=len(videos),max_context_counts=dict(Counter(w['context'] for w in winners)),
            max_is_early_fraction=float(np.mean([w['early'] for w in winners])),
            windows_per_video_min_median_max=np.quantile([len(b['windows']) for a,b in videos],[0,.5,1]).tolist(),
            mean_decoded_fps=float(np.mean([b['native_fps'] for a,b in videos])))
        timings[split]={}
        for label,index in [('sensitivity',0),('prediction_all_scores',1)]:
            values=np.array([v[index]['seconds'] for v in videos])
            timings[split][label]=dict(mean=float(values.mean()),median=float(np.median(values)),p95=float(np.quantile(values,.95)))
    # Recompute primary Main ranking independently from raw clip files.
    margins=[];credits=[]
    for scene in sorted({scene for split,scene,t in records if split=='Main'}):
        for prefix in ['1','2']:
            p=records[('Main',scene,prefix+'_Possible')][2]
            i=records[('Main',scene,prefix+'_Impossible')][2]
            margin=i['prediction_window_max']-p['prediction_window_max'];margins.append(margin)
            credits.append(1 if margin>0 else 0 if margin<0 else .5)
    assert len(credits)==506
    assert float(np.mean(credits))==analysis['results']['Main']['prediction_window_max']['accuracy']
    result=dict(protocol_sha256=digest,scope='Descriptive audit only; no new metric selection, sign flipping or generation',
        uniform_input_hashes_checked=len(records),temporal_maxima=audits,timing_seconds=timings,
        main_primary_pair_accuracy_independently_recomputed=float(np.mean(credits)),
        main_primary_absolute_margin_quantiles=dict(zip(['min','p10','median','p90','max'],np.quantile(np.abs(margins),[0,.1,.5,.9,1]).tolist())),
        interpretation='An early maximum can reflect limited context rather than an event-specific violation. This audit does not identify the actual physical violation time.',
        timing_limit='Prediction time includes uniform score, early contexts, sliding windows, decode and preprocessing; not a single predictor call or a guidance callback.')
    save(out/'diagnostics.json',result)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output.resolve())
