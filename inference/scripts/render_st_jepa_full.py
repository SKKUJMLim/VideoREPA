"""Playable four-way comparisons and7-frame sheets. No automatic visual judgments."""
import argparse
import html
from pathlib import Path
import subprocess
from run_threeway_videophy import read,save,sha


def main(out):
    p=read(out/'experiment.json');methods=['cogvideox','videorepa','guide5','st_jepa'];old={(int(r['line']),r['method']):r for r in p['historical_rows']}
    dest=out/'comparisons';dest.mkdir(exist_ok=True);entries=[]
    for line in p['eval_lines']:
        folder=dest/f'line_{line:04d}';folder.mkdir(exist_ok=True);paths=[Path(old[(line,m)]['video']) for m in methods[:-1]]
        m=read(out/f'line_{line:04d}/st_jepa/manifest.json');paths.append(out/f'line_{line:04d}/st_jepa'/m['samples'][0]['file'])
        hashes=[sha(v) for v in paths];meta=folder/'comparison.json';video=folder/'comparison.mp4';sheet=folder/'frames.jpg'
        if meta.exists():
            prev=read(meta);assert prev['input_hashes']==hashes and sha(video)==prev['video_sha256'] and sha(sheet)==prev['sheet_sha256']
        else:
            filters=[]
            for i,label in enumerate(['CogVideoX-5B','VideoREPA-5B','Previous guidance','Normalized ST-JEPA-SCORE']):
                filters.append(f"[{i}:v]scale=576:384,pad=iw:ih+36:0:36:black,drawtext=text='{label}':expansion=none:fontcolor=white:fontsize=18:x=8:y=8[v{i}]")
            filters+=['[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]']
            cmd=['ffmpeg','-y','-v','error','-nostdin','-filter_complex_threads','1']
            for v in paths:cmd+=['-i',str(v)]
            temporary=folder/'comparison.partial.mp4'
            subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],check=True)
            temporary.replace(video)
            subprocess.run(['ffmpeg','-y','-v','error','-i',str(video),'-vf',"select='eq(n,0)+eq(n,8)+eq(n,16)+eq(n,24)+eq(n,32)+eq(n,40)+eq(n,48)',scale=576:-1,tile=7x1",'-frames:v','1','-threads','2',str(sheet)],check=True)
            save(meta,dict(line=line,input_paths=[str(v) for v in paths],input_hashes=hashes,video_sha256=sha(video),sheet_sha256=sha(sheet),actual_motion_review='pending',review_criteria=['event plausibility','motion collapse','appearance simplification','object disappearance','semantic degradation','scene alteration']))
        scene=next(s for s in p['scenes'] if s['line_1based']==line)
        entries.append(f'<article><h2>Line {line}</h2><p>{html.escape(scene["caption"])}</p><video controls preload="none" width="900" src="line_{line:04d}/comparison.mp4"></video><p><a href="line_{line:04d}/frames.jpg">7-frame comparison</a></p></article>')
    (dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ST-JEPA-SCORE matched videos</title><style>body{max-width:1100px;margin:30px auto;font-family:sans-serif}article{margin-bottom:40px}video{max-width:100%}</style><h1>332 matched comparisons</h1><p>Top: CogVideoX / VideoREPA. Bottom: Previous guidance / ST-JEPA-SCORE. Actual motion review is pending.</p>'+''.join(entries))
    save(dest/'status.json',dict(state='artifacts_complete',comparisons=len(entries),actual_motion_review_completed=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output.resolve())
