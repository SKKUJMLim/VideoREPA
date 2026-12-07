"""Four-method review media for fixed eight development scenes; no score selection."""
import argparse
from pathlib import Path
import sys
import subprocess
import imageio.v3 as iio
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp
from prepare_video_review import load_completed


def main(out):
    p=read(out/'protocol.json');dataset=Path(p['source_dataset']);freq=Path(p['source_guidance'])
    methods=['cogvideox','videorepa','guide5','guide50'];indices=[0,8,16,24,32,40,48]
    labels=['CogVideoX-5B','VideoREPA-5B','Guidance - 5 steps','Guidance - 50 steps']
    for scene in p['joint_lines']:
        line=scene['line_1based'];name=f'line_{line:04d}';target=out/name;target.mkdir(exist_ok=False)
        sheet=Image.new('RGB',(1860,776),'#141414');draw=ImageDraw.Draw(sheet);videos=[];records=[]
        for j,(method,label) in enumerate(zip(methods,labels)):
            source=(dataset if j<2 else freq)/name/method
            m,frames,provenance=load_completed(source/'manifest.json')
            if j==0:base=frames.copy();base_config=m['config']
            else:
                for key in ['model_id','revision','dtype','scheduler','height','width','num_frames','num_inference_steps','guidance_scale','use_dynamic_cfg','fps','seeds']:
                    if m['config'][key]!=base_config[key]:raise ValueError('Unmatched generation '+key)
            if provenance['prompt']!=scene['prompt']:raise ValueError('Wrong prompt')
            y=j*194;draw.text((5,y+55),label,fill='white')
            for col,index in enumerate(indices):
                x=180+col*240;sheet.paste(Image.fromarray(frames[index]).resize((240,160)),(x,y))
                draw.text((x+4,y+166),f'frame{index:02d}  {index/8:.1f}s',fill='white')
            delta=float(np.abs(frames.astype(np.float32)-base.astype(np.float32)).mean())
            motion=float(np.abs(np.diff(frames.astype(np.float32),axis=0)).mean())
            records.append({**provenance,'method':method,'pixel_mae_vs_baseline':delta,'mean_frame_difference':motion})
            videos.append(Path(provenance['video']))
            if method=='guide50':
                allframes=Image.new('RGB',(1568,1190),'#141414');d=ImageDraw.Draw(allframes)
                for k,frame in enumerate(frames):
                    x0,y0=k%7*224,k//7*170;allframes.paste(Image.fromarray(frame).resize((224,149)),(x0,y0));d.text((x0+3,y0+151),f'{k:02d} {k/8:.3f}s',fill='white')
                allframes.save(target/'guide50_all_frames.jpg',quality=93)
        sheet.save(target/'fourway_frames.jpg',quality=93)
        filters=[f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='{label}':expansion=none:fontcolor=white:fontsize=20:x=8:y=10[v{i}]" for i,label in enumerate(labels)]
        filters+=['[v0][v1]hstack=inputs=2[top]','[v2][v3]hstack=inputs=2[bottom]','[top][bottom]vstack=inputs=2[v]']
        cmd=['ffmpeg','-y','-v','error','-nostdin','-filter_complex_threads','1']
        for video in videos:cmd+=['-i',str(video)]
        comparison=target/'comparison.mp4'
        subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(comparison)],check=True)
        subprocess.run(['ffmpeg','-v','error','-i',str(comparison),'-f','null','-'],check=True)
        save(target/'review_artifacts.json',dict(created_at_utc=stamp(),line=line,scene=scene,conditions=records,
            selected_frames=indices,comparison=str(comparison),comparison_sha256=sha(comparison),visual_review='pending; source scores already known, not blinded'))
        print(dict(line=line,state='prepared'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
