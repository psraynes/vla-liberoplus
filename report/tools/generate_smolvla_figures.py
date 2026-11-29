"""Extract actual recorded frames and plot archived outcomes for the report.

No AI-generated images, noise edits, new rollouts or model inference are performed.
Requires ffmpeg/ffprobe, NumPy, Pillow and Matplotlib. Videos stay outside Git.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPORT=Path(__file__).resolve().parents[1]
DATA=REPORT.parent/'results/smolvla'
FIG=REPORT/'figures'
FIG.mkdir(exist_ok=True)
FRAMES=REPORT/'build/media_frames'
FRAMES.mkdir(parents=True,exist_ok=True)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def probe(path):
    raw=subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',str(path)],
        capture_output=True,text=True,check=True)
    return json.loads(raw.stdout)['streams'][0]

def extract(path,index):
    target=FRAMES/f'{path.stem}_{index:04d}.png'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(path),
        '-vf',f'select=eq(n\\,{index})','-frames:v','1',str(target)],check=True)
    return np.asarray(Image.open(target).convert('RGB'))

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(fig,name):
    fig.savefig(FIG/name,dpi=400,facecolor='white')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--teacher-videos',type=Path,required=True)
    p.add_argument('--smoke-assets',type=Path,required=True)
    args=p.parse_args()
    manifest=json.loads((args.teacher_videos/'video_manifest.json').read_text(encoding='utf-8'))
    by_recipe={r['recipe']:r for r in manifest}
    provenance={'description':'Recorded simulation frames; panel layout/text only. No new simulator rollouts or AI-generated imagery.',
                'teacher_examples':[],'student_examples':[],'quantitative_inputs':{}}
    recipes=[('new_view','New view\n127 frames'),('new_view_blur','View +\nscene blur\n128 frames'),
             ('new_view_dual_blur','View +\ndual blur\n135 frames')]
    fig,axes=plt.subplots(3,3,figsize=(7.15,3.70))
    fig.subplots_adjust(left=.12,right=.995,top=.91,bottom=.025,hspace=.16,wspace=.025)
    for r,(recipe,label) in enumerate(recipes):
        entry=by_recipe[recipe];path=args.teacher_videos/entry['video'];meta=probe(path)
        assert entry['suite']=='libero_object' and entry['task_id']==939 and entry['success'] is True
        assert int(meta['nb_frames'])==entry['frames'] and (meta['width'],meta['height'])==(512,256)
        n=entry['frames'];indices=[0,(n-1)//2,n-1]
        for c,index in enumerate(indices):
            axes[r,c].imshow(extract(path,index),interpolation='nearest');axes[r,c].axis('off')
            if r==0:axes[r,c].set_title(['First saved frame','Middle saved frame','Last saved frame'][c],fontsize=8,pad=5)
        pos=axes[r,0].get_position()
        fig.text(.009,(pos.y0+pos.y1)/2,label,ha='left',va='center',fontsize=7.6)
        provenance['teacher_examples'].append(dict(recipe=recipe,source_file=path.name,source_sha256=sha(path),
            suite='libero_object',task_id=939,seed=7,success=True,frame_count=n,
            displayed_frame_indices=indices,playback_fps=entry['playback_fps'],
            cameras='Scene on left; wrist on right. Uncropped original 512x256 frame.'))
    save(fig,'smolvla_teacher_rollout_storyboard.png')

    smoke=[json.loads(line) for line in (args.smoke_assets/'smoke_results.jsonl').read_text().splitlines() if line.strip()]
    fig,axes=plt.subplots(2,3,figsize=(3.45,2.73))
    fig.subplots_adjust(left=.005,right=.995,top=.87,bottom=.025,hspace=.39,wspace=.025)
    for r,(suite,task,stem) in enumerate([
        ('libero_object',620,'libero_object_620_Robot_Initial_States'),
        ('libero_spatial',608,'libero_spatial_608_Camera_Viewpoints')]):
        entry=next(x for x in smoke if x['suite']==suite and x['task_id']==task)
        path=args.smoke_assets/(stem+'.mp4');meta=probe(path);n=int(meta['nb_frames']);indices=[0,(n-1)//2,n-1]
        assert (meta['width'],meta['height'])==(256,256)
        for c,index in enumerate(indices):
            axes[r,c].imshow(extract(path,index),interpolation='nearest');axes[r,c].axis('off')
            if r==0:axes[r,c].set_title(['First','Middle','Last'][c],fontsize=7,pad=14)
        pos=axes[r,0].get_position()
        label=f'{"Object" if r==0 else "Spatial"}/{task}: {"success" if entry["success"] else "timeout"}, {entry["steps"]} steps'
        fig.text(.005,pos.y1+.025,label,ha='left',va='bottom',fontsize=7.3,
                 color='#166534' if entry['success'] else '#991b1b')
        provenance['student_examples'].append(dict(source_file=path.name,source_sha256=sha(path),
            suite=suite,task_id=task,success=entry['success'],steps=entry['steps'],
            frame_count=n,displayed_frame_indices=indices,recording='Historical WSL SmolVLA smoke test; scene camera only.',
            checkpoint_provenance='Historical recording; not attributed to combined-v3 or repaired checkpoint.',
            timing='Sampled stored frames; clip length is not wall-clock rollout duration.'))
    save(fig,'smolvla_student_rollout_examples.png')

    plt.rcParams.update({'font.size':7.5,'axes.spines.top':False,'axes.spines.right':False})
    arms=['base','v3_spatial_repair']
    files=['clean_full_10030_base_v3_spatial_repair_per_task.csv',
           'clean_holdout_4295_base_v3_spatial_repair_per_task.csv',
           'standard_base_v3_spatial_repair_per_episode.csv']
    values=[]
    for filename,n in zip(files,[10030,4295,2000]):
        path=DATA/'source_exports'/filename;data=rows(path);assert len(data)==n
        values.append([100*sum(int(row[a]) for row in data)/len(data) for a in arms])
        provenance['quantitative_inputs'][filename]=sha(path)
    values=np.asarray(values)
    fig,ax=plt.subplots(figsize=(3.45,2.24))
    fig.subplots_adjust(left=.13,right=.99,top=.79,bottom=.20)
    x=np.arange(3);width=.31
    for i,(label,color) in enumerate(zip(['Base','Spatial repair'],['#939BA6','#123E63'])):
        bars=ax.bar(x+(i-.5)*width,values[:,i],width,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.2f}' for v in values[:,i]],padding=2,fontsize=6.1)
    ax.set_ylim(0,94);ax.set_ylabel('Success (%)',fontsize=7.5)
    ax.set_xticks(x,['Full clean\n10,030','Frozen clean\n4,295','Original LIBERO\n2,000 episodes'],fontsize=6.8)
    ax.set_yticks([0,20,40,60,80]);ax.tick_params(axis='y',labelsize=6.8)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.04,1.02),frameon=False,fontsize=6.8,
              handlelength=1,columnspacing=1.1)
    save(fig,'smolvla_recovery_outcomes.png')
    provenance['quantitative_values_percent']={name:dict(zip(arms,map(float,values[i]))) for i,name in enumerate(['full_clean','frozen_clean','original_libero'])}
    provenance['warning']='Examples are selected qualitative recordings. No matched base/v3/repair rollout-video comparison is available locally. Quantitative bars use full archived outcome sets, not clip outcomes.'
    provenance['figure_sha256']={p.name:sha(p) for p in FIG.glob('smolvla_*.png')}
    (FIG/'smolvla_figure_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('Generated two real-video storyboards and one outcome chart, with provenance.')

if __name__=='__main__':main()
