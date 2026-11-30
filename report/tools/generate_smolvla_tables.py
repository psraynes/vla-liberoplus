"""Generate report tables from archived SmolVLA outcomes and recipe counts."""
import csv
import ast
from collections import defaultdict
from pathlib import Path

REPORT=Path(__file__).resolve().parents[1]
DATA=REPORT.parent/'results/smolvla'
OUT=REPORT/'tables'
OUT.mkdir(exist_ok=True)

def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def rate(rows,key='success'):
 return 100*sum(int(r[key]) for r in rows)/len(rows)

def write(name,caption,label,columns,header,rows,wide=False,footnote=''):
 kind='table*' if wide else 'table'
 position='t' if wide else 'tb'
 text=[f'\\begin{{{kind}}}[{position}]',r'\centering',r'\footnotesize',f'\\caption{{{caption}}}',f'\\label{{{label}}}',f'\\begin{{tabular}}{{{columns}}}',r'\toprule',header+r' \\',r'\midrule']
 text += [' & '.join(row)+r' \\' for row in rows]
 text += [r'\bottomrule',r'\end{tabular}']
 if footnote:text += [r'\par\smallskip',r'\begin{minipage}{\linewidth}\footnotesize '+footnote+r'\end{minipage}']
 text += [f'\\end{{{kind}}}','']
 (OUT/(name+'.tex')).write_text('\n'.join(text),encoding='utf-8',newline='\n')

arms = ('base', 'v3_spatial_repair')
source = DATA / 'source_exports'
full = read(source / 'clean_full_10030_base_v3_spatial_repair_per_task.csv')
frozen = read(source / 'clean_holdout_4295_base_v3_spatial_repair_per_task.csv')
standard = read(source / 'standard_base_v3_spatial_repair_per_episode.csv')
assert len(full) == len({(row['suite'], row['task_id']) for row in full}) == 10030
assert len(frozen) == len({(row['suite'], row['task_id']) for row in frozen}) == 4295
assert len(standard) == len({(row['suite'], row['task_id'], row['episode']) for row in standard}) == 2000

final_rows = []
for name, outcomes in (('Full clean LIBERO-Plus', full), ('Frozen clean subset', frozen), ('Original LIBERO', standard)):
    base_rate, repair_rate = (rate(outcomes, arm) for arm in arms)
    final_rows.append([name, f'{len(outcomes):,}', f'{base_rate:.2f}', f'{repair_rate:.2f}', f'{repair_rate - base_rate:+.2f}'])
write('smolvla_final_results', 'Final SmolVLA success rates (\\%).', 'tab:smolvla-final-results', 'lrrrr',
      r'Evaluation & $n$ & Base & Spatial repair & Change (points)', final_rows, True,
      'The full clean set includes some teacher source variants. The frozen clean subset excludes those IDs and was used during development. Original LIBERO counts episodes.')
groups=defaultdict(list)
for r in full:groups[r['suite']].append(r)
suite_rows=[]
for key,label in [('libero_spatial','Spatial'),('libero_object','Object'),('libero_goal','Goal'),('libero_10','Long')]:
 suite_rows.append([label,*[f'{rate(groups[key],a):.2f}' for a in arms]])
write('smolvla_suites','Full clean LIBERO-Plus success by suite (\\%).','tab:smolvla-suites','lrr',r'Suite & Base & Spatial repair',suite_rows)
groups=defaultdict(list)
for r in full:groups[r['category']].append(r)
labels=[('Camera_Viewpoints','Camera'),('Robot_Initial_States','Robot states'),('Language_Instructions','Language'),('Light_Conditions','Light'),('Background_Textures','Background'),('Sensor_Noise','Sensor noise'),('Objects_Layout','Layout')]
category_rows=[[label,*[f'{rate(groups[key],a):.2f}' for a in arms]] for key,label in labels]
write('smolvla_categories','Full clean LIBERO-Plus success by perturbation (\\%).','tab:smolvla-categories','lrr',r'Perturbation & Base & Spatial repair',category_rows)
# Read the frozen recipe counts without importing simulator/dataset dependencies.
verifier=REPORT.parent/'cluster/smolvla/pi05_teacher_collection/verify_combined_v3.py'
tree=ast.parse(verifier.read_text(encoding='utf-8'))
expected=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED' for t in n.targets))
data_rows=[]
for recipe,label in [('v2_original','Original teacher'),('new_view','New view'),('new_view_blur','View + scene blur'),('new_view_dual_blur','View + dual blur')]:
 train=expected['train'].get(recipe,0);validation=expected['validation'].get(recipe,0)
 if recipe=='new_view_blur':train+=expected['train'].get('new_view_blur_retry',0)
 data_rows.append([label,str(train),str(validation),str(train+validation)])
train=sum(expected['train'].values());validation=sum(expected['validation'].values())
assert (train,validation)==(5105,586)
data_rows.append(['Combined-v3 total',str(train),str(validation),str(train+validation)])
write('smolvla_dataset','Successful teacher episodes in the combined-v3 dataset.','tab:smolvla-dataset','lrrr',r'Recipe & Train & Val. & Total',data_rows,
 footnote='Scene-blur row includes one successful retry. Spatial is absent here. The later continuation uses a separate balanced replay mix of 932 training and 122 validation episodes, including 310/39 new Spatial episodes.')
print('Generated four tables from archived outcomes and recipe counts.')
