"""Audit final MuJoCo trial outcomes/inputs and solver receipts. Run from an extracted archive."""
from pathlib import Path
import argparse,collections,hashlib,json,numpy as np
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path(__file__).resolve().parents[1]/'实验工程/tabletop_continuation_20261207');p.add_argument('--output',type=Path);opts=p.parse_args()
run=opts.run
def j(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
audit=j(run/'variant-audit.json');rows=[r for r in audit['rows'] if r['variant'].startswith('holdout-')]
counts=collections.Counter();success=collections.Counter();checks=0;images=0
for r in rows:
 d=run/r['variant']/'closed_loop'/r['arm']/f"{r['task']}-{r['seed']}-r0"
 ep=j(d/'episode.json')
 assert sha(d/'trace.npz')==ep['trace_sha256']==r['trace_sha256']
 assert sha(d/'cameras.npz')==ep['cameras_sha256']==r['cameras_sha256']
 with np.load(d/'cameras.npz') as cameras:
  for k in ['head_left','head_right']:assert cameras[k].shape==(104,240,384,3)
  images+=208
 with np.load(d/'trace.npz') as t:
  lift=t['target_m'][1:,2]-t['target_m'][0,2];opp=t['opposed'][1:];drift=np.linalg.norm(t['distractor_m'][1:]-t['distractor_m'][0],axis=1)
  assert len(lift)==104
  ok=bool((lift[-15:]>.075).all() and opp[-15:].all() and drift.max()<.025)
  assert ok==r['success']==ep['success']
  assert np.isclose(lift[-15:].min()*1000,r['lift_mm']) and int(opp[-15:].sum())==r['opposed']
  checks+=1;counts[r['variant']]+=1;success[r['variant']]+=ok
jobs=[r for r in audit['jobs'] if r['variant']=='holdout-prior-ebm192']
by_layout=collections.Counter()
for r in jobs:
 receipt=j(run/'holdout-prior-ebm192/receipts'/(r['receipt']+'.json'))
 assert receipt['task_id']==r['task_id'] and receipt['status']=='completed' and receipt['backend']=='metis.cloud.sa'
 assert min(c['energy'] for c in receipt['candidates'])==r['energy'] and receipt['matrix_sha256']==r['matrix_sha256']
 by_layout[r['layout']]+=1
assert len({r['task_id'] for r in jobs})==36 and set(by_layout.values())=={6}
result=dict(holdout_trials=len(rows),success_rules_checked=checks,stereo_frames=images//2,individual_images=images,sa_receipts=len(jobs),scores={v:[success[v],n] for v,n in counts.items()})
assert len(rows)==36 and set(counts.values())=={6}
print(json.dumps(result,indent=2)); 
if opts.output:opts.output.write_text(json.dumps(result,indent=2))
