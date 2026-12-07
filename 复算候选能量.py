"""Recompute all returned candidate energies in the six matched SA holdout episodes."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
root=Path(sys.argv[1]); records=[]
for episode in sorted((root/'closed_loop').rglob('episode.json')):
 e=json.loads(episode.read_text());units=[]
 for keys in e['receipts']:
  if not keys:continue
  assert len(keys)==1
  key=keys[0];q=json.loads((root/'receipts'/(key+'.json')).read_text())
  assert q['backend']=='metis.cloud.sa' and q['status']=='completed' and key==q['idempotency_key'] and q['trial'].endswith(episode.parent.name)
  with np.load(root/'receipts/matrices'/(q['matrix_sha256']+'.npz')) as archive:
   matrix=archive['J'].astype('<i4')
  assert hashlib.sha256(matrix.tobytes()).hexdigest()==q['matrix_sha256'] and np.array_equal(matrix,matrix.T)
  v=np.array([c['values'] for c in q['candidates']],dtype=np.int64)
  energies=((v@matrix.astype(np.int64))*v).sum(axis=1)//2
  assert np.isin(v,(-1,1)).all() and [c['energy'] for c in q['candidates']]==energies.tolist()
  units.append({'chunk':q['sequence'],'task_id':q['task_id'],'matrix_sha256':q['matrix_sha256'],'candidates_checked':len(v),'minimum_returned':int(energies.min())})
 with np.load(episode.with_name('trace.npz')) as t:
  last=t['opposed'][-15:];lift=t['target_m'][-15:,2]-t['target_m'][0,2]
 records.append({'layout':episode.parent.name,'success':e['success'],'last15_opposed':int(last.sum()),'last15_min_lift_mm':float(lift.min()*1000),'solves':units})
u=[j for r in records for j in r['solves']];assert len(records)==6 and len(set(i['task_id'] for i in u))==len(u)==36
proof=dict(episodes=len(records),jobs=len(u),candidates_recomputed=sum(i['candidates_checked'] for i in u),records=records)
Path(sys.argv[2]).write_text(json.dumps(proof,ensure_ascii=False,indent=2))
print(proof['episodes'],proof['jobs'],proof['candidates_recomputed'])
