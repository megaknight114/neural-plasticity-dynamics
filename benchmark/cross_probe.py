"""Diagnostic only: raw SGD probes from every completed historical endpoint.
This is not an additional proposed method or a new literature baseline.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import db_screen as db
h=db.harness

ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args();root=args.root
dirs=[root/'pmnist_official_protocol',root/'pmnist_local_gates']
metas=[json.loads((p/'run.json').read_text()) for p in dirs]
states=[torch.load(p/'final_checkpoint.pt',map_location='cpu',weights_only=True) for p in dirs]
S=metas[0]['args']['seeds'];configs=metas[0]['configs']+metas[1]['configs'];K=len(configs)
flatparams=[]
for j in range(6):
    blocks=[s['params'][j].reshape(S,len(m['configs']),*s['params'][j].shape[1:]) for s,m in zip(states,metas)]
    t=torch.cat(blocks,dim=1);flatparams.append(t.reshape(S*K,*t.shape[2:]))
valid=torch.stack([torch.isfinite(p).flatten(1).all(1) for p in flatparams]).all(0)
out=root/'combined';out.mkdir(exist_ok=True)
(out/'finite_by_model.json').write_text(json.dumps(valid.reshape(S,K).tolist()))
data=db.load_data();results=[];torch.set_num_threads(4);start=time.perf_counter()
with torch.inference_mode():
    for query in range(2):
        cfg=[dict(c,name=c['name'],kind='sgd',lr=.01,reg=0,noise=0,shrink=0,cap=0) for c in configs]
        b=db.Bank(cfg,S,100,'mps');b.p=[p.clone().to('mps') for p in flatparams]
        b.new_task();tx,ty,ex,ey=db.task_data(data,S,K,'permuted',930000+query)
        qr=np.random.default_rng(940000+query);order=None
        for step in range(626):
            if step%16==0 or step==625:
                results.append(dict(history=100,query=query,step=step,**db.evaluate(b,ex,ey)))
            if step==625:break
            idx,order=h.shuffled_batch_indices(qr,S,tx.shape[1],16,step,order)
            x,y=h.batch(tx,ty,idx,K,'mps');qr.random(S)
            grad,_=h.gradients(b.p,x,y)
            for j in range(6):b.p[j]-=.01*grad[j]
            b.steps+=1
    torch.mps.synchronize()
(out/'cross_probes.json').write_text(json.dumps(results))
original=json.loads((out/'probes.json').read_text())
def score(records,i,step):
    return np.stack([np.asarray(r['accuracy']).reshape(S,K)[:,i] for r in records if r['history']==100 and r['step']==step]).mean(0)
rawindex=next(i for i,c in enumerate(configs) if c['name']=='SGD_lr0.01')
baseline=score(results,rawindex,512);rows=[]
for i,c in enumerate(configs):
    raw=score(results,i,512);own=score(original,i,256 if c['kind']=='flux' else 512)
    rows.append(dict(name=c['name'],history_only_effect_pp=float(100*(raw-baseline).mean()),query_rule_effect_pp=float(100*(own-raw).mean()),total_vs_raw_sgd_pp=float(100*(own-baseline).mean()),raw_probe_acc=float(raw.mean()),own_probe_acc=float(own.mean()),finite_all_seeds=bool(valid.reshape(S,K)[:,i].all())))
assert max(abs(r['history_only_effect_pp']+r['query_rule_effect_pp']-r['total_vs_raw_sgd_pp']) for r in rows)<1e-10
(out/'diagnostic_decomposition.json').write_text(json.dumps(rows,indent=2))
(out/'cross_probe_completion.json').write_text(json.dumps(dict(completed=True,seconds=time.perf_counter()-start,models=S*K,diagnostic_only=True),indent=2))
print('Cross probes completed',round(time.perf_counter()-start,2),'seconds')
