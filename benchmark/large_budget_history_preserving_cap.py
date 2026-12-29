"""Task-reset cap M=626 > historical dwell625, no tempering.
History is identical to the uncapped kernel, pathwise; a long query can force.
No deterministic-orbit time guarantee is claimed for these noisy proposals.
"""
import json,math,time,hashlib
from pathlib import Path
import numpy as np
import torch
import db_screen as db
h=db.harness
root=Path(__file__).resolve().parent;out=root/'large_budget_history_cap';out.mkdir(exist_ok=True)
oldcs=json.loads((root/'pmnist_official_protocol/run.json').read_text())['configs'];oldK=len(oldcs)
state=torch.load(root/'pmnist_official_protocol/final_checkpoint.pt',weights_only=True,map_location='cpu')
cfg=[]
for start in ['uniform_N100','gaussian_N0']:
    for noise in [1.,10.]:
        name=f'FluxGate_n{noise}_exact_cap0'
        c=next(c for c in oldcs if c['name']==name)
        cfg.append(dict(c,name=f'{start}__exact_noise{noise}_cap626',source_name=name,start=start,cap=626,exact=False))
K=len(cfg);S=6;budget=65536
registration=dict(configs=cfg,independent_initializations=3,queries_per_initialization=2,bank_order='query-major then initialization then config',
                  max_attempts=budget,eta=.01,history_dwell=625,cap=626,
                  history_kernel_identity='No cap can occur during625 attempts after counter reset; reuse exact-kernel historical endpoints.',
                  gaussian_history_simulated=False,gaussian_matches_reference=True,
                  query_orbit_bound_claimed=False,evaluation_loss_threshold=.5,accuracy_threshold=.8,
                  source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'REGISTRATION.json').write_text(json.dumps(registration,indent=2))
torch.set_num_threads(4);data=db.load_data();bank=db.Bank(cfg,S,100,'mps')
gaussian=[]
for s in range(3):
    gen=torch.Generator().manual_seed(771000+s)
    gaussian.append([torch.randn(p.shape[1:],generator=gen)*math.sqrt(v) for p,v in zip(bank.p,bank.prior_vars)])
for j in range(6):
    old=state['params'][j].reshape(3,oldK,*state['params'][j].shape[1:]);vals=[]
    for query in range(2):
        for s in range(3):
            for c in cfg:
                i=next(i for i,oc in enumerate(oldcs) if oc['name']==c['source_name'])
                vals.append(old[s,i] if c['start']=='uniform_N100' else gaussian[s][j])
    bank.p[j]=torch.stack(vals).to('mps')
bank.init=[p.clone() for p in bank.p];bank.new_task()
tasks=[db.task_data(data,3,K,'permuted',930000+q) for q in range(2)]
tx,ty,ex,ey=[np.concatenate([d[j] for d in tasks]) for j in range(4)]
rng=[np.random.default_rng(940000+q) for q in range(2)];orders=[None,None]
torch.manual_seed(1001001);torch.mps.manual_seed(1001002)
rows=[];first_loss=np.full(bank.n,-1,dtype=int);first_acc=first_loss.copy();start=time.perf_counter()
print(json.dumps(dict(event='start',models=bank.n,cap=626,max_attempts=budget)),flush=True)
with torch.inference_mode():
    for step in range(budget+1):
        if (step<=1024 and step%16==0) or step%256==0 or step in [625,626,budget]:
            ev=db.evaluate(bank,ex,ey)
            ll=np.asarray(ev['loss']);aa=np.asarray(ev['accuracy'])
            first_loss[(first_loss<0)&(ll<=.5)]=step;first_acc[(first_acc<0)&(aa>=.8)]=step
            rows.append(dict(step=step,optimization_time=.01*step,**ev,
                             accepted_count=bank.accepts.cpu().tolist(),forced_count=bank.overrides.cpu().tolist()))
            if step==625:assert bank.overrides.sum().item()==0
        if step%4096==0:
            (out/'queries.json').write_text(json.dumps(rows))
            print(json.dumps(dict(event='progress',attempts=step,seconds=round(time.perf_counter()-start,1),accuracy=np.array(ev['accuracy']).reshape(S,K).mean(0).tolist(),accepted=bank.accepts.cpu().numpy().reshape(S,K).sum(0).tolist())),flush=True)
        if step==budget:break
        allidx=[];allcoins=[]
        for q in range(2):
            idx,orders[q]=h.shuffled_batch_indices(rng[q],3,10000,16,step,orders[q])
            allidx.append(idx);allcoins.append(rng[q].random(3))
        x,y=h.batch(tx,ty,np.concatenate(allidx),K,'mps')
        coin=torch.tensor(np.repeat(np.concatenate(allcoins),K),dtype=torch.float32,device='mps')
        bank.step(x,y,coin)
torch.mps.synchronize();finite=all(torch.isfinite(p).all().item() for p in bank.p);assert finite
torch.save(dict(params=[p.cpu() for p in bank.p],initial=[p.cpu() for p in bank.init]),out/'checkpoint.pt')
(out/'queries.json').write_text(json.dumps(rows))
completion=dict(completed=True,all_finite=finite,seconds=time.perf_counter()-start,
                first_observed_loss_hit=first_loss.tolist(),first_observed_accuracy_hit=first_acc.tolist(),max_attempts=budget)
(out/'completion.json').write_text(json.dumps(completion,indent=2));print(json.dumps(completion),flush=True)
