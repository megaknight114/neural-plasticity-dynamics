"""Long fresh-query check of the existing exact acceptance rule.

No new proposal family. Uniform starts reuse actual N=100 historical endpoints.
Gaussian starts match the reference and are fresh N=0 starts, not simulated N=100.
All rejection attempts count. The Gaussian stationary-law interpretation is
analytical and unconditional over initialization, not a fixed-start guarantee.
"""
import json, math, time, hashlib
from pathlib import Path
import numpy as np
import torch
import db_screen as db
h=db.harness
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'large_budget_exact'
OUT.mkdir(exist_ok=True)
S=3; BUDGET=65536; ETA=.01

class LoggedBank(db.Bank):
    def step(self,x,y,coin):
        g,loss=h.gradients(self.p,x,y)
        z=[p-self.lr.reshape((-1,)+(1,)*(p.ndim-1))*gg for p,gg in zip(self.p,g)]
        fi=self.ids.get('flux',[])
        gf=[gg[fi] for gg in g];sf=self.sigma(gf,fi);res=[]
        for j in range(6):
            shape=(-1,)+(1,)*(z[j].ndim-1)
            noise=torch.randn_like(z[j][fi])*sf[j].reshape(shape)
            z[j][fi]+=noise;res.append(noise)
        gr,_=h.gradients([zz[fi] for zz in z],x[fi],y[fi]);sr=self.sigma(gr,fi)
        logq=torch.zeros(len(fi),device=self.device)
        for j in range(6):
            shape=(-1,)+(1,)*(z[j].ndim-1)
            rr=self.p[j][fi]-z[j][fi]+self.lr[fi].reshape(shape)*gr[j]
            d=self.p[j][0].numel()
            logq+=d*(sf[j].log()-sr[j].log())-.5*(rr.square().flatten(1).sum(1)/sr[j].square()-res[j].square().flatten(1).sum(1)/sf[j].square())
        delta=sum(((a-b)*(a+b)).flatten(1).sum(1)/(2*v) for a,b,v in zip(self.p,z,self.prior_vars))
        la=torch.zeros(self.n,device=self.device)
        la[fi]=self.temper[fi]*(delta[fi]+logq)
        la=la.clamp(max=0)
        self.last_loga=la
        self.log_ratio_sum+=la
        if not hasattr(self,'max_loga'):
            self.max_loga=torch.full_like(la,-float('inf'))
            self.logsum_alpha=torch.full_like(la,-float('inf'))
        self.max_loga=torch.maximum(self.max_loga,la)
        self.logsum_alpha=torch.logaddexp(self.logsum_alpha,la)
        original=coin.clamp_min(1e-30).log()<la
        force=(self.cap>0)&(self.c>=self.cap-1)
        accepted=original|force
        self.accepts+=accepted;self.overrides+=force&~original
        self.c=torch.where(accepted,torch.zeros_like(self.c),self.c+1)
        for j in range(6):
            self.p[j]=torch.where(accepted.reshape((-1,)+(1,)*(z[j].ndim-1)),z[j],self.p[j])
        self.steps+=1;self.age+=1
        return loss

def parity_check():
    cfg=[dict(name='s',kind='sgd',lr=.01),dict(name='e',kind='flux',lr=.01,noise_multiplier=10.,temper='exact',cap=0),dict(name='r',kind='flux',lr=.01,noise_multiplier=1.,temper='dim',cap=16)]
    a=db.Bank(cfg,1,8,'cpu');b=LoggedBank(cfg,1,8,'cpu')
    x=torch.randn(3,16,784);y=torch.randint(0,10,(3,16));coin=torch.tensor([.3,.3,.3])
    torch.manual_seed(112233);a.step(x,y,coin)
    torch.manual_seed(112233);b.step(x,y,coin)
    err=max((aa-bb).abs().max().item() for aa,bb in zip(a.p,b.p))
    assert err==0 and torch.equal(a.accepts,b.accepts)
    assert torch.equal(a.log_ratio_sum,b.last_loga)
    return dict(existing_update_parity_max_error=err,log_acceptance_parity=True)

torch.set_num_threads(4)
source=ROOT/'pmnist_official_protocol'
oldmeta=json.loads((source/'run.json').read_text());oldcs=oldmeta['configs'];oldK=len(oldcs)
state=torch.load(source/'final_checkpoint.pt',map_location='cpu',weights_only=True)
names=['SGD_lr0.01','FluxGate_n1.0_exact_cap0','FluxGate_n10.0_exact_cap0','FluxGate_n1.0_dim_cap16']
cfg=[dict(next(c for c in oldcs if c['name']==n),name='uniform_N100__'+n,source_name=n,start='uniform_N100') for n in names]
cfg += [dict(next(c for c in oldcs if c['name']==n),name='gaussian_N0__'+n,source_name=n,start='gaussian_N0') for n in names[:3]]
K=len(cfg)
validation=parity_check()
registration=dict(configs=cfg,seeds=S,queries_per_seed=2,max_attempts=BUDGET,eta=ETA,max_optimization_time=BUDGET*ETA,
                  historical_endpoint_for_uniform=100,gaussian_history_simulated=False,
                  evaluation_loss_threshold=.5,evaluation_accuracy_threshold=.8,
                  evaluation_grid='every16 through1024, every256 thereafter, also625 and powers of2',
                  first_observed_hit_is_upper_bound_only=True,
                  selection='all two previously exact untempered uncapped proposals, existing SGD and relaxed-flux diagnostic',
                  source_checkpoint_sha256=hashlib.sha256((source/'final_checkpoint.pt').read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),validation=validation)
(OUT/'REGISTRATION.json').write_text(json.dumps(registration,indent=2))
data=db.load_data();results=[];final=[];start=time.perf_counter()
print(json.dumps(dict(event='started',configs=K,seeds=S,queries=2,max_attempts=BUDGET)),flush=True)
with torch.inference_mode():
    for query in range(2):
        bank=LoggedBank(cfg,S,100,'mps')
        gaussian=[]
        for s in range(S):
            gen=torch.Generator().manual_seed(771000+s)
            gaussian.append([torch.randn(p.shape[1:],generator=gen)*math.sqrt(v) for p,v in zip(bank.p,bank.prior_vars)])
        for j in range(6):
            old=state['params'][j].reshape(S,oldK,*state['params'][j].shape[1:])
            vals=[]
            for s in range(S):
                for c in cfg:
                    i=next(i for i,oc in enumerate(oldcs) if oc['name']==c['source_name'])
                    vals.append(old[s,i] if c['start']=='uniform_N100' else gaussian[s][j])
            bank.p[j]=torch.stack(vals).to('mps')
        initial=[p.clone() for p in bank.p]
        bank.init=[p.clone() for p in bank.p]
        bank.new_task();torch.manual_seed(980000+query);torch.mps.manual_seed(990000+query)
        tx,ty,ex,ey=db.task_data(data,S,K,'permuted',930000+query)
        rng=np.random.default_rng(940000+query);order=None
        first_loss=np.full(bank.n,-1,dtype=int);first_acc=first_loss.copy()
        for step in range(BUDGET+1):
            if (step<=1024 and step%16==0) or step%256==0 or step in [625,BUDGET]:
                ev=db.evaluate(bank,ex,ey)
                ll=np.array(ev['loss']);aa=np.array(ev['accuracy'])
                first_loss[(first_loss<0)&(ll<=.5)]=step
                first_acc[(first_acc<0)&(aa>=.8)]=step
                row=dict(query=query,step=step,optimization_time=step*ETA,**ev,
                         accepted_count=bank.accepts.cpu().tolist(),forced_count=bank.overrides.cpu().tolist(),
                         max_log_acceptance=bank.max_loga.cpu().tolist() if step else [None]*bank.n,
                         log_sum_conditional_acceptance=bank.logsum_alpha.cpu().tolist() if step else [None]*bank.n)
                results.append(row)
            if step%4096==0:
                (OUT/'queries.json').write_text(json.dumps(results))
                ac=np.asarray(ev['accuracy']).reshape(S,K).mean(0)*100
                acc=bank.accepts.cpu().numpy().reshape(S,K).sum(0)
                print(json.dumps(dict(event='progress',query=query,attempts=step,seconds=round(time.perf_counter()-start,1),accuracy=ac.tolist(),accepted_totals=acc.tolist())),flush=True)
            if step==BUDGET:break
            idx,order=h.shuffled_batch_indices(rng,S,tx.shape[1],16,step,order)
            x,y=h.batch(tx,ty,idx,K,'mps')
            coin=torch.tensor(np.repeat(rng.random(S),K),dtype=torch.float32,device='mps')
            bank.step(x,y,coin)
        finite=all(torch.isfinite(p).all().item() for p in bank.p)
        assert finite
        unchanged=torch.stack([(a==b).flatten(1).all(1) for a,b in zip(initial,bank.p)]).all(0).cpu().tolist()
        final.append(dict(query=query,all_finite=finite,unchanged_by_model=unchanged,
                          first_observed_loss_hit=first_loss.tolist(),first_observed_accuracy_hit=first_acc.tolist()))
        torch.save(dict(params=[p.cpu() for p in bank.p],initial=[p.cpu() for p in initial]),OUT/f'query_{query}_checkpoint.pt')
        (OUT/'query_completion.json').write_text(json.dumps(final,indent=2))
torch.mps.synchronize()
(OUT/'queries.json').write_text(json.dumps(results))
complete=dict(completed=True,max_attempts=BUDGET,query_runs=2,seeds=S,configs=K,seconds=time.perf_counter()-start,all_finite=True)
(OUT/'completion.json').write_text(json.dumps(complete,indent=2))
print(json.dumps(complete),flush=True)
