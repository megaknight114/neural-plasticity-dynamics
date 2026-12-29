"""Exploratory continual MNIST screen; all acceptance rules are HEURISTICS.

Vectorized independent MLPs, paired histories across methods, independent probes.
This is an adaptation of public benchmark protocols, not a published-score replay.
"""
import argparse, copy, gzip, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent

def configs():
    c = [dict(name=f'sgd_{lr:g}', kind='sgd', lr=lr) for lr in [.003,.01,.03,.1]]
    c += [dict(name=f'adam_{lr:g}', kind='adam', lr=lr) for lr in [.0003,.001]]
    c += [dict(name=f'l2init_{v:g}',kind='l2init',lr=.03,reg=v) for v in [.001,.01]]
    c += [dict(name='l2_0.001',kind='l2',lr=.03,reg=.001)]
    c += [dict(name=f'snp_{v:g}',kind='snp',lr=.03,shrink=v,noise=.001) for v in [.0001,.001]]
    c += [dict(name='noise_only',kind='noise',lr=.03,noise=.001)]
    # Core family 1: remove the second-order radial increment introduced by GD.
    c += [dict(name=f'gf_radial_{v:g}',kind='gf_radial',lr=.03,correction=v) for v in [.25,.5,1.]]
    # Core family 2: restore GF neuron-balance quantities without changing predictions.
    for period,sweeps in [(1,1),(1,4),(16,4)]:
        c += [dict(name=f'gf_balance_p{period}_s{sweeps}',kind='gf_balance',lr=.03,period=period,sweeps=sweeps)]
    # Core family 3: reference-potential acceptance inspired by detailed balance.
    # No proposal-density ratio is available: deliberately not called MH.
    for beta in [100.,1000.,10000.]:
        for cap in [0,16]:
            c += [dict(name=f'gate_norm_{beta:g}_cap{cap}',kind='gate_norm',lr=.03,beta=beta,cap=cap)]
    c += [dict(name=f'gate_balance_{v:g}_cap16',kind='gate_balance',lr=.03,beta=v,cap=16) for v in [1.,10.,100.]]
    c += [dict(name=f'gate_backoff_{v:g}',kind='gate_norm',lr=.03,beta=v,cap=16,backoff=.125) for v in [1000.,10000.]]
    c += [dict(name=f'random_accept_{v:g}',kind='random_accept',lr=.03,accept=v) for v in [.5,.9]]
    c += [dict(name='reset_each_task',kind='reset',lr=.03)]
    return c

def load_data():
    def arr(name,offset):
        return np.frombuffer(gzip.decompress((HERE/'data'/name).read_bytes()),dtype=np.uint8,offset=offset).copy()
    x=arr('train-images-idx3-ubyte.gz',16).reshape(-1,784).astype('float32')/255
    y=arr('train-labels-idx1-ubyte.gz',8).astype('int64')
    xt=arr('t10k-images-idx3-ubyte.gz',16).reshape(-1,784).astype('float32')/255
    yt=arr('t10k-labels-idx1-ubyte.gz',8).astype('int64')
    assert len(x)==60000 and len(xt)==10000
    return x,y,xt,yt

def forward(p,x):
    h1=(x.bmm(p[0])+p[1][:,None,:]).relu()
    h2=(h1.bmm(p[2])+p[3][:,None,:]).relu()
    z=h2.bmm(p[4])+p[5][:,None,:]
    return z,h1,h2

def gradients(p,x,y):
    z,h1,h2=forward(p,x)
    d=z.softmax(-1)
    d.scatter_add_(-1,y[:,:,None],-torch.ones_like(y[:,:,None],dtype=x.dtype))
    d=d/x.shape[1]
    g4=h2.transpose(1,2).bmm(d);g5=d.sum(1)
    d2=d.bmm(p[4].transpose(1,2))*(h2>0)
    g2=h1.transpose(1,2).bmm(d2);g3=d2.sum(1)
    d1=d2.bmm(p[2].transpose(1,2))*(h1>0)
    g0=x.transpose(1,2).bmm(d1);g1=d1.sum(1)
    loss=(z.logsumexp(-1)-z.gather(-1,y[:,:,None]).squeeze(-1)).mean(1)
    return [g0,g1,g2,g3,g4,g5],loss

class Bank:
    def __init__(self,cfg,seeds,width,device):
        self.cfg=cfg;self.S=seeds;self.K=len(cfg);self.n=seeds*self.K;self.device=device
        self.kind=[c['kind'] for _ in range(seeds) for c in cfg]
        self.p=[]
        for k,(din,dout) in enumerate([(784,width),(width,width),(width,10)]):
            vals=[]
            for s in range(seeds):
                rng=np.random.default_rng(70000+100*s+k)
                w=rng.normal(size=(din,dout)).astype('float32')*math.sqrt((2 if k<2 else 1)/din)
                vals.append(np.repeat(w[None],self.K,axis=0))
            self.p.extend([torch.from_numpy(np.concatenate(vals)).to(device),torch.zeros(self.n,dout,device=device)])
        self.init=[p.clone() for p in self.p]
        self.scale={j:self.init[j].square().sum((1,2)).clamp_min(1e-8) for j in [0,2,4]}
        self.balance0=[self.balance(j,self.init) for j in [0,2]]
        self.balance_scale=[self.init[j].square().sum(1)+self.init[j+1].square()+self.init[j+2].square().sum(2) for j in [0,2]]
        self.m=[torch.zeros_like(p) for p in self.p];self.v=[torch.zeros_like(p) for p in self.p]
        self.age=torch.zeros(self.n,device=device)
        self.c=torch.zeros(self.n,dtype=torch.long,device=device)
        self.accepts=torch.zeros(self.n,device=device);self.overrides=self.accepts.clone()
        self.steps=0
        def values(key,default):return torch.tensor([float(c.get(key,default)) for _ in range(seeds) for c in cfg],device=device)
        self.lr=values('lr',.03);self.reg=values('reg',0);self.beta=values('beta',0)
        self.cap=values('cap',0);self.radius=values('radius',1);self.shrink=values('shrink',0)
        self.noise=values('noise',0);self.aprob=values('accept',1)
        self.correction=values('correction',0);self.backoff=values('backoff',1)
        self.ids={k:torch.tensor([i for i,x in enumerate(self.kind) if x==k],dtype=torch.long,device=device) for k in set(self.kind)}
        self.reg_origin=torch.tensor([x=='l2' for x in self.kind],device=device)
        self.gate=torch.tensor([x in ['gate_init','gate_norm','gate_balance'] for x in self.kind],device=device)
        self.norm_gate=torch.tensor([x=='gate_norm' for x in self.kind],device=device)
        self.balance_gate=torch.tensor([x=='gate_balance' for x in self.kind],device=device)
        self.random_gate=torch.tensor([x=='random_accept' for x in self.kind],device=device)
        self.noise_ids=torch.tensor([i for i,x in enumerate(self.kind) if x in ['snp','noise','l2init_noise']],dtype=torch.long,device=device)

    def new_task(self):
        self.c.zero_()
        ids=self.ids.get('reset',[])
        for j in range(6):
            self.p[j][ids]=self.init[j][ids];self.m[j][ids]=0;self.v[j][ids]=0
        self.age[ids]=0

    def energy(self,ps):
        ei=sum((ps[j]-self.init[j]).square().sum((1,2))/self.scale[j] for j in [0,2,4])/3
        en=sum(ps[j].square().sum((1,2))/self.scale[j] for j in [0,2,4])/3
        eb=self.balance_error(ps)
        return torch.where(self.balance_gate,eb,torch.where(self.norm_gate,en,ei))

    @staticmethod
    def balance(j,ps):
        return ps[j].square().sum(1)+ps[j+1].square()-ps[j+2].square().sum(2)

    def balance_error(self,ps):
        return sum(((self.balance(j,ps)-self.balance0[q])/self.balance_scale[q].clamp_min(1e-12)).square().mean(1) for q,j in enumerate([0,2]))/2

    def repair_balance(self,ids,sweeps):
        for _ in range(sweeps):
            for q,j in enumerate([0,2]):
                inc=self.p[j][ids].square().sum(1)+self.p[j+1][ids].square()
                out=self.p[j+2][ids].square().sum(2)
                d=self.balance0[q][ids]
                root=(d.square()+4*inc*out).sqrt()
                sq=torch.where(d>=0,(d+root)/(2*inc.clamp_min(1e-20)),2*out/(root-d).clamp_min(1e-20))
                scale=sq.clamp(1e-8,1e8).sqrt()
                self.p[j][ids]*=scale[:,None,:]
                self.p[j+1][ids]*=scale
                self.p[j+2][ids]/=scale[:,:,None]

    def step(self,x,y,coin):
        g,loss=gradients(self.p,x,y);self.age+=1
        proposed=[];aid=self.ids.get('adam',[])
        for j in range(6):
            shape=(-1,)+(1,)*(self.p[j].ndim-1)
            origin=torch.where(self.reg_origin.reshape(shape),torch.zeros_like(self.p[j]),self.init[j])
            grad=g[j]+self.reg.reshape(shape)*(self.p[j]-origin)
            cand=self.p[j]-self.lr.reshape(shape)*grad
            if len(aid):
                self.m[j][aid]=.9*self.m[j][aid]+.1*g[j][aid]
                self.v[j][aid]=.999*self.v[j][aid]+.001*g[j][aid].square()
                mh=self.m[j][aid]/(1-.9**self.age[aid]).reshape(shape)
                vh=self.v[j][aid]/(1-.999**self.age[aid]).reshape(shape)
                cand[aid]=self.p[j][aid]-self.lr[aid].reshape(shape)*mh/(vh.sqrt()+1e-8)
            if j%2==0:
                norm2=cand.square().sum((1,2)).clamp_min(1e-20)
                squared_step=(cand-self.p[j]).square().sum((1,2))
                factor=((norm2-self.correction*squared_step).clamp_min(1e-20)/norm2).sqrt()
                cand=cand*factor[:,None,None]
            proposed.append(cand)
        delta=self.energy(proposed)-self.energy(self.p)
        alpha=torch.where(self.gate,torch.exp((-self.beta*delta).clamp(max=0)),torch.ones_like(delta))
        alpha=torch.where(self.random_gate,self.aprob,alpha)
        original=coin<alpha;force=self.gate&(self.cap>0)&(self.c>=self.cap-1)
        accepted=original|force
        self.overrides+=(force&~original);self.accepts+=accepted
        self.c=torch.where(accepted,torch.zeros_like(self.c),self.c+1)
        for j in range(6):
            shape=(-1,)+(1,)*(self.p[j].ndim-1)
            fraction=torch.where(force&~original,self.backoff,torch.ones_like(alpha))
            proposed[j]=self.p[j]+fraction.reshape(shape)*(proposed[j]-self.p[j])
            self.p[j]=torch.where(accepted.reshape(shape),proposed[j],self.p[j])
            ni=self.noise_ids
            if len(ni):
                std=math.sqrt((2 if j<4 else 1)/self.p[j].shape[1]) if j%2==0 else 0.
                self.p[j][ni]=(1-self.shrink[ni]).reshape(shape)*self.p[j][ni]+self.noise[ni].reshape(shape)*std*torch.randn_like(self.p[j][ni])
            if j%2==0:
                for kind in ['norm_cap','init_ball']:
                    ids=self.ids.get(kind,[])
                    if len(ids):
                        center=self.init[j][ids] if kind=='init_ball' else torch.zeros_like(self.p[j][ids])
                        diff=self.p[j][ids]-center
                        norm=diff.square().sum((1,2)).sqrt().clamp_min(1e-12)
                        ratio=(self.radius[ids]*self.scale[j][ids].sqrt()/norm).clamp(max=1)
                        self.p[j][ids]=center+diff*ratio[:,None,None]
        self.steps+=1
        for ci,cfg in enumerate(self.cfg):
            if cfg['kind']=='gf_balance' and self.steps%cfg['period']==0:
                ids=torch.arange(ci,self.n,self.K,device=self.device)
                self.repair_balance(ids,cfg['sweeps'])
        return loss

def task_data(data,S,K,mode,seed,train_n=10000):
    x,y,xt,yt=data;rng=np.random.default_rng(seed)
    xs=[];ys=[];xes=[];yes=[]
    # Sample task law independently for every task including task zero.
    for s in range(S):
        if mode=='permuted':
            perm=rng.permutation(784)
            xs.append(x[:train_n,perm]);ys.append(y[:train_n])
            xes.append(xt[:512,perm]);yes.append(yt[:512])
        else:
            # Random-label benchmark evaluates fitting the fixed random-label dataset.
            labels=rng.permutation(y[:1200])
            xs.append(x[:1200]);ys.append(labels)
            xes.append(x[:512]);yes.append(labels[:512])
    return np.stack(xs),np.stack(ys),np.stack(xes),np.stack(yes)

def batch(tx,ty,idx,K,device):
    S=tx.shape[0];x=tx[np.arange(S)[:,None],idx];y=ty[np.arange(S)[:,None],idx]
    x=torch.from_numpy(x).to(device).repeat_interleave(K,dim=0)
    y=torch.from_numpy(y).to(device).repeat_interleave(K,dim=0)
    return x,y

def shuffled_batch_indices(rng,S,size,batch_size,step,order):
    # Official benchmark samples each selected task dataset without replacement
    # within an epoch; do not silently substitute IID with-replacement batches.
    pos=(step*batch_size)%size
    if pos==0:order=np.stack([rng.permutation(size) for _ in range(S)])
    assert pos+batch_size<=size,'Choose task subset divisible by batch size'
    return order[:,pos:pos+batch_size],order

def evaluate(bank,tx,ty):
    ls=[];acs=[];ds=[]
    for lo in range(0,tx.shape[1],128):
        idx=np.tile(np.arange(lo,min(lo+128,tx.shape[1])),(bank.S,1))
        x,y=batch(tx,ty,idx,bank.K,bank.device)
        z,h1,h2=forward(bank.p,x)
        ls.append((z.logsumexp(-1)-z.gather(-1,y[:,:,None]).squeeze(-1)).sum(1))
        acs.append((z.argmax(-1)==y).float().sum(1))
        ds.append(torch.cat([h1,h2],dim=-1).amax(1)>0)
    loss=(sum(ls)/tx.shape[1]).cpu().numpy()
    acc=(sum(acs)/tx.shape[1]).cpu().numpy()
    dead=(1-torch.stack(ds).any(0).float().mean(1)).cpu().numpy()
    return dict(loss=loss.tolist(),accuracy=acc.tolist(),dead_fraction=dead.tolist(),balance_rms=bank.balance_error(bank.p).sqrt().cpu().tolist(),weight_energy=(sum(bank.p[j].square().sum((1,2))/bank.scale[j] for j in [0,2,4])/3).cpu().tolist())

def check():
    torch.manual_seed(1);b=Bank(configs(),1,8,'cpu')
    x=torch.randn(b.n,5,784);y=torch.randint(0,10,(b.n,5))
    g,_=gradients(b.p,x,y)
    ps=[p.clone().requires_grad_() for p in b.p]
    z,_,_=forward(ps,x)
    loss=torch.nn.functional.cross_entropy(z.reshape(-1,10),y.reshape(-1),reduction='sum')/5
    loss.backward()
    errors=[float((a-p.grad).abs().max()) for a,p in zip(g,ps)]
    assert max(errors)<3e-6,errors
    old=[p.clone() for p in b.p];b.new_task()
    b.step(x,y,torch.ones(b.n)*.2)
    i=next(i for i,c in enumerate(b.cfg) if c['name']=='sgd_0.03')
    for j in range(6):assert torch.allclose(b.p[j][i],old[j][i]-.03*g[j][i],atol=1e-7)
    i=next(i for i,c in enumerate(b.cfg) if c['name']=='adam_0.001')
    pp=[torch.nn.Parameter(p[i].clone()) for p in old]
    opt=torch.optim.Adam(pp,lr=.001)
    for p,gg in zip(pp,g):p.grad=gg[i].clone()
    opt.step()
    for j in range(6):assert torch.allclose(b.p[j][i],pp[j],atol=2e-7)
    # A zero-temperature acceptance cap must accept on the 16th attempt.
    b=Bank([dict(name='test',kind='gate_init',lr=.03,beta=1e12,cap=16)],1,8,'cpu')
    p0=[p.clone() for p in b.p]
    for _ in range(15):b.step(x[:1],y[:1],torch.ones(1)*.9)
    assert all(torch.equal(a,p) for a,p in zip(p0,b.p))
    b.step(x[:1],y[:1],torch.ones(1)*.9)
    assert b.accepts.item()==1 and b.overrides.item()==1 and b.c.item()==0
    b=Bank([dict(name='balance',kind='gf_balance',lr=.03,period=1,sweeps=4)],1,8,'cpu')
    b.p[0]*=1.5;b.p[2]*=.8
    z0=forward(b.p,x[:1])[0].clone();before=b.balance_error(b.p).item()
    b.repair_balance(torch.tensor([0]),20)
    z1=forward(b.p,x[:1])[0];after=b.balance_error(b.p).item()
    assert torch.allclose(z0,z1,atol=2e-5,rtol=2e-5)
    assert after<before*1e-4,(before,after)
    # Exactly quantify the GD defect for a positively homogeneous ReLU neuron.
    b=Bank([dict(name='sgd',kind='sgd',lr=.03)],1,8,'cpu')
    gg,_=gradients(b.p,x[:1],y[:1]);new=[p-.03*g for p,g in zip(b.p,gg)]
    defect_errors=[]
    for j in [0,2]:
        pred=.03**2*(gg[j].square().sum(1)+gg[j+1].square()-gg[j+2].square().sum(2))
        err=(b.balance(j,new)-b.balance(j,b.p)-pred).abs().max().item()
        defect_errors.append(err);assert err<2e-6,err
    return dict(manual_gradient_max_errors=errors,sgd=True,adam=True,cap_and_rejection=True,function_preserving_balance=True,balance_defect_errors=defect_errors)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['permuted','random_labels'],default='permuted')
    ap.add_argument('--tasks',type=int,default=100);ap.add_argument('--steps',type=int,default=128)
    ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--width',type=int,default=64)
    ap.add_argument('--batch',type=int,default=32);ap.add_argument('--device',default='mps')
    ap.add_argument('--probe-steps',type=int,default=256)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--check-only',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    checks=check();(args.out/'validation.json').write_text(json.dumps(checks,indent=2))
    if args.check_only:print(checks);return
    cfg=configs();data=load_data();bank=Bank(cfg,args.seeds,args.width,args.device)
    metadata=dict(args=vars(args)|{'out':str(args.out)},configs=cfg,torch=torch.__version__,source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),note='Heuristic screen; adapted protocol, not exact MH or formal benchmark reproduction')
    (args.out/'run.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(dict(event='start',models=bank.n,configs=len(cfg),mode=args.mode)),flush=True)
    history=[];probes=[];rng=np.random.default_rng(880021)
    torch.manual_seed(880022);torch.mps.manual_seed(880023)
    start=time.perf_counter()
    checkpoints=sorted(set([0,min(10,args.tasks),min(30,args.tasks),args.tasks]))
    def probe(N):
        cpu_state=torch.get_rng_state();mps_state=torch.mps.get_rng_state()
        # Same independent probe tasks at every checkpoint; probes never mutate history.
        for query in range(2):
            qb=copy.deepcopy(bank);qb.new_task()
            torch.manual_seed(910000+query);torch.mps.manual_seed(920000+query)
            tx,ty,ex,ey=task_data(data,args.seeds,len(cfg),args.mode,930000+query)
            qr=np.random.default_rng(940000+query)
            order=None
            for qstep in range(args.probe_steps+1):
                if qstep%16==0 or qstep==args.probe_steps:
                    ev=evaluate(qb,ex,ey)
                    probes.append(dict(history=N,query=query,step=qstep,**ev))
                if qstep==args.probe_steps:break
                idx,order=shuffled_batch_indices(qr,args.seeds,tx.shape[1],args.batch,qstep,order)
                x,y=batch(tx,ty,idx,len(cfg),args.device)
                coin=torch.tensor(np.repeat(qr.random(args.seeds),len(cfg)),dtype=torch.float32,device=args.device)
                qb.step(x,y,coin)
        torch.set_rng_state(cpu_state);torch.mps.set_rng_state(mps_state)
        (args.out/'probes.json').write_text(json.dumps(probes))
        print(json.dumps(dict(event='probe_complete',N=N,seconds=round(time.perf_counter()-start,1))),flush=True)
    with torch.inference_mode():
        probe(0)
        for task in range(args.tasks):
            bank.new_task();tx,ty,ex,ey=task_data(data,args.seeds,len(cfg),args.mode,100000+task)
            losses=[];order=None
            for step in range(args.steps):
                idx,order=shuffled_batch_indices(rng,args.seeds,tx.shape[1],args.batch,step,order)
                x,y=batch(tx,ty,idx,len(cfg),args.device)
                coin=torch.tensor(np.repeat(rng.random(args.seeds),len(cfg)),dtype=torch.float32,device=args.device)
                losses.append(bank.step(x,y,coin))
            ev=evaluate(bank,ex,ey)
            history.append(dict(N=task+1,**ev,mean_training_loss=torch.stack(losses).mean(0).cpu().tolist(),accepted_fraction=(bank.accepts/bank.steps).cpu().tolist(),override_fraction=(bank.overrides/bank.steps).cpu().tolist()))
            (args.out/'history.json').write_text(json.dumps(history))
            if task+1 in checkpoints:probe(task+1)
            if (task+1)%10==0:
                print(json.dumps(dict(event='history',N=task+1,seconds=round(time.perf_counter()-start,1))),flush=True)
        torch.mps.synchronize()
        torch.save(dict(params=[p.cpu() for p in bank.p],init=[p.cpu() for p in bank.init],moment1=[p.cpu() for p in bank.m],moment2=[p.cpu() for p in bank.v],age=bank.age.cpu()),args.out/'final_checkpoint.pt')
        result=dict(completed=True,seconds=time.perf_counter()-start,history_tasks=args.tasks,models=bank.n,configs=len(cfg),all_finite=all(torch.isfinite(p).all().item() for p in bank.p))
        (args.out/'completion.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
