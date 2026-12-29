"""Detailed-balance-inspired candidates, official-literature baselines only.

Untruncated, untempered Gaussian-proposal MH has a computable exact conditional
minibatch ratio; all energy-only, tempered and capped variants are heuristics.
The reference Gaussian is fixed, NOT a posterior for the current task.
"""
import math, sys
from types import SimpleNamespace
import numpy as np
import torch
import screen as harness
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'L2_Init_official'))
from nets.mlp import MLP
from agents.agents import BaseAgent,L2InitAgent,ShrinkAndPerturbAgent
original_load=harness.load_data

def load_data():
    x,y,xt,yt=original_load()
    return 2*x-1,y,2*xt-1,yt

def task_data(data,S,K,mode,seed,train_n=10000):
    assert mode=='permuted'
    x,y,xt,yt=data;rng=np.random.default_rng(seed)
    xs=[];ys=[];xes=[];yes=[]
    for s in range(S):
        perm=rng.permutation(784)
        idx=rng.permutation(len(x))[:train_n]
        testidx=np.random.default_rng(65000+s).permutation(len(xt))[:1000]
        xs.append(x[idx][:,perm]);ys.append(y[idx])
        xes.append(xt[testidx][:,perm]);yes.append(yt[testidx])
    return np.stack(xs),np.stack(ys),np.stack(xes),np.stack(yes)

def configs():
    out=[]
    for lr in [.01,.001]:
        out.append(dict(name=f'SGD_lr{lr}',kind='sgd',lr=lr,role='literature_baseline'))
        for reg in [.01,.001,.0001,.00001]:
            out.append(dict(name=f'L2Init_lr{lr}_l{reg}',kind='l2init',lr=lr,reg=reg,role='literature_baseline'))
        for shrink in [.001,.0001]:
            for noise in [.001,.0001]:
                out.append(dict(name=f'SP_lr{lr}_s{shrink}_n{noise}',kind='snp',lr=lr,shrink=shrink,noise=noise,role='literature_baseline'))
    for beta in [.01,.1,1.]:
        for cap in [0,16]:
            out.append(dict(name=f'EnergyGate_b{beta}_cap{cap}',kind='energy',lr=.01,beta=beta,cap=cap,role='candidate',exact=False))
    for noise in [1.,10.]:
        for temper in ['exact','sqrt_dim','dim']:
            for cap in [0,16]:
                out.append(dict(name=f'FluxGate_n{noise}_{temper}_cap{cap}',kind='flux',lr=.01,noise_multiplier=noise,temper=temper,cap=cap,role='candidate',exact=temper=='exact' and cap==0))
    return out

def extract(model):
    p=[]
    for layer in [model.input_layer,model.fc2,model.output_layer]:
        p.extend([layer.weight.detach().T.clone(),layer.bias.detach().clone()])
    return p

class Bank:
    def __init__(self,cfg,seeds,width,device):
        self.cfg=cfg;self.S=seeds;self.K=len(cfg);self.n=seeds*self.K;self.device=device
        self.p=[];models=[]
        for s in range(seeds):
            torch.manual_seed(70000+s)
            models.append(extract(MLP(input_size=784,num_hidden=2,hidden_size=width,num_classes=10,init_type='default')))
        for j in range(6):self.p.append(torch.stack([models[s][j] for s in range(seeds) for _ in cfg]).to(device))
        self.init=[p.clone() for p in self.p]
        self.m=[torch.zeros_like(p) for p in self.p];self.v=[torch.zeros_like(p) for p in self.p]
        self.age=torch.zeros(self.n,device=device);self.c=torch.zeros(self.n,device=device)
        self.accepts=torch.zeros(self.n,device=device);self.overrides=self.accepts.clone();self.steps=0
        self.dim=sum(p[0].numel() for p in self.p)
        self.prior_vars=[1/(3*self.p[j//2*2].shape[1]) for j in range(6)]
        self.kind=[c['kind'] for _ in range(seeds) for c in cfg]
        def val(key,default):return torch.tensor([float(c.get(key,default)) for _ in range(seeds) for c in cfg],device=device)
        self.lr=val('lr',.01);self.reg=val('reg',0);self.beta=val('beta',1);self.cap=val('cap',0)
        self.shrink=val('shrink',0);self.noise=val('noise',0);self.mult=val('noise_multiplier',1)
        self.ids={k:torch.tensor([i for i,x in enumerate(self.kind) if x==k],dtype=torch.long,device=device) for k in set(self.kind)}
        self.temper=torch.tensor([1 if c.get('temper')=='exact' else 1/math.sqrt(self.dim) if c.get('temper')=='sqrt_dim' else 1/self.dim for _ in range(seeds) for c in cfg],device=device)
        self.grad_cost=torch.tensor([2 if x=='flux' else 1 for x in self.kind],device=device)
        self.log_ratio_sum=torch.zeros(self.n,device=device)

    def new_task(self):self.c.zero_()

    def potential(self,ps):
        return sum(p.square().flatten(1).sum(1)/(2*var) for p,var in zip(ps,self.prior_vars))

    def sigma(self,gg,ids):
        # State-dependent isotropic variance within each parameter tensor.
        return [self.mult[ids]*self.lr[ids]*(g.square().flatten(1).mean(1)+1e-12).sqrt() + .000001*math.sqrt(var) for g,var in zip(gg,self.prior_vars)]

    def step(self,x,y,coin):
        g,loss=harness.gradients(self.p,x,y)
        z=[]
        for j in range(6):
            sh=(-1,)+(1,)*(self.p[j].ndim-1)
            z.append(self.p[j]-self.lr.reshape(sh)*(g[j]+self.reg.reshape(sh)*(self.p[j]-self.init[j])))
        fi=self.ids.get('flux',[])
        if len(fi):
            gf=[gg[fi] for gg in g];sigf=self.sigma(gf,fi)
            forward_res=[]
            for j in range(6):
                sh=(-1,)+(1,)*(z[j].ndim-1)
                noise=torch.randn_like(z[j][fi])*sigf[j].reshape(sh)
                z[j][fi]+=noise;forward_res.append(noise)
            gr,_=harness.gradients([zz[fi] for zz in z],x[fi],y[fi]);sigr=self.sigma(gr,fi)
            logqrqf=torch.zeros(len(fi),device=self.device)
            for j in range(6):
                sh=(-1,)+(1,)*(z[j].ndim-1)
                reverse_res=self.p[j][fi]-z[j][fi]+self.lr[fi].reshape(sh)*gr[j]
                d=self.p[j][0].numel()
                logqrqf+=d*(sigf[j].log()-sigr[j].log())-.5*(reverse_res.square().flatten(1).sum(1)/sigr[j].square()-forward_res[j].square().flatten(1).sum(1)/sigf[j].square())
        # Difference-of-squares form avoids subtracting two large potentials.
        ratio=sum(((old-new)*(old+new)).flatten(1).sum(1)/(2*var) for old,new,var in zip(self.p,z,self.prior_vars))
        loga=torch.zeros(self.n,device=self.device)
        ei=self.ids.get('energy',[])
        if len(ei):loga[ei]=self.beta[ei]*ratio[ei]
        if len(fi):loga[fi]=self.temper[fi]*(ratio[fi]+logqrqf)
        loga=loga.clamp(max=0);self.log_ratio_sum+=loga
        original=coin.clamp_min(1e-30).log()<loga
        force=(self.cap>0)&(self.c>=self.cap-1)
        accepted=original|force
        self.accepts+=accepted;self.overrides+=force&~original
        self.c=torch.where(accepted,torch.zeros_like(self.c),self.c+1)
        si=self.ids.get('snp',[])
        for j in range(6):
            sh=(-1,)+(1,)*(z[j].ndim-1)
            self.p[j]=torch.where(accepted.reshape(sh),z[j],self.p[j])
            if len(si):
                # Same fresh-Linear initialization law as the official SP agent.
                bound=math.sqrt(3*self.prior_vars[j])
                if j%2==0:
                    fresh=(2*torch.rand(len(si),self.p[j].shape[2],self.p[j].shape[1],device=self.device)-1).transpose(1,2)*bound
                else:fresh=(2*torch.rand_like(self.p[j][si])-1)*bound
                self.p[j][si]=(1-self.shrink[si]).reshape(sh)*self.p[j][si]+self.noise[si].reshape(sh)*fresh
        self.steps+=1;self.age+=1
        return loss

def evaluate(bank,tx,ty):
    ls=[];acs=[]
    for lo in range(0,tx.shape[1],128):
        idx=np.tile(np.arange(lo,min(lo+128,tx.shape[1])),(bank.S,1))
        x,y=harness.batch(tx,ty,idx,bank.K,bank.device)
        z,_,_=harness.forward(bank.p,x)
        ls.append((z.logsumexp(-1)-z.gather(-1,y[:,:,None]).squeeze(-1)).sum(1))
        acs.append((z.argmax(-1)==y).float().sum(1))
    return dict(loss=(sum(ls)/tx.shape[1]).cpu().tolist(),accuracy=(sum(acs)/tx.shape[1]).cpu().tolist(),gradient_evals_per_attempt=bank.grad_cost.cpu().tolist(),reference_potential=bank.potential(bank.p).cpu().tolist(),mean_log_acceptance=(bank.log_ratio_sum/max(bank.steps,1)).cpu().tolist())

def check():
    torch.manual_seed(124);x=torch.randn(7,784);y=torch.randint(0,10,(7,))
    cfg=[dict(name='base',kind='sgd',lr=.01),dict(name='l2init',kind='l2init',lr=.01,reg=.001)]
    bank=Bank(cfg,1,100,'cpu')
    ctor=lambda:MLP(input_size=784,num_hidden=2,hidden_size=100,num_classes=10,init_type='default')
    errors=[]
    for i,cls in enumerate([BaseAgent,L2InitAgent]):
        torch.manual_seed(70000)
        kw={} if i==0 else dict(l2_weight=.001,sample_init_values=False)
        agent=cls(ctor,SimpleNamespace(name='SGD',lr=.01),torch.nn.CrossEntropyLoss(),'cpu',**kw)
        for j,p in enumerate(agent.model.parameters()):
            # Perturb away from init to actually test the regularizer.
            with torch.no_grad():p.add_(.002)
            bank.p[j][i]+= .002
        agent.step(x,y)
        if i==0: bank.step(x[None].repeat(2,1,1),y[None].repeat(2,1),torch.zeros(2))
        # For second agent rerun single arm from its corresponding perturbed start.
        if i==1:
            b2=Bank([cfg[1]],1,100,'cpu')
            for p in b2.p:p.add_(.002)
            b2.step(x[None],y[None],torch.zeros(1));actual=[p[0] for p in b2.p]
        else:actual=[p[i] for p in bank.p]
        expected=extract(agent.model)
        error=max((a-b).abs().max().item() for a,b in zip(actual,expected));errors.append(error)
        assert error<3e-7,error
    # Gaussian proposal algebra compared against torch.distributions in float64.
    old=torch.randn(4,6,dtype=torch.float64);new=torch.randn(4,6,dtype=torch.float64)
    g1=torch.randn_like(old);g2=torch.randn_like(new);s1=torch.rand(4,dtype=torch.float64)+.1;s2=torch.rand(4,dtype=torch.float64)+.1
    ratio=6*(s1.log()-s2.log())-.5*(((old-new+.01*g2)**2).sum(1)/s2.square()-((new-old+.01*g1)**2).sum(1)/s1.square())
    truth=torch.distributions.Normal(new-.01*g2,s2[:,None]).log_prob(old).sum(1)-torch.distributions.Normal(old-.01*g1,s1[:,None]).log_prob(new).sum(1)
    assert torch.allclose(ratio,truth,atol=1e-10)
    sp=Bank([dict(name='SP',kind='snp',lr=.01,shrink=.001,noise=.001)],1,100,'cpu')
    torch.manual_seed(70000)
    agent=ShrinkAndPerturbAgent(ctor,SimpleNamespace(name='SGD',lr=.01),torch.nn.CrossEntropyLoss(),'cpu',shrink=.001,perturb_scale=.001)
    torch.manual_seed(778899);sp.step(x[None],y[None],torch.zeros(1))
    torch.manual_seed(778899);agent.step(x,y)
    sp_error=max((p[0]-q).abs().max().item() for p,q in zip(sp.p,extract(agent.model)))
    assert sp_error<3e-7,sp_error
    return dict(official_base_l2init_max_errors=errors,official_SP_max_error=sp_error,proposal_ratio_max_error=(ratio-truth).abs().max().item(),official_commit='3f86d26ff06c20a39c556dfc43a3ecd844d5c55e')

if __name__=='__main__':
    harness.configs=configs;harness.Bank=Bank;harness.check=check;harness.evaluate=evaluate
    harness.load_data=load_data;harness.task_data=task_data
    harness.main()
