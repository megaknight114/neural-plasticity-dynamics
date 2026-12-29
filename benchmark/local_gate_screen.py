"""Local reference-density acceptance; heuristic, not exact MH.

Uses the same pinned official baseline model/protocol as db_screen. Baseline
trajectories are reused from pmnist_official_protocol, not redefined here.
"""
import torch
import db_screen as db
harness=db.harness

def configs():
    return [dict(name=f'Local_{group}_b{beta}_cap{cap}',kind=group,lr=.01,beta=beta,cap=cap,role='candidate',exact=False) for group in ['layer','neuron'] for beta in [.1,1.,10.] for cap in [0,16]]

class Bank(db.Bank):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.counters=[torch.zeros_like(self.p[j+1],dtype=torch.long) for j in [0,2,4]]
        self.islayer=torch.tensor([k=='layer' for k in self.kind],device=self.device)
        self.params_count=sum(p[0].numel() for p in self.p)

    def new_task(self):
        for c in self.counters:c.zero_()

    def step(self,x,y,coin):
        g,loss=harness.gradients(self.p,x,y)
        accepted_count=torch.zeros(self.n,device=self.device);forced_count=accepted_count.clone()
        logs=torch.zeros(self.n,device=self.device)
        for l,j in enumerate([0,2,4]):
            w,b=self.p[j],self.p[j+1]
            zw=w-self.lr[:,None,None]*g[j];zb=b-self.lr[:,None]*g[j+1]
            diff=((w-zw)*(w+zw)).sum(1)/(2*self.prior_vars[j])+(b-zb)*(b+zb)/(2*self.prior_vars[j+1])
            diff=torch.where(self.islayer[:,None],diff.sum(1,keepdim=True),diff)
            loga=(self.beta[:,None]*diff).clamp(max=0)
            u=torch.rand_like(loga)
            u=torch.where(self.islayer[:,None],u[:,:1],u)
            original=u.clamp_min(1e-30).log()<loga
            force=(self.cap[:,None]>0)&(self.counters[l]>=self.cap[:,None]-1)
            acc=original|force
            self.counters[l]=torch.where(acc,torch.zeros_like(self.counters[l]),self.counters[l]+1)
            self.p[j]=torch.where(acc[:,None,:],zw,w);self.p[j+1]=torch.where(acc,zb,b)
            count=w.shape[1]+1
            accepted_count+=acc.sum(1)*count;forced_count+=(force&~original).sum(1)*count
            logs+=loga.sum(1)*count
        self.accepts+=accepted_count/self.params_count;self.overrides+=forced_count/self.params_count
        self.log_ratio_sum+=logs/self.params_count;self.steps+=1;self.age+=1
        return loss

def check():
    base=db.check()
    cfg=[dict(name='noop',kind='neuron',lr=.01,beta=0,cap=0)]
    b=Bank(cfg,1,12,'cpu');x=torch.randn(1,7,784);y=torch.randint(0,10,(1,7))
    g,_=harness.gradients(b.p,x,y);expected=[p-.01*gg for p,gg in zip(b.p,g)]
    b.step(x,y,torch.zeros(1))
    err=max((p-q).abs().max().item() for p,q in zip(b.p,expected));assert err<1e-7
    assert abs(b.accepts.item()-1)<1e-7
    base['zero_gate_equals_sgd_max_error']=err
    return base

if __name__=='__main__':
    harness.configs=configs;harness.Bank=Bank;harness.check=check;harness.evaluate=db.evaluate
    harness.load_data=db.load_data;harness.task_data=db.task_data
    harness.main()
