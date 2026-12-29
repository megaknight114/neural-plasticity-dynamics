import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);args=ap.parse_args();p=args.run
meta=json.loads((p/'run.json').read_text());cs=meta['configs'];S=meta['args']['seeds'];K=len(cs)
hist=json.loads((p/'history.json').read_text());probes=json.loads((p/'probes.json').read_text());N=hist[-1]['N']
complete=json.loads((p/'completion.json').read_text()) if (p/'completion.json').exists() else None
lastN=max(r['history'] for r in probes)
def model_array(r,key):return np.asarray(r[key]).reshape(S,K)
def query_score(n,kind,budget=512):
    v=np.zeros((S,K))
    for i,c in enumerate(cs):
        cost=2 if c['kind']=='flux' and kind=='grad' else 1
        eligible=[r for r in probes if r['history']==n and r['step']*cost<=budget]
        step=max(r['step'] for r in eligible)
        v[:,i]=np.stack([model_array(r,'accuracy')[:,i] for r in eligible if r['step']==step]).mean(0)
    return v
q0=query_score(0,'grad');ql=query_score(lastN,'grad');qa=query_score(lastN,'attempt',625)
late=np.stack([model_array(r,'accuracy') for r in hist[-10:]]).mean(0)
accept=model_array(hist[-1],'accepted_fraction');force=model_array(hist[-1],'override_fraction')
rows=[]
for i,c in enumerate(cs):
    rows.append(dict(name=c['name'],role=c['role'],kind=c['kind'],history_completed=N,query_history=lastN,initial_query_acc_at512grad=float(q0[:,i].mean()),late_query_acc_at512grad=float(ql[:,i].mean()),late_query_acc_at625attempt=float(qa[:,i].mean()),late_current_task_acc=float(late[:,i].mean()),accept_fraction=float(accept[:,i].mean()),force_fraction=float(force[:,i].mean()),late_query_seed_means=ql[:,i].tolist()))
(p/'summary.json').write_text(json.dumps(rows,indent=2))
with (p/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
groups=[g for g in ['sgd','l2init','snp','energy','flux','layer','neuron'] if any(c['kind']==g for c in cs)];selected={g:max([i for i,c in enumerate(cs) if c['kind']==g],key=lambda i:ql[:,i].mean()) for g in groups}
colors=dict(sgd='#333333',l2init='#3b83bd',snp='#8d5fa6',energy='#d66b2c',flux='#2b9b83',layer='#cb3c6f',neuron='#9b870c')
fig,axs=plt.subplots(2,2,figsize=(12,8.2))
for g,i in selected.items():
    t=np.array([r['N'] for r in hist]);v=np.stack([model_array(r,'accuracy')[:,i] for r in hist]).mean(1)
    window=min(5,len(v));sm=np.convolve(v,np.ones(window)/window,mode='valid')
    axs[0,0].plot(t[window-1:],100*sm,label=cs[i]['name'],color=colors[g])
    rs=[r for r in probes if r['history']==lastN]
    steps=sorted(set(r['step'] for r in rs));cost=2 if g=='flux' else 1
    vals=[np.stack([model_array(r,'accuracy')[:,i] for r in rs if r['step']==s]).mean() for s in steps]
    axs[0,1].plot(np.array(steps)*cost,np.array(vals)*100,color=colors[g])
    xx=sorted(set(r['history'] for r in probes))
    yy=[query_score(n,'grad')[:,i].mean()*100 for n in xx]
    axs[1,0].plot(xx,yy,'o-',color=colors[g])
for g in groups:
    ids=[i for i,c in enumerate(cs) if c['kind']==g]
    axs[1,1].scatter(q0[:,ids].mean(0)*100,ql[:,ids].mean(0)*100,label=g,color=colors[g],alpha=.8)
axs[0,0].set(title='Current-task accuracy (5-task smoothing)',xlabel='Historical tasks',ylabel='Test accuracy (%)')
axs[0,0].legend(fontsize=7,loc='lower right')
axs[0,1].set(title=f'Independent new task after N={lastN}',xlabel='Gradient evaluations in query',ylabel='Test accuracy (%)',xlim=(0,512))
axs[1,0].set(title='New-task accuracy within 512 gradient evaluations',xlabel='Historical tasks',ylabel='Test accuracy (%)')
axs[1,1].set(title='All registered configurations',xlabel='New-task accuracy at N=0 (%)',ylabel=f'New-task accuracy at N={lastN} (%)')
axs[1,1].legend(fontsize=8)
for a in axs.flat:a.grid(alpha=.2);a.set_ylim(0,100)
fig.suptitle(f'Permuted MNIST exploratory screen: {K} configurations, {S} paired seeds\nBest in each family selected on this screen; not held-out method validation',fontsize=11)
fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(p/'screen.png',dpi=170);fig.savefig(p/'screen.pdf');plt.close(fig)
bestbase=max([i for i,c in enumerate(cs) if c['role']=='literature_baseline'],key=lambda i:ql[:,i].mean())
bestcandidate=max([i for i,c in enumerate(cs) if c['role']=='candidate'],key=lambda i:ql[:,i].mean())
result=dict(complete=complete,query_history=lastN,best_literature=cs[bestbase]['name'],best_candidate=cs[bestcandidate]['name'],candidate_minus_best_literature_pp=float(100*(ql[:,bestcandidate]-ql[:,bestbase]).mean()),paired_seed_differences_pp=(100*(ql[:,bestcandidate]-ql[:,bestbase])).tolist(),selected=selected)
(p/'comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
