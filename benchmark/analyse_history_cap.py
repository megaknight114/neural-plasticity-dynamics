import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent;p=root/'large_budget_history_cap'
meta=json.loads((p/'REGISTRATION.json').read_text());done=json.loads((p/'completion.json').read_text());assert done['completed']
cs=meta['configs'];K=len(cs);S=6;rs=json.loads((p/'queries.json').read_text());J=meta['max_attempts']
def val(step,key):return np.asarray(next(r for r in rs if r['step']==step)[key]).reshape(2,3,K)
assert val(625,'forced_count').sum()==0
table=[]
for i,c in enumerate(cs):
    accepted=val(J,'accepted_count')[:,:,i];forced=val(J,'forced_count')[:,:,i]
    loss_hits=np.asarray(done['first_observed_loss_hit']).reshape(2,3,K)[:,:,i]
    acc_hits=np.asarray(done['first_observed_accuracy_hit']).reshape(2,3,K)[:,:,i]
    table.append(dict(name=c['name'],start=c['start'],noise=c['noise_multiplier'],
        accuracy_625=float(val(625,'accuracy')[:,:,i].mean()),
        accuracy_65536=float(val(J,'accuracy')[:,:,i].mean()),
        loss_65536=float(val(J,'loss')[:,:,i].mean()),
        accepted_per_query=accepted.tolist(),forced_per_query=forced.tolist(),
        total_accepted=int(accepted.sum()),total_forced=int(forced.sum()),
        ordinary_accepted=int((accepted-forced).sum()),total_attempts=S*J,
        first_observed_loss_steps=loss_hits.tolist(),first_observed_accuracy_steps=acc_hits.tolist(),
        loss_hits=int((loss_hits>=0).sum()),accuracy_hits=int((acc_hits>=0).sum())))
(p/'summary.json').write_text(json.dumps(table,indent=2))
with (p/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
base=json.loads((root/'large_budget_exact/summary.json').read_text())
brs=json.loads((root/'large_budget_exact/queries.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(12,4.7))
steps=[r['step'] for r in rs]
for ax,start,bidx in zip(axs,['uniform_N100','gaussian_N0'],[0,4]):
    bs=sorted({r['step'] for r in brs})
    bval=[np.stack([np.asarray(r['accuracy']).reshape(3,7)[:,bidx] for r in brs if r['step']==s]).mean()*100 for s in bs]
    ax.plot(np.array(bs)*.01,bval,label='SGD',color='#333333')
    for i,c in enumerate(cs):
        if c['start']!=start:continue
        ax.plot(np.array(steps)*.01,[100*val(s,'accuracy')[:,:,i].mean() for s in steps],label=f'Exact ratio + cap626, noise {c["noise_multiplier"]:g}')
    ax.set(xlabel='Optimization time u = eta × attempts',ylabel='Test accuracy (%)',ylim=(0,100),title='Actual N=100 endpoints' if bidx==0 else 'Reference Gaussian N=0 starts')
    ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,J*.01)
    ax.set_xticks([0,1,10,100,J*.01],['0','1','10','100',f'{J*.01:g}'])
    ax.grid(alpha=.2);ax.legend(fontsize=8,loc='center right')
fig.suptitle('History-preserving task-reset cap: M=626 > historical task length625\nNo tempering; 3 initializations × 2 queries; all waiting counted',fontsize=11)
fig.tight_layout();fig.savefig(p/'history_cap.png',dpi=170);fig.savefig(p/'history_cap.pdf');plt.close(fig)
lines=['# 保留历史核的等待截断：M=626','',
       '同一算法在每个任务开始时将拒绝计数器置零；连续626次拒绝才强制执行一次提案。历史任务只有625次尝试，因此强制更新在历史阶段不可能发生。这是逐路径的历史核恒等，而非“很小的近似误差”。新任务没有625次的训练截止，能触发同一规则的强制更新。',
       '提案和完整接受比与先前严格版本相同，未作弱化。仅测试已有噪声倍数1、10。原uniform N=100端点可直接复用，因为历史路径不受这个cap改变；Gaussian组是真正参考分布的N=0样本。没有虚报Gaussian N=100运行。','',
       '| 起点 | 噪声倍数 | 625次后准确率 | 65536次后准确率 | 每条query接受次数 |','|---|---:|---:|---:|---|']
for r in table:lines.append(f'| {r["start"]} | {r["noise"]:g} | {100*r["accuracy_625"]:.2f}% | {100*r["accuracy_65536"]:.2f}% | {r["accepted_per_query"]} |')
lines+=['','每条query均为65536次尝试、η=.01，即优化时间655.36；所有拒绝计时。SGD同时间在实际N=100端点为93.22%，Gaussian新起点为95.23%。这不是机器秒数对比。',
        f'全部四组共有{sum(r["ordinary_accepted"] for r in table)}次普通接受、{sum(r["total_forced"] for r in table)}次强制接受。',
        '首达测试交叉熵0.5或准确率80%的观测保存在summary.json。检查网格的未命中不能排除两次检查间的短暂命中；只将其称为观测结果。','',
        '## 对应的理论边界','',
        '若原历史核保持π不变，且θ0~π，那么M>625使截断版保持相同历史核。因此任何固定的独立新任务query协议，其初始化平均的完整首达时间分布都与历史任务数N无关。这个等式包括可能的无穷首达时间；不能单靠不变性宣布所有分位数有限。',
        '当前query提案带噪声，接受后的轨迹不是确定性原GD轨迹，所以此前T_cap≤M T_raw的定理不能直接用在此网络。这个实验核验实际学习速度，不把该时间上界当作已知。',
        '本轮严格历史版本实际上几乎没有训练历史任务。历史不恶化因此不能单独解释为有用的持续学习收益；还必须衡量实际新任务时间和历史任务表现。',
        '这些结论只涉及当前可计算的逐minibatch校正；更弱的混合任务校正仍未被这里实现或否定。','',
        '![同时间大预算结果](history_cap.png)']
(p/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(table,indent=2))
