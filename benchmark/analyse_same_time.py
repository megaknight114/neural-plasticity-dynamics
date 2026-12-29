"""Reanalyse stored queries using the manuscript clock, u = attempts * eta."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
p = root / 'combined'
out = root / 'same_optimization_time'
out.mkdir(exist_ok=True)
meta = json.loads((p / 'run.json').read_text())
cs = meta['configs']; S = meta['args']['seeds']; K = len(cs)
probes = json.loads((p / 'probes.json').read_text())
cross = json.loads((p / 'cross_probes.json').read_text())
ids = [i for i,c in enumerate(cs) if c['lr'] == .01]
assert len(ids) == 39
def score(records, n, step, field='accuracy'):
    rr = [r for r in records if r['history'] == n and r['step'] == step]
    assert sorted(r['query'] for r in rr) == [0, 1]
    return np.stack([np.asarray(r[field]).reshape(S, K) for r in rr]).mean(0)
a = score(probes, 100, 512); b = score(probes, 100, 625)
x = score(cross, 100, 512)
groups = ['sgd','l2init','snp','energy','flux','layer','neuron']
selected = {g: max([i for i in ids if cs[i]['kind']==g], key=lambda i:a[:,i].mean()) for g in groups}
rows = [dict(config=cs[i]['name'], family=cs[i]['kind'], role=cs[i]['role'],
             query_acc_u5_12=float(a[:,i].mean()), query_acc_u6_25=float(b[:,i].mean()),
             common_SGD_query_acc_u5_12=float(x[:,i].mean()), seed_means_u5_12=a[:,i].tolist()) for i in ids]
result = dict(eta=.01, historical_tasks=100, historical_task_time=6.25,
              total_history_time=625, query_times=[5.12,6.25],
              rejected_attempts_count=True, wall_clock_comparison=False,
              selected={g:cs[i]['name'] for g,i in selected.items()}, rows=rows,
              excluded_configs=[cs[i]['name'] for i in range(K) if i not in ids])
(out/'results.json').write_text(json.dumps(result,indent=2))
with (out/'results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
colors=['#333333','#3b83bd','#8d5fa6','#d66b2c','#2b9b83','#cb3c6f','#9b870c']
fig,ax=plt.subplots(1,2,figsize=(12,4.7))
steps=sorted({r['step'] for r in probes if r['history']==100})
for (g,i),color in zip(selected.items(),colors):
    ax[0].plot(np.array(steps)*.01,[100*score(probes,100,s)[:,i].mean() for s in steps],color=color,label=g)
    ns=[0,10,30,100]
    ax[1].plot(np.array(ns)*6.25,[100*score(probes,n,512)[:,i].mean() for n in ns],'o-',color=color,label=g)
ax[0].set(xlabel='New-task optimization time u = attempts × eta',ylabel='Test accuracy (%)',title='After 100 historical tasks',ylim=(0,100))
ax[1].set(xlabel='Total historical optimization time Nt',ylabel='New-task test accuracy (%)',title='New-task time fixed at u = 5.12',ylim=(0,100))
for aa in ax: aa.grid(alpha=.2)
ax[0].legend(fontsize=8,ncol=2)
fig.suptitle('Matched optimization time: eta = 0.01, per-task t = 6.25\n3 paired seeds × 2 queries; family winners selected on this screen',fontsize=11)
fig.tight_layout();fig.savefig(out/'same_time.png',dpi=170);fig.savefig(out/'same_time.pdf');plt.close(fig)
lines=['# 按论文的优化时间比较','',
       '时间定义为 u = η × 尝试次数；被拒绝的尝试也计时。这里不是机器运行秒数。',
       '仅保留 η=0.01 的39个配置，因此所有历史任务时间均为 t=6.25，100个任务累计 Nt=625。原先 η=0.001 的9个配置历史时间不同，不纳入同时间比较。','',
       '| 方法族（本轮最佳） | u=5.12 | u=6.25 |','|---|---:|---:|']
for g,i in selected.items(): lines.append(f'| {cs[i]["name"]} | {100*a[:,i].mean():.2f}% | {100*b[:,i].mean():.2f}% |')
lines += ['','通量校正版每次尝试需要两次梯度计算。原512次梯度预算只允许256次尝试；同优化时间 u=5.12 允许512次尝试。它的结果从50.02%变为60.77%，仍低于普通SGD的84.28%。',
          '其历史端点换成普通SGD进行同时间query后为85.15%，自身query为60.77%；差为24.38个百分点。该替换只是诊断，不是方法的实际成绩。',
          '结果是有限时间筛选中的测试准确率，不是已经证明的首达时间分位数或全历史保护。赢家在本轮筛选内选择，3个独立历史种子不足以确立小幅优势。',
          '带噪声和接受拒绝的方法使用名义优化时钟；采用同一时钟并不证明它们逼近同一梯度流。机器秒数仍需单独测量，批量并行总耗时不能直接分摊为方法耗时。','',
          '![同优化时间曲线](same_time.png)']
(out/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(result['selected'],indent=2))
