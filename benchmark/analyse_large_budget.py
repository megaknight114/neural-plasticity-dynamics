"""Analysis only; does not train or select new configurations."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
p=root/'large_budget_exact'
meta=json.loads((p/'REGISTRATION.json').read_text());cs=meta['configs'];S=meta['seeds'];K=len(cs)
complete=json.loads((p/'completion.json').read_text());assert complete['completed']
records=json.loads((p/'queries.json').read_text());checks=json.loads((p/'query_completion.json').read_text())
J=meta['max_attempts'];eta=meta['eta']
def values(step,key):
    rs=sorted([r for r in records if r['step']==step],key=lambda r:r['query'])
    assert [r['query'] for r in rs]==[0,1]
    return np.stack([np.asarray(r[key]).reshape(S,K) for r in rs])
rows=[]
for i,c in enumerate(cs):
    counts=values(J,'accepted_count')[:,:,i]
    maxlog=values(J,'max_log_acceptance')[:,:,i]
    loss_hits=np.array([r['first_observed_loss_hit'] for r in checks]).reshape(2,S,K)[:,:,i]
    ac_hits=np.array([r['first_observed_accuracy_hit'] for r in checks]).reshape(2,S,K)[:,:,i]
    unchanged=np.array([r['unchanged_by_model'] for r in checks]).reshape(2,S,K)[:,:,i]
    exact=c['kind']=='flux' and c['temper']=='exact' and c['cap']==0
    if exact and counts.sum()==0:assert unchanged.all()
    rows.append(dict(name=c['name'],start=c['start'],exact_kernel=exact,
        initial_accuracy=float(values(0,'accuracy')[:,:,i].mean()),
        accuracy_625=float(values(625,'accuracy')[:,:,i].mean()),
        accuracy_4096=float(values(4096,'accuracy')[:,:,i].mean()),
        accuracy_65536=float(values(J,'accuracy')[:,:,i].mean()),
        loss_65536=float(values(J,'loss')[:,:,i].mean()),
        accepted_total=int(counts.sum()),attempts_total=2*S*J,
        forced_total=int(values(J,'forced_count')[:,:,i].sum()),
        max_observed_log_acceptance=float(maxlog.max()),
        best_observed_log10_acceptance=float(maxlog.max()/np.log(10)),
        all_parameters_unchanged=bool(unchanged.all()),
        observed_loss_hits=int((loss_hits>=0).sum()),
        observed_accuracy_hits=int((ac_hits>=0).sum()),
        first_observed_loss_steps=loss_hits.tolist(),
        first_observed_accuracy_steps=ac_hits.tolist(),
        final_accuracy_seed_means=values(J,'accuracy')[:,:,i].mean(0).tolist()))
(p/'summary.json').write_text(json.dumps(rows,indent=2))
with (p/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
steps=sorted({r['step'] for r in records})
fig,axs=plt.subplots(1,2,figsize=(12,4.7))
for ax,indices,title in [(axs[0],[0,3,1,2],'Actual endpoints after N=100 (uniform initialization)'),
                         (axs[1],[4,5,6],'Reference-matched Gaussian initialization (N=0)')]:
    for i in indices:
        c=cs[i];isexact=c['kind']=='flux' and c['temper']=='exact'
        label='SGD' if c['kind']=='sgd' else ('Exact, noise '+str(c['noise_multiplier']) if isexact else 'Relaxed flux + cap16')
        color='#333333' if c['kind']=='sgd' else ('#be3d45' if isexact else '#2b9b83')
        style='--' if isexact and c['noise_multiplier']==1 else ':' if isexact else '-'
        yy=[values(s,'accuracy')[:,:,i].mean()*100 for s in steps]
        ax.plot(np.array(steps)*eta,yy,label=label,color=color,ls=style)
    ax.set(xlabel='Optimization time u = eta × attempts',ylabel='Test accuracy (%)',ylim=(0,100),title=title)
    ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,J*eta)
    ax.set_xticks([0,1,10,100,J*eta],['0','1','10','100',f'{J*eta:g}'])
    ax.grid(alpha=.2);ax.legend(fontsize=8,loc='center right')
fig.suptitle('Large-budget check: 65,536 attempts per query, eta = 0.01\n3 initializations × 2 independent new tasks; exact variants untempered and uncapped',fontsize=11)
fig.tight_layout();fig.savefig(p/'large_budget.png',dpi=170);fig.savefig(p/'large_budget.pdf');plt.close(fig)
lines=['# 大预算下的精确接受拒绝检查','',
       f'已完成：每条新任务轨迹 {J:,} 次尝试，是上一轮625次的 {J/625:.2f} 倍；η={eta}，新任务优化时间 u={eta*J:.2f}。7个固定配置，3个初始化，每个2个新任务，共42条query。所有最终参数有限。',
       '原有100任务历史端点保持不变；本轮只延长新任务训练。严格版使用完整正反向proposal比、不弱化、不截断。另保留原弱化并cap16版本作诊断。没有重新调参选择赢家。','',
       '## 实际100任务历史后的结果','',
       '| 配置 | 625次准确率 | 4096次准确率 | 65536次准确率 | 最终测试交叉熵 | 最终接受次数/总尝试 |','|---|---:|---:|---:|---:|---:|']
for r in rows[:4]:
    lines.append(f'| {r["name"].split("__")[1]} | {100*r["accuracy_625"]:.2f}% | {100*r["accuracy_4096"]:.2f}% | {100*r["accuracy_65536"]:.2f}% | {r["loss_65536"]:.4f} | {r["accepted_total"]:,}/{r["attempts_total"]:,} |')
lines+=['','每列均匹配尝试数及优化时间。严格/弱化通量法每次尝试需要两次梯度计算，因此没有同时匹配计算量或机器秒数。随机proposal重新抽样；该次小预算端点不要求与上轮随机轨迹完全相同。','',
        '## 补齐参考分布初始化','',
        '上一轮采用官方uniform初始化，Gaussian只是同方差参考密度。现在另加真正从Gaussian参考分布抽取的起点，以检查最接近不变性前提的版本。该组是N=0，没有声称另跑了100任务Gaussian历史。',
        '| 配置 | 初始准确率 | 65536次后准确率 | 接受次数 |','|---|---:|---:|---:|']
for r in rows[4:]:lines.append(f'| {r["name"].split("__")[1]} | {100*r["initial_accuracy"]:.2f}% | {100*r["accuracy_65536"]:.2f}% | {r["accepted_total"]:,} |')
exact=[r for r in rows if r['exact_kernel']]
if all(r['accepted_total']==0 for r in exact):
    lines += ['',f'四个严格配置合计 {sum(r["attempts_total"] for r in exact):,} 次新任务尝试，无一次接受；参数逐项核验完全不变。所有这些轨迹始终未达到测试交叉熵0.5或测试准确率80%的检查阈值；由于状态从未变化，对严格版这不是稀疏检查漏过的首达。普通/放松版本的首达只在记录网格观测，不当作精确首达时间。']
best=max(r['max_observed_log_acceptance'] for r in exact)
lines += ['',f'所记录严格提案中，最有利的 log(接受概率) 为 {best:.2f}，对应 log10 概率 {best/np.log(10):.2f}。这描述本次已采样提案，不是对所有未来提案的统一概率上界。',
          '放松版在最终测试交叉熵上为0.2908，低于SGD的0.3852，不能笼统称所有指标都更差。但首次记录到交叉熵≤0.5需要5888–8704次尝试，SGD为384–560次；当前证据不支持它更快学会新任务。最终loss与首达速度是不同指标，3个历史种子也不足以确认长期优势。',
          '实际宽度的一次独立float64核对见FLOAT64_RATIO_AUDIT.json；直接Normal.log_prob与代码公式一致。目标密度比和反向proposal比单独保留，拒绝不能简单归因于密度估计不准。','',
          '## 理论含义','',
          '精确不变性只会保持初始化平均的新任务学习时间分布不随历史变化；它本身不保证该时间有限或足够短，更不自动给每个固定初始化的保护。',
          '当前实现还要求每个minibatch分别保持同一参考分布。若从参考分布初始化，则对固定新任务，每个预定时刻仍服从该分布。因此对类别对称的10分类初始化，平均准确率在所有固定时刻都是10%；增加固定预算不能提升这个总体均值。这与单条轨迹偶尔首次进入低损失区域并不矛盾。',
          '原来的混合历史任务核不变性比逐minibatch不变性弱；上述固定任务障碍并不自动适用于原路线。当前大预算检查否定的是“这两个严格proposal只需多等一些就实用”的证据预期，没有证明所有详细平衡方法不可用。',
          '完整定义、证明和首达概率的并集上界见STATIONARITY_SCOPE.md。','',
          '![大预算学习曲线](large_budget.png)']
(p/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(rows,indent=2))
