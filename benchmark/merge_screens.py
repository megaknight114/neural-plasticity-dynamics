import argparse,json
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args();root=args.root
a=root/'pmnist_official_protocol';b=root/'pmnist_local_gates';out=root/'combined';out.mkdir(exist_ok=True)
ma=json.loads((a/'run.json').read_text());mb=json.loads((b/'run.json').read_text())
S=ma['args']['seeds'];Ka=len(ma['configs']);Kb=len(mb['configs'])
assert ma['args']==mb['args']|{'out':ma['args']['out']}
meta=dict(ma);meta['configs']=ma['configs']+mb['configs'];meta['sources']=[str(a),str(b)];meta['args']=dict(ma['args'],out=str(out))
(out/'run.json').write_text(json.dumps(meta,indent=2))
for file,keys in [('history.json',('N',)),('probes.json',('history','query','step'))]:
    ra=json.loads((a/file).read_text());rb=json.loads((b/file).read_text());bb={tuple(r[k] for k in keys):r for r in rb};rows=[]
    for x in ra:
        key=tuple(x[k] for k in keys)
        if key not in bb:continue
        y=bb[key];row={k:x[k] for k in keys}
        for field in x:
            if field in keys:continue
            assert field in y,field
            xx=np.asarray(x[field]).reshape(S,Ka);yy=np.asarray(y[field]).reshape(S,Kb)
            row[field]=np.concatenate([xx,yy],axis=1).reshape(-1).tolist()
        rows.append(row)
    (out/file).write_text(json.dumps(rows))
if (a/'completion.json').exists() and (b/'completion.json').exists():
    ca=json.loads((a/'completion.json').read_text());cb=json.loads((b/'completion.json').read_text());assert ca['completed'] and cb['completed'] and ca['all_finite'] and cb['all_finite']
    (out/'completion.json').write_text(json.dumps(dict(completed=True,all_finite=True,history_tasks=ca['history_tasks'],configs=Ka+Kb,models=(Ka+Kb)*S,source_completions=[ca,cb]),indent=2))
print('Merged',Ka+Kb,'configurations')
