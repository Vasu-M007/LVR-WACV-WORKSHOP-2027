import json, random, collections
import numpy as np
from gridsim.grid import make_codebook
MODELS=['internvl3.5-8b','qwen2.5-vl-7b','gemma3-27b-4bit','qwen2.5-vl-32b-4bit']
for m in MODELS:
    rows={r['id']:r for r in map(json.loads,open(f'results/{m}/p12_address.jsonl'))}.values()
    key=lambda r:(r['mode'],r['cond'],r['family'],r['grid'],r['q'],r['src'])
    base={key(r):r for r in rows if r['stype']=='none'}
    arms=collections.defaultdict(list)
    for r in rows:
        if r['stype']=='diff' and r['family']=='minimal': arms[r['mode'],r['cond']].append(r)
    for arm,rs in arms.items():
        nl=rs[0]['n_layers']; layers={round(f*nl) for f in [.5,.6,.7,.8,.9]}
        outcomes={}
        for scheme in ['original_grid','uniform_grid','uniform_pair']:
            passing=[]; details=[]
            for l in sorted(layers):
                sums=collections.defaultdict(lambda:np.zeros(5))
                for r in rs:
                    if r['layer']!=l: continue
                    preds=[r['address'],r['content']]
                    if arm[0]=='code':
                        cb=make_codebook(random.Random(f"code-{r['grid']}"))[0]
                        inv={v:k for k,v in cb.items()}
                        preds += [inv.get(r['letter'],'x:'+r['letter']),r['index']]
                    if len(set(preds))!=len(preds): continue
                    b=base[key(r)]
                    g=r['grid'] if scheme!='uniform_pair' else min(r['grid'],r['s_grid'])
                    vals=[]
                    for p in preds:
                        field='top' if scheme!='original_grid' or p.startswith('x:') else 'pred'
                        vals.append(int(r[field]==p)-int(b[field]==p))
                    sums[g][:len(vals)]+=vals; sums[g][4]+=1
                s=np.array(list(sums.values())); n=len(s)
                w=np.random.default_rng(982).multinomial(n,[1/n]*n,size=12000)
                boot=w@s; v=boot[:,:len(preds)]/boot[:,4,None]
                d=v[:,0]-v[:,1:].max(1); est=s[:,0].sum()/s[:,4].sum()
                low=float(np.quantile(d,.005))
                if est>=.1 and low>0: passing.append(l)
                details.append([l,round(est,4),round(low,4)])
            outcomes[scheme]={'pass_layers':passing,'layers_address_effect_lower99contrast':details}
        print(json.dumps({'model':m,'arm':arm,'H12a':outcomes}),flush=True)
