import json, collections, pathlib, sys
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[3]
MODELS=['internvl3.5-8b','qwen2.5-vl-7b','gemma3-27b-4bit','qwen2.5-vl-32b-4bit']
def read(m,f):
    return [json.loads(s) for s in (ROOT/'results'/m/(f+'.jsonl')).open()]
def ci(x):
    x=np.asarray(x,float); rng=np.random.default_rng(472)
    v=x[rng.integers(len(x),size=(12000,len(x)))].mean(1)
    return [round(float(x.mean()),6), *np.quantile(v,[.005,.995]).round(6).tolist()]
out={}
for m in MODELS:
    z={}; rows=read(m,'p1_labelled')
    sel=[r for r in rows if r['mode']=='code' and r['family'] in ['minimal','noncancel3']]
    rates={c:np.mean([r['pred']==r['target'] for r in sel if r['cond']==c]) for c in {r['cond'] for r in sel}}
    z['p1_image_minus_rows']=rates['A_img_grid']-rates['B_txt_rows']
    z['p1_image_minus_labelled']=rates['A_img_grid']-rates['L_txt_labelled']
    fs=read(m,'esc_feature_conf')
    z['p15']={}
    for c in ['L','A']:
        s=[r for r in fs if r['cond']==c and r['depth']=='n1' and r['op'] in ['col','shp'] and not r['changed']]
        z['p15'][c]={'n':len(s),'overupdate':np.mean([r['pred']==r['partner'] for r in s]),'low_mass':sum(r['option_mass']<.5 for r in s)}
    rs=read(m,'esc_p16_conf'); ids=collections.Counter(r['id'] for r in rs)
    z['p16_rows']=len(rs); z['p16_duplicate_ids']=sum(n-1 for n in ids.values())
    ns={r['id'].rsplit('|',2)[0]:r for r in rs if r['stype']=='none'}
    z['p16_layer0_changed']=sum(r['pred']!=ns[r['id'].rsplit('|',2)[0]]['pred'] for r in rs if r.get('layer')==0)
    z['p16_pair_bootstrap_H28a']={}
    nl=next(r['n_layers'] for r in rs if r['stype']=='none')
    for l in sorted({round(f*nl) for f in [.5,.6,.7,.8,.9]}):
        vals=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in rs:
            if r['stype'] in ['lk','sf'] and r['layer']==l:
                vals[r['grid']][r['stype']].append(int(r['pred']==r['partner_val']))
        grid={g:np.mean(v['lk'])-np.mean(v['sf']) for g,v in vals.items()}
        pairs=[(grid[g]+grid[g+20])/2 for g in range(680,700)]
        z['p16_pair_bootstrap_H28a'][l]={'grid99':ci(list(grid.values())),'pair99':ci(pairs)}
    out[m]=z
print(json.dumps(out,indent=2))
