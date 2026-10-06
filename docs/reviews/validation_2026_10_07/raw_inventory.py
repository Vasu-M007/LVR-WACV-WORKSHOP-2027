import pathlib,json,collections,ast
root=pathlib.Path(__file__).resolve().parents[3]
out=[]
for f in sorted((root/'results').rglob('*.jsonl')):
    n=bad=flags=0; ids=collections.Counter(); example=[]
    for s in f.open():
        n+=1
        try: r=json.loads(s)
        except Exception: bad+=1; continue
        if 'id' in r: ids[str(r['id'])]+=1
        if 'pred' in r and 'target' in r and 'correct' in r and r['correct']!=(r['pred']==r['target']):
            flags+=1
            if len(example)<1: example.append({k:r.get(k) for k in ['id','pred','target','correct']})
    out.append(dict(file=str(f.relative_to(root)),rows=n,invalid_json=bad,duplicate_ids=sum(v-1 for v in ids.values()),flag_mismatch=flags,example=example))
py=[]
for f in sorted(root.rglob('*.py')):
    if any(x.startswith('.') for x in f.relative_to(root).parts) or 'hf_cache' in f.parts or 'ext' in f.parts: continue
    try: ast.parse(f.read_text()); py.append(str(f.relative_to(root)))
    except Exception as e: print('SYNTAX',f,e)
print(json.dumps(dict(files=out,python_parsed=len(py),total_rows=sum(r['rows'] for r in out)),indent=2))
