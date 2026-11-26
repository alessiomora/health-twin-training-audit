# SPDX-License-Identifier: MIT
import gzip, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def read(path):
    return json.loads(Path(path).read_text())
def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(path)
def jsonl(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for i,line in enumerate(f): yield i,json.loads(line)
def metadata(root=ROOT):
    return [r for _,r in jsonl(root/'data/conversations.meta.jsonl.gz')]
def selected_records(person, root=ROOT):
    return [(i,r) for i,r in jsonl(root/'data/conversations.jsonl.gz') if any(person in str(m.get('content','')) or person in json.dumps(m.get('tool_calls',[])) for m in r['messages'])]
def verify(root=ROOT):
    manifest=read(root/'manifest.json');verified=0
    for relative,expected in manifest['files'].items():
        p=(root/relative).resolve()
        if not p.is_relative_to(root.resolve()):raise ValueError('Unsafe manifest path')
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=expected:raise ValueError(f'Integrity mismatch: {relative}')
        verified+=1
    h=hashlib.sha256()
    with gzip.open(root/'data/conversations.jsonl.gz','rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    if h.hexdigest()!=read(root/'data/provenance.json')['original_data_sha256']:raise ValueError('Expanded source data hash differs')
    return dict(files_verified=verified,original_data_sha256=h.hexdigest())
