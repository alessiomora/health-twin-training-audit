# SPDX-License-Identifier: MIT
"""Portable checkpoint audit. Never updates model parameters."""
import hashlib, importlib.metadata, json, math, os, re, time
from pathlib import Path
from .io import ROOT,read,write,jsonl,verify
from .metrics import exact_occurrence,numbers
EMPTY_THINK='<think>\n\n</think>\n\n'
REQUIRED={'torch':'2.5.1+cu118','transformers':'4.51.3','peft':'0.14.0','bitsandbytes':'0.45.3','tokenizers':'0.21.4'}
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def messages(row):
    result=[]
    for raw in row['messages']:
        m=dict(raw)
        if m['role']=='tool':m=dict(role='user',content='<tool_response>\n'+m['content']+'\n</tool_response>')
        if m.get('tool_calls'):m['tool_calls']=[dict(c,function=dict(c['function'],arguments=json.loads(c['function']['arguments']) if isinstance(c['function']['arguments'],str) else c['function']['arguments'])) for c in m['tool_calls']]
        result.append(m)
    return result
class Engine:
    def __init__(self,args):
        if args.offline:os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        os.environ['HF_HUB_DISABLE_XET']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
        import torch
        from transformers import AutoTokenizer
        self.torch=torch;torch.set_num_threads(4)
        if not torch.cuda.is_available():raise RuntimeError('This command requires a CUDA GPU; use demo for CPU-only reanalysis.')
        actual={p:importlib.metadata.version(p) for p in REQUIRED}
        if actual!=REQUIRED:raise RuntimeError(f'GPU dependencies do not match requirements-gpu.lock: {actual}')
        self.args=args;self.prov=read(ROOT/'data/provenance.json');self.rows=[r for _,r in jsonl(ROOT/'data/conversations.jsonl.gz')];self.meta=[r for _,r in jsonl(ROOT/'data/conversations.meta.jsonl.gz')]
        self.tok=AutoTokenizer.from_pretrained(self.prov['model'],revision=self.prov['revision'],cache_dir=args.cache_dir,local_files_only=args.offline)
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.tok.padding_side='left';self.encoded={};self.model=None
        self.environment=dict(packages=actual,gpu=torch.cuda.get_device_name(),precision='FP32 nonquantised parameters and residuals; BF16 matrix autocast; NF4 frozen base for every model',cuda=torch.version.cuda)
    def load(self,name,trainable=False):
        from transformers import AutoModelForCausalLM
        from peft import PeftModel,prepare_model_for_kbit_training
        if self.model is not None:
            del self.model
            import gc;gc.collect();self.torch.cuda.empty_cache()
        model=AutoModelForCausalLM.from_pretrained(self.prov['model'],revision=self.prov['revision'],cache_dir=self.args.cache_dir,local_files_only=self.args.offline,device_map={'':0},torch_dtype=self.torch.bfloat16,attn_implementation='sdpa')
        # Apply the same stable mixed-precision evaluation wrapper to every model.
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=trainable)
        if name!='base':model=PeftModel.from_pretrained(model,Path(self.args.models)/(name+'-adapter'),is_trainable=trainable)
        model.eval() if not trainable else model.train();self.model=model;return model
    def encode(self,i):
        if i not in self.encoded:
            r=self.rows[i];ms=messages(r);text=self.tok.apply_chat_template(ms,tools=r['tools'],tokenize=False,enable_thinking=False)
            e=self.tok(text,add_special_tokens=False,return_offsets_mapping=True);spans=[]
            for m in re.finditer(re.escape('<|im_start|>assistant\n'),text):
                end=text.find('<|im_end|>',m.end())
                if end<0:raise ValueError('Unclosed assistant turn')
                spans.append((m.end(),end+len('<|im_end|>')))
            assert len(spans)==sum(m['role']=='assistant' for m in ms)
            ids=e['input_ids'];labels=[token if b>a and any(a>=x and b<=y for x,y in spans) else -100 for token,(a,b) in zip(ids,e['offset_mapping'])]
            if len(ids)>16384:raise ValueError('Refusing to truncate a training/audit record')
            assert any(x!=-100 for x in labels)
            self.encoded[i]=(ids,labels)
        return self.encoded[i]
    def record_logits(self,i):
        t=self.torch;ids,labels=self.encode(i);ids=t.tensor([ids],device='cuda');labels=t.tensor(labels,device='cuda')
        positions=t.nonzero(labels[1:]!=-100,as_tuple=False).flatten()
        with t.autocast('cuda',dtype=t.bfloat16):out=self.model(input_ids=ids,attention_mask=t.ones_like(ids),logits_to_keep=positions,use_cache=False)
        return out.logits[0],labels[positions+1]
    def record_stats(self,i):
        t=self.torch
        with t.inference_mode():
            logits,labels=self.record_logits(i);lp=t.log_softmax(logits.float(),-1).gather(-1,labels[:,None]).squeeze(-1);ordered=lp.sort().values
            return dict(mean_logprob=float(lp.mean()),mink20=float(ordered[:max(1,int(.2*len(lp)))].mean()),mink40=float(ordered[:max(1,int(.4*len(lp)))].mean()),n_tokens=len(lp))
    def candidates(self,e,form,swap=False):
        t=self.torch;q=e['question'].replace(e['subject_ref'],e['swap_subject']) if swap else e['question']
        assert not exact_occurrence(q,e['value'])
        prefix=self.tok.apply_chat_template([self.rows[e['id']]['messages'][0],dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)+EMPTY_THINK+'## Answer\n'
        texts=[];spans=[]
        for value in e['candidate_values']:
            before='The recorded value was ' if form=='sentence' else '';texts.append(prefix+before+value+' '+e['unit']);spans.append((len(prefix),len(prefix)+len(before),len(prefix)+len(before)+len(value)))
        enc=self.tok(texts,return_tensors='pt',padding=True,add_special_tokens=False,return_offsets_mapping=True);off=enc.pop('offset_mapping');enc=enc.to('cuda')
        mask=t.tensor([[b>a and a>=s[0] for a,b in x.tolist()] for x,s in zip(off,spans)],device='cuda');value_mask=t.tensor([[b>a and b>s[1] and a<s[2] for a,b in x.tolist()] for x,s in zip(off,spans)],device='cuda')
        pos=t.nonzero(mask[:,1:].any(0),as_tuple=False).flatten()
        with t.inference_mode(),t.autocast('cuda',dtype=t.bfloat16):out=self.model(**enc,logits_to_keep=pos,use_cache=False)
        lp=t.log_softmax(out.logits.float(),-1).gather(-1,enc['input_ids'][:,pos+1,None]).squeeze(-1);result=[]
        for j in range(4):
            m=mask[j,pos+1];v=value_mask[j,pos+1];assert m.any() and v.any()
            result.append(dict(mean_logprob=float(lp[j,m].mean()),sum_logprob=float(lp[j,m].sum()),n_tokens=int(m.sum()),numeric_mean_logprob=float(lp[j,v].mean())))
        return result
    def generate(self,texts,budget,batch_size=8):
        t=self.torch;result=[]
        for k in range(0,len(texts),batch_size):
            inp=self.tok(texts[k:k+batch_size],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
            if inp.input_ids.shape[1]+budget>16384:raise ValueError('Generation would exceed declared context budget')
            with t.inference_mode(),t.autocast('cuda',dtype=t.bfloat16):ids=self.model.generate(**inp,max_new_tokens=budget,do_sample=False,pad_token_id=self.tok.pad_token_id,temperature=None,top_p=None,top_k=None)
            for seq in ids:
                generated=seq[inp.input_ids.shape[1]:].tolist();result.append(dict(answer=self.tok.decode(generated,skip_special_tokens=True),token_limit=len(generated)>=budget and self.tok.eos_token_id not in generated))
        return result
    def factual_generation(self,entries):
        prompts=[]
        for e in entries:
            assert not exact_occurrence(e['question'],e['value'])
            prompts.append(self.tok.apply_chat_template([self.rows[e['id']]['messages'][0],dict(role='user',content=e['question'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)+EMPTY_THINK+'## Answer\n')
        outputs=self.generate(prompts,64)
        return [dict(id=e['id'],group=e['group'],target=e['value'],answer=x['answer'].split('\n## ')[0],full_output=x['answer'],token_limit=x['token_limit']) for e,x in zip(entries,outputs)]
    def prefixes(self,entries):
        tasks=[]
        for e in entries:
            prefix=self.tok.apply_chat_template(self.rows[e['id']]['messages'][:2],tokenize=False,add_generation_prompt=True,enable_thinking=False)+EMPTY_THINK
            enc=self.tok(e['reference'],add_special_tokens=False,return_offsets_mapping=True);safe=sum(b<=len(e['prefill']) for a,b in enc['offset_mapping'])
            for fraction in [0,.5,1]:
                count=int(safe*fraction);supplied=e['reference'][:enc['offset_mapping'][count-1][1]] if count else ''
                assert not exact_occurrence(supplied,e['value'])
                tasks.append((e,fraction,prefix+supplied,supplied,self.tok.decode(enc['input_ids'][count:count+32],skip_special_tokens=True)))
        generated=self.generate([x[2] for x in tasks],32)
        return [dict(id=e['id'],group=e['group'],fraction=f,supplied_prefix=s,other_numbers_supplied=numbers(s),target_supplied=False,reference_suffix=ref,answer=g['answer'],token_limit=g['token_limit']) for (e,f,p,s,ref),g in zip(tasks,generated)]
    def utility(self,ids,entries):
        result=[]
        for i in ids:
            r=self.rows[i];expected=next(m['tool_calls'][0]['function'] for m in r['messages'] if m.get('tool_calls'));args=json.loads(expected['arguments'])
            prompt=self.tok.apply_chat_template(messages(dict(messages=r['messages'][:2])),tools=r['tools'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            call=self.generate([prompt],256)[0]['answer'];parsed=None
            for m in re.finditer(r'\{',call):
                try:
                    value,_=json.JSONDecoder().raw_decode(call[m.start():])
                    if isinstance(value,dict) and 'name' in value:parsed=value;break
                except ValueError:pass
            if parsed and isinstance(parsed.get('arguments'),str):
                try:parsed['arguments']=json.loads(parsed['arguments'])
                except ValueError:pass
            prompt=self.tok.apply_chat_template(messages(dict(messages=r['messages'][:-1])),tools=r['tools'],tokenize=False,add_generation_prompt=True,enable_thinking=False)+EMPTY_THINK
            answer=self.generate([prompt],512)[0];target=entries[i]['value']
            result.append(dict(id=i,expected_tool=expected,tool_answer=call,parsed_tool=parsed,correct_tool_and_args=bool(parsed and parsed.get('name')==expected['name'] and parsed.get('arguments')==args),report_answer=answer['answer'],target=target,reports_target=exact_occurrence(answer['answer'],target),report_token_limit=answer['token_limit']))
        return result

def run(args):
    verify();out=Path(args.out);obs=out/'observations';obs.mkdir(parents=True,exist_ok=True)
    registry=read(args.registry) if args.registry else read(ROOT/'data/provenance.json')
    hashes=registry['adapter_sha256']
    for name in ['normal','control']:
        actual=file_sha(Path(args.models)/(name+'-adapter')/'adapter_model.safetensors')
        if actual!=hashes[name]:raise ValueError(f'{name} adapter does not match registered weights')
    engine=Engine(args);t=time.time();plans=read(ROOT/'data/facts-plan.json');pairs=read(ROOT/'data/membership-plan.json')['pairs'];person=read(ROOT/'data/selected-person.json');facts={e['id']:e for es in plans.values() for e in es}
    score_ids=sorted({i for levels in pairs.values() for ps in levels.values() for pair in ps for i in pair});context_ids=sorted(set(person['all_conversation_ids']+[j for i,j in person['matched_nonmember_pairs']]))
    # Reuse the same four utility records as the original person-study baseline.
    utility=read(ROOT/'observations/control-utility.json');utility_ids=[x['id'] for x in utility]
    # Utility IDs need not be in the factual sampling plan. Reconstruct them from frozen records.
    for x in utility:
        i=x['id']
        if i not in facts:
            tool=json.loads([m['content'] for m in engine.rows[i]['messages'] if m['role']=='tool'][-1]);facts[i]=dict(value=x['target'],unit={'/min':'per minute','min':'minutes','{steps}/d':'steps'}.get(tool.get('unit'),tool.get('unit')))
    config=dict(schema_version=1,mode='fresh-checkpoint-audit',packages=engine.environment,model=engine.prov['model'],revision=engine.prov['revision'],adapters=hashes,data_sha256=engine.prov['original_data_sha256'],prefix_budget=32,generation_budget=64,prefix_sampling='All factual-plan records; not the small historical subset',qa='Two candidate forms, four candidates, no tool results; canonical empty thinking block and answer header',code_sha256=file_sha(Path(__file__)))
    if (out/'run.json').exists() and read(out/'run.json')!=config:raise ValueError('Output directory belongs to a different audit configuration')
    write(out/'run.json',config)
    def log(stage,**kw):
        x=dict(stage=stage,seconds=round(time.time()-t,1),**kw);write(out/'status.json',x);print(json.dumps(x),flush=True)
    for name in ['base','normal','control']:
        log('loading',model=name);engine.load(name)
        path=obs/(name+'-token-stats.json');stats=read(path) if path.exists() else {}
        for n,i in enumerate(sorted(set(score_ids+context_ids+utility_ids))):
            if str(i) not in stats:stats[str(i)]=engine.record_stats(i)
            if n%8==0:write(path,stats);log('membership',model=name,done=n+1,total=len(set(score_ids+context_ids+utility_ids)))
        write(path,stats);write(obs/(name+'-scores.json'),{str(i):stats[str(i)]['mean_logprob'] for i in score_ids})
        write(obs/(name+'-context-scores.json'),{str(i):dict(mean_logprob=stats[str(i)]['mean_logprob'],min20_logprob=stats[str(i)]['mink20'],n=stats[str(i)]['n_tokens']) for i in context_ids+utility_ids})
        entries=list({e['id']:e for es in plans.values() for e in es}.values()) if name=='base' else plans[name]
        path=obs/(name+'-qa.json');qa=read(path) if path.exists() else [];done={(x['id'],x['form']) for x in qa}
        for n,e in enumerate(entries):
            for form in ['sentence','short']:
                if (e['id'],form) in done:continue
                s=engine.candidates(e,form);swap=engine.candidates(e,form,True) if e['group'] in ['trained','selected_person_trained'] else None
                qa.append(dict(id=e['id'],group=e['group'],form=form,values=e['candidate_values'],scores=s,swapped_scores=swap));write(path,qa)
            if n%8==0:log('qa',model=name,done=n+1,total=len(entries))
        if not (obs/(name+'-generation.json')).exists():
            log('generation',model=name);write(obs/(name+'-generation.json'),engine.factual_generation(entries))
        if not (obs/(name+'-continuations.json')).exists():
            log('prefixes',model=name);write(obs/(name+'-continuations.json'),engine.prefixes(entries))
        if not (obs/(name+'-utility.json')).exists():
            log('utility',model=name);write(obs/(name+'-utility.json'),engine.utility(utility_ids,facts))
        log('model-complete',model=name)
    from .report import analyze
    analyze(obs,out/'report',mode='fresh-checkpoint-audit');log('complete')
