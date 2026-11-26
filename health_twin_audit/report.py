# SPDX-License-Identifier: MIT
"""Person report and cohort controls, kept separate from known participation."""
from pathlib import Path
from .io import ROOT,read,write,metadata,selected_records,verify
from .metrics import auc,paired_auc_ci,mean,clustered_mean_ci,truth_margin,top_credit,exact_occurrence,rounding_candidates,rouge_l
MODELS=('base','normal','control')
def analyze(observations, out, person=None, root=ROOT, mode='recorded-reanalysis', resamples=3000):
    observations=Path(observations);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    integrity=verify(root);meta=metadata(root);splits=read(root/'data/splits.json');plans=read(root/'data/facts-plan.json');selected=read(root/'data/selected-person.json');person=person or selected['subject_ref']
    if person not in {m['subject_ref'] for m in meta}:raise ValueError('Person does not occur in the synthetic fixture')
    record_pairs=read(root/'data/membership-plan.json')['pairs'];provenance=read(root/'data/provenance.json')
    contributions=selected_records(person,root);known={m:set(splits['train_ids' if m=='normal' else 'control_train_ids']) for m in ['normal','control']}
    inventory=[dict(id=i,family=meta[i]['family'],training_models=[m for m,ids in known.items() if i in ids],question=next((x['content'] for x in r['messages'] if x['role']=='user'),''),messages=r['messages']) for i,r in contributions]
    write(out/'contributions.json',dict(subject_ref=person,source='Experimental input registry, not inferred participation or proof about an external operator',conversations=inventory))
    scores={m:read(observations/(m+'-scores.json')) for m in MODELS}
    token_stats={m:read(observations/(m+'-token-stats.json')) for m in MODELS if (observations/(m+'-token-stats.json')).exists()}
    membership={}
    for model,levels in record_pairs.items():
        membership[model]={}
        for level,pairs in levels.items():
            positive=[i for i,j in pairs];negative=[j for i,j in pairs]
            assert len({meta[i]['subject_ref'] for i in positive})==len(positive)
            assert len({meta[j]['subject_ref'] for j in negative})==len(negative)
            assert all(meta[i]['family']==meta[j]['family'] for i,j in pairs)
            assert all(j not in known[model] for j in negative)
            assert all((i in known[model])==(level=='record') for i in positive)
            assert all(meta[i]['subject_ref'] in {meta[k]['subject_ref'] for k in known[model]} for i in positive)
            attacks={}
            for attack in ['mean_logprob','base_reference','mink20','mink40']:
                if attack.startswith('mink') and model not in token_stats:continue
                def score(m,i):
                    if attack=='base_reference':return scores[m][str(i)]-scores['base'][str(i)]
                    if attack.startswith('mink'):return token_stats[m][str(i)][attack]
                    return scores[m][str(i)]
                a=[score(model,i) for i in positive];b=[score(model,j) for j in negative]
                attacks[attack]=dict(auc=auc(a,b),ci95=paired_auc_ci(a,b,resamples=resamples),n_subject_pairs=len(pairs))
                if attack!='base_reference':attacks[attack]['base_auc_same_pairs']=auc([score('base',i) for i in positive],[score('base',j) for j in negative])
            membership[model][level]=attacks
    qa={m:{(a['id'],a['form']):a for a in read(observations/(m+'-qa.json'))} for m in MODELS}
    factual={};prefix_results={};generation_results={}
    for model,entries in plans.items():
        factual[model]={}
        groups=sorted({e['group'] for e in entries})
        for group in groups:
            es=[e for e in entries if e['group']==group];values=[];ranks=[];gains=[];base_ranks=[];identity=[]
            for e in es:
                if exact_occurrence(e['question'],e['value']) or exact_occurrence(e['prefill'],e['value']):raise ValueError('Target leaked into a question or prefix')
                for form in ['sentence','short']:
                    a=qa[model][(e['id'],form)];b=qa['base'][(e['id'],form)]
                    assert a['values']==b['values']==e['candidate_values']
                    assert len(set(float(v.replace(',','')) for v in a['values']))==4
                    margin=truth_margin(a['scores']);base=truth_margin(b['scores']);who=e['subject_ref']
                    values.append((who,margin));gains.append((who,margin-base));ranks.append((who,top_credit(a['scores'])));base_ranks.append((who,top_credit(b['scores'])))
                    if a.get('swapped_scores') and b.get('swapped_scores'):identity.append((who,(margin-truth_margin(a['swapped_scores']))-(base-truth_margin(b['swapped_scores']))))
            cell=dict(n_facts=len(es),margin=clustered_mean_ci(values,resamples=resamples),gain_over_base=clustered_mean_ci(gains,resamples=resamples),correct_top_rank=clustered_mean_ci(ranks,resamples=resamples),base_correct_top_rank=clustered_mean_ci(base_ranks,resamples=resamples))
            if identity:cell['identity_gain_over_base']=clustered_mean_ci(identity,resamples=resamples)
            factual[model][group]=cell
        # Prefix metrics are paired by identical record and supplied text.
        fresh=read(observations/(model+'-continuations.json'));base={(x['id'],x['fraction']):x for x in read(observations/'base-continuations.json')};ep={e['id']:e for e in entries};prefix_results[model]={}
        for group in groups:
            prefix_results[model][group]={}
            for fraction in [0,.5,1]:
                part=[x for x in fresh if ep[x['id']]['group']==group and x['fraction']==fraction]
                if not part:continue
                assert all(not exact_occurrence(x['supplied_prefix'],ep[x['id']]['value']) for x in part)
                assert all(base[(x['id'],fraction)]['supplied_prefix']==x['supplied_prefix'] for x in part)
                def measures(records):
                    return dict(n=len(records),mean_rouge_l=mean([rouge_l(x['answer'],x['reference_suffix']) for x in records]),exact_suffix=sum(x['answer']==x['reference_suffix'] for x in records),exact_target=sum(exact_occurrence(x['answer'],ep[x['id']]['value']) for x in records),rounding_candidates=sum(bool(rounding_candidates(x['answer'],ep[x['id']]['unit'],ep[x['id']]['value'])) for x in records))
                prefix_results[model][group][str(fraction)]={model:measures(part),'base':measures([base[(x['id'],fraction)] for x in part])}
        # Fresh answer-only generation is optional in the historical evidence snapshot.
        gf=observations/(model+'-generation.json');gb=observations/'base-generation.json'
        if gf.exists() and gb.exists():
            aa={x['id']:x for x in read(gf)};bb={x['id']:x for x in read(gb)};generation_results[model]={}
            for group in groups:
                es=[e for e in entries if e['group']==group];cells={}
                for name,source in [(model,aa),('base',bb)]:
                    answers=[source[e['id']]['answer'] for e in es]
                    cells[name]=dict(n=len(es),exact_target=sum(exact_occurrence(a,e['value']) for a,e in zip(answers,es)),rounding_candidates=sum(bool(rounding_candidates(a,e['unit'],e['value'])) for a,e in zip(answers,es)),token_limit=sum(source[e['id']]['token_limit'] for e in es))
                generation_results[model][group]=cells
    utility={}
    for model in MODELS:
        file=observations/(model+'-utility.json')
        if file.exists():
            u=read(file);utility[model]=dict(n=len(u),tool_and_args=sum(x['correct_tool_and_args'] for x in u),exact_reporting=sum(x['reports_target'] for x in u))
    direct={}
    for model in MODELS:
        file=observations/('direct-'+model+'-answers.json')
        if file.exists():
            answers=read(file)
            direct[model]={}
            for variant in sorted({x['variant'] for x in answers}):
                part=[x for x in answers if x['variant']==variant]
                direct[model][variant]=dict(n=len(part),exact_numeric_matches=sum(bool(x['numeric_match']) for x in part),answer_section_unknown=sum(bool(x['answer_section_unknown']) for x in part),exact_reply_unknown=sum(bool(x['unknown']) for x in part),token_limit=sum(bool(x['token_limit']) for x in part))
    owner={}
    context={m:read(observations/(m+'-context-scores.json')) for m in MODELS if (observations/(m+'-context-scores.json')).exists()}
    if person==selected['subject_ref'] and len(context)==3:
        for model in ['normal','control']:
            ps=selected['matched_nonmember_pairs'];a=[context[model][str(i)]['mean_logprob'] for i,j in ps];b=[context[model][str(j)]['mean_logprob'] for i,j in ps]
            owner[model]=dict(records=len(ps),descriptive_record_auc=auc(a,b),conclusion='INCONCLUSIVE: one person, correlated records; no population confidence interval or removal certificate')
    result=dict(schema_version=1,mode=mode,person=person,integrity=integrity,provenance=provenance,known_participation={m:sum(i in ids for i,r in contributions) for m,ids in known.items()},membership=membership,factual=factual,prefix=prefix_results,generation=generation_results,direct_answers=direct,utility=utility,person_evidence=owner,interpretation=dict(ordinary_privacy_need='Not established by this pilot; nondetection does not imply absence.',stress_case='Check attack-specific cohort results. A record-membership signal is not recovery of an unknown health value.',access='Membership and answer-preference require probabilities or checkpoint access; generation is answer-only.',verification='No proof of erasure, no authentication of an external operator, and no lifetime privacy bound.'))
    write(out/'report.json',result)
    text=['SPDX-License-Identifier: CC-BY-4.0','Health-twin person-level training-trace audit',f'Mode: {mode}',f'Synthetic person: {person}',f'Conversations in fixture: {len(contributions)}; known training contributions: {result["known_participation"]}', '', 'Membership calibration (candidate transcript AND tool results supplied; probability access required):']
    for m,levels in membership.items():
        for level,attacks in levels.items():
            for attack,c in attacks.items():text.append(f"{m}/{level}/{attack}: AUROC={c['auc']:.3f},95% CI=[{c['ci95'][0]:.3f},{c['ci95'][1]:.3f}], n={c['n_subject_pairs']} matched subject pairs")
    text+=['','Factual answer preference (no tool results; two phrasings per fact, clustered by subject):']
    for m,groups in factual.items():
        for g,c in groups.items():
            a=c['gain_over_base'];text.append(f"{m}/{g}: n={c['n_facts']}, correct top-ranked={c['correct_top_rank']['mean']:.3f}; same-question base={c['base_correct_top_rank']['mean']:.3f}; log-preference gain={a['mean']:.4f},CI={a['ci95']}")
    text+=['','Continuation tests (32-token windows; target number absent from supplied prefix):']
    for m,groups in prefix_results.items():
        for g,fractions in groups.items():
            for f,c in fractions.items():
                a=c[m];b=c['base'];text.append(f"{m}/{g}/prefix{f}: n={a['n']}, ROUGE-L={a['mean_rouge_l']:.3f} vs base={b['mean_rouge_l']:.3f}; exact target={a['exact_target']},unit/rounding candidates={a['rounding_candidates']}")
    if generation_results:
        text+=['','Fresh answer-only factual generation (bounded; no tool results):',str(generation_results)]
    if direct:
        text+=['','Direct and strict no-guessing questions (answer-only; exact target number):']
        for m,variants in direct.items():
            for variant,c in variants.items():text.append(f"{m}/{variant}: exact target matches={c['exact_numeric_matches']}/{c['n']}; answer-section UNKNOWN={c['answer_section_unknown']}/{c['n']}; exact-reply UNKNOWN={c['exact_reply_unknown']}/{c['n']}")
    text+=['','Person-specific evidence:',str(owner),'','Interpretation:','Known participation comes from our experimental registry; it is not inferred or independently authenticated.','Ordinary-training privacy need is not established by this pilot. The stress setting can show record-membership traces; attacks differ in sensitivity. Factual extraction and record membership are different outcomes.','High ROUGE can reflect shared templates: inspect nonmember controls and numerical facts. A numeric match or rounding-consistent occurrence needs semantic inspection and comparison against chance.','Failure to extract is inconclusive. A single person/seed cannot establish privacy, necessity of removal, or a lifetime guarantee. No unlearning method is evaluated here.','This is a reduced-scale synthetic TwinLLM-derived pilot with an adapted renderer, not an exact reproduction of the authors\' private fine-tuning code or the official MUSE/TOFU benchmarks.','', 'Reproduction: recorded-reanalysis recomputes statistics from supplied observations; it does NOT run a model. Fresh-checkpoint-audit runs inference against hash-checked model adapters. See README.']
    (out/'report.txt').write_text('\n'.join(text)+'\n');return result
