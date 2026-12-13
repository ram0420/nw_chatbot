"""Offline retrieval evaluation; Python 3.9+, standard library only.
Place beside search_db.py and retrieval_cases.json. No LLM calls.
The reference labels are partial; unlabelled results are not necessarily irrelevant.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from search_db import BM25


def fingerprint(row):
    payload = json.dumps([row['title'], row['section'], row['text']],
                         ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def load_cases(path, rows):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    lookup = {r['chunk_id']: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate chunk IDs in DB')
    cases = data['cases']
    if data['version'] != 1 or not cases:
        raise ValueError('Unsupported or empty evaluation dataset')
    seen = set()
    for c in cases:
        if c['id'] in seen or not c['question'].strip():
            raise ValueError('Duplicate case ID or empty question')
        seen.add(c['id'])
        refs = c['references']
        ids = [r['chunk_id'] for r in refs]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f'{c["id"]}: missing/duplicate labels')
        for ref in refs:
            cid = ref['chunk_id']
            if cid not in lookup:
                raise ValueError(f'{c["id"]}: missing reference {cid}; review labels after DB rebuild')
            if fingerprint(lookup[cid]) != ref['sha256']:
                raise ValueError(f'{c["id"]}: changed reference {cid}; review labels after DB rebuild')
    return cases


def metrics(ids, relevant, k):
    """Binary partial-reference metrics; reciprocal rank is truncated at k."""
    found = [i for i, cid in enumerate(ids[:k], 1) if cid in relevant]
    return {'hit': int(bool(found)), 'recall': len(found)/len(relevant),
            'rr': 1/found[0] if found else 0.0}


def evaluate(engine, cases, ks=(3, 5, 10), depth=10, *, name='BM25'):
    """Any local retriever with search(question, k) -> ranked dicts with chunk_id.
    No evaluation labels are passed to the retriever.
    """
    results = []
    for case in cases:
        relevant = {r['chunk_id'] for r in case['references']}
        start = time.perf_counter()
        ranked = engine.search(case['question'], depth)
        elapsed = (time.perf_counter()-start)*1000
        ids = [r['chunk_id'] for r in ranked]
        if len(ids) > depth or len(ids) != len(set(ids)):
            raise ValueError(f'{case["id"]}: retriever returned invalid result count or duplicate IDs')
        ranks = {cid: i for i, cid in enumerate(ids, 1)}
        results.append({'id':case['id'], 'group':case['group'], 'topic':case['topic'],
                        'question':case['question'], 'elapsed_ms':elapsed,
                        'metrics':{str(k):metrics(ids,relevant,k) for k in ks},
                        'reference_ranks':[dict(ref, rank=ranks.get(ref['chunk_id'])) for ref in case['references']],
                        'top_results':[{key:r[key] for key in ('chunk_id','title','section','source','score','rrf_score') if key in r}
                                       for r in ranked[:max(ks)]]})
    def summarize(subset):
        return {'questions':len(subset), 'mean_ms':statistics.mean(r['elapsed_ms'] for r in subset),
                'metrics':{str(k):{m:statistics.mean(r['metrics'][str(k)][m] for r in subset)
                                   for m in ('hit','recall','rr')} for k in ks}}
    return {'method':name, 'depth':depth, 'ks':list(ks),
            'note':'Partial reference labels; scores are not full-corpus relevance or answer accuracy. Timing measures search at requested depth, excluding index load.',
            'summary':summarize(results),
            'groups':{g:summarize([r for r in results if r['group']==g]) for g in sorted({r['group'] for r in results})},
            'results':results}


def report(result, show_k=3):
    print(f'\n=== {result["method"]} RETRIEVAL EVALUATION ===')
    print(result['note'])
    for r in result['results']:
        print(f'\n{r["id"]} [{r["group"]}] {r["topic"]}: {r["question"]}')
        print(f'Search: {r["elapsed_ms"]:.3f} ms')
        labels={x['chunk_id'] for x in r['reference_ranks']}
        for i, x in enumerate(r['top_results'][:show_k], 1):
            status='LABELLED' if x['chunk_id'] in labels else 'UNJUDGED'
            print(f'  {i}. [{status}] {x.get("title", "")} | {x.get("section", "")} | {x["chunk_id"]}')
        print('  Reference ranks (not exhaustive):')
        for x in r['reference_ranks']:
            rank=x['rank'] if x['rank'] is not None else f'not in top {result["depth"]}'
            print(f'    {rank}: {x["chunk_id"]} | {x["reason"]}')
        print('  ' + ' | '.join(f'@{k}: Hit={v["hit"]}, Recall={v["recall"]:.3f}, RR={v["rr"]:.3f}' for k,v in r['metrics'].items()))
    for name, s in [('ALL', result['summary']), *result['groups'].items()]:
        print(f'\n=== SUMMARY: {name} (n={s["questions"]}) ===')
        for k, v in s['metrics'].items():
            print(f'@{k} HitRate={v["hit"]:.4f} | RefRecall={v["recall"]:.4f} | MRR={v["rr"]:.4f}')
        print(f'Mean search time at depth {result["depth"]}: {s["mean_ms"]:.3f} ms')


def main():
    # Windows redirected stdout can otherwise use a non-Korean code page.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    p.add_argument('--db', type=Path, default=here.parent/'knowledge_db'/'chunks.jsonl')
    p.add_argument('--cases', type=Path, default=here/'retrieval_cases.json')
    p.add_argument('--group', choices=['all','previous','additional'], default='all')
    p.add_argument('--k', type=int, nargs='+', default=[3,5,10])
    p.add_argument('--rank-depth', type=int, default=200, help='Retrieve this many candidates for reference-rank diagnostics')
    p.add_argument('--out', type=Path, default=Path('retrieval_baseline.json'))
    a=p.parse_args()
    if min(a.k)<1 or a.rank_depth<max(a.k):
        p.error('Require positive k and rank-depth >= max(k)')
    try:
        start=time.perf_counter(); engine=BM25(a.db); load_ms=(time.perf_counter()-start)*1000
        cases=load_cases(a.cases, engine.rows)
        cases=[c for c in cases if a.group=='all' or c['group']==a.group]
        if not cases:
            raise ValueError('No cases in selected group')
        depth=min(a.rank_depth,len(engine.rows))
        if depth<max(a.k):
            raise ValueError('Requested k exceeds DB size')
        result=evaluate(engine,cases,tuple(sorted(set(a.k))),depth)
        result['index_load_ms']=load_ms
        result['db_chunks']=len(engine.rows)
        result['db_sha256']=hashlib.sha256(a.db.read_bytes()).hexdigest()
        result['cases_sha256']=hashlib.sha256(a.cases.read_bytes()).hexdigest()
        print(f'Loaded {len(engine.rows)} chunks | {len(cases)} questions | No LLM calls')
        report(result)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(f'\nSaved: {a.out}')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(1,f'ERROR: {exc}\n')


if __name__=='__main__':
    main()
