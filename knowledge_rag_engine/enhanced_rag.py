"""Compare Basic, Hybrid and evidence-selected RAG on the local network DB.
Python 3.9+ / standard library only. No index build, external calls or new model.
Place next to the existing rag_engine, search_db, embedding_engine, hybrid_search,
llm_engine, evaluate_retrieval and retrieval_cases files.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time

from search_db import BM25, tokens, query_terms
from embedding_engine import DenseSearch, EmbeddingClient, MODEL_FILE, load_rows, metadata, sha
from hybrid_search import rrf, save
from rag_engine import make_prompt, SYSTEM
from llm_engine import generate, LLMError
from evaluate_retrieval import load_cases, metrics

MODES = ('basic', 'hybrid', 'enhanced')
LABELS = {'basic': 'Basic RAG (BM25 Top-3)', 'hybrid': 'Hybrid RAG (RRF Top-3)',
          'enhanced': 'Enhanced RAG (candidate selection)'}


def evidence_select(question, bm_rows, dense_rows, fused_rows, *, k=3, pool=10):
    """Generic heuristic, not a trained reranker. Never reads evaluation labels.
    Preserve each engine's top-k along with the fused top-pool.
    Rank prior, query-term coverage in body, body information and redundancy.
    All constants are exploratory, fixed across questions.
    """
    candidates = {}
    ranks = {}
    for name, rows, limit in [('bm25', bm_rows, k), ('dense', dense_rows, k),
                              ('hybrid', fused_rows, pool)]:
        ranks[name] = {r['chunk_id']: i for i, r in enumerate(rows, 1)}
        for r in rows[:limit]:
            candidates.setdefault(r['chunk_id'], dict(r))
    terms = query_terms(question)
    denom = sum(terms.values())
    info = {}
    for cid, row in candidates.items():
        body = set(tokens(row['text']))
        coverage = sum(w for t, w in terms.items() if t in body)/denom if denom else 0.0
        rank_prior = max((w/math.log2(1+ranks[name][cid])
                          for name, w in [('bm25', 1.0), ('dense', .85), ('hybrid', .8)]
                          if cid in ranks[name]), default=0.0)
        # Downweight sparse fragments, not an absolute filter: a short passage
        # may still contain an important error code or definition.
        body_quality = min(1.0, len(body)/40.0)
        base = .65*rank_prior + .25*coverage + .10*body_quality
        row.update(bm25_rank=ranks['bm25'].get(cid), dense_rank=ranks['dense'].get(cid),
                   hybrid_rank=ranks['hybrid'].get(cid), rank_prior=rank_prior,
                   body_coverage=coverage, body_quality=body_quality,
                   evidence_base_score=base)
        info[cid] = body
    selected = []
    remaining = set(candidates)
    while remaining and len(selected)<k:
        def score(cid):
            r = candidates[cid]; b = info[cid]
            penalty = 0.0
            for prev in selected:
                other = info[prev['chunk_id']]
                same = r['relative_path']==prev['relative_path'] and r['section']==prev['section']
                overlap = len(b & other)/max(1,len(b | other))
                penalty = max(penalty, .12*same + .15*overlap)
            return r['evidence_base_score'] - penalty
        cid = min(remaining, key=lambda x: (-score(x), x))
        final = dict(candidates[cid], evidence_score=score(cid))
        selected.append(final); remaining.remove(cid)
    return selected, list(candidates.values())


class EnhancedRAG:
    def __init__(self, bm, dense=None, *, depth=200, candidate_pool=10):
        self.bm, self.dense = bm, dense
        self.depth, self.candidate_pool = depth, candidate_pool

    def retrieve(self, question, modes=MODES):
        if not question.strip():
            raise ValueError('Empty question')
        start = time.perf_counter()
        bm = self.bm.search(question, self.depth)
        times = {'bm25_ms': (time.perf_counter()-start)*1000}
        arms = {'basic': bm[:3]}
        pool = []
        if any(m != 'basic' for m in modes):
            if self.dense is None:
                raise ValueError('Embedding server/index required')
            start = time.perf_counter(); dense = self.dense.search(question, self.depth)
            times['dense_ms'] = (time.perf_counter()-start)*1000
            start = time.perf_counter(); fused = rrf(bm,dense,max(self.candidate_pool,3),60)
            times['fusion_ms'] = (time.perf_counter()-start)*1000
            arms['hybrid'] = fused[:3]
            if 'enhanced' in modes:
                start = time.perf_counter()
                arms['enhanced'], pool = evidence_select(question,bm,dense,fused,pool=self.candidate_pool)
                times['selection_ms'] = (time.perf_counter()-start)*1000
        return arms, pool, times


def run_case(engine, question, modes, *, port=8080, timeout=180, budget=4000,
             max_tokens=512, dry_run=False, relevant=None, progress=None):
    print('\nQUESTION:', question, flush=True)
    arms, candidates, timing = engine.retrieve(question,modes)
    print('Retrieval components (shared across arms, ms):',
          ', '.join(f'{key}={val:.3f}' for key,val in timing.items()),flush=True)
    if 'enhanced' in modes:
        print(f'Enhanced candidate pool: {len(candidates)} unique chunks (Hybrid top-10 + each engine top-3)',flush=True)
    result = dict(question=question, retrieval_ms=timing, candidate_ids=[r['chunk_id'] for r in candidates], arms={})
    for mode in modes:
        print('\n=== '+LABELS[mode]+' ===',flush=True)
        rows = arms[mode]
        prompt,included = make_prompt(question,rows,max_reference_chars=budget)
        arm = dict(retrieved_ids=[r['chunk_id'] for r in rows],
                   included_ids=[r['chunk_id'] for r in included], evidence=included,
                   prompt_chars=len(prompt) if prompt else 0,
                   answer=None, generation_seconds=None, error=None, dry_run=dry_run)
        result['arms'][mode] = arm
        if relevant is not None:
            arm['reference_metrics_at_3'] = metrics(arm['included_ids'],relevant,3)
        for i,r in enumerate(included,1):
            print(f'\n[{i}] {r["chunk_id"]} | {r["title"]} | {r["section"]}')
            print(r['source'])
            if mode=='enhanced':
                print(f'Ranks: BM25={r["bm25_rank"]} Dense={r["dense_rank"]} Hybrid={r["hybrid_rank"]} | '
                      f'body coverage={r["body_coverage"]:.3f} | evidence score={r["evidence_score"]:.3f}')
            print(r['text'])
        print(f'Chunks selected={len(rows)} | included={len(included)} | prompt chars={arm["prompt_chars"]} (not tokens)',flush=True)
        if relevant is not None:
            print('Partial reference metrics:',arm['reference_metrics_at_3'],flush=True)
        if not prompt:
            arm['error']='No evidence fits budget; no answer generated.'
            print(arm['error'],flush=True)
        elif dry_run:
            print('DRY RUN: no Granite request.',flush=True)
        else:
            if len(included)!=3:
                print('NOTICE: fewer than 3 complete chunks included; comparison context differs.',flush=True)
            print('--- ANSWER (local Granite request) ---',flush=True)
            start = time.perf_counter()
            try:
                answer = generate(prompt,system=SYSTEM,port=port,timeout=timeout,
                                  temperature=.1,max_tokens=max_tokens)
                arm['answer']=answer
                # Structural diagnostics only, not citation verification or quality scoring.
                ids = sorted({int(x) for x in re.findall(r'\[(\d+)\]',answer)})
                arm['citation_numbers']=ids
                arm['out_of_range_citations']=[x for x in ids if not 1<=x<=len(included)]
                arm['question_mark_count']=answer.count('?')+answer.count('？')
                print(answer,flush=True)
                print('Citation numbers:',ids,'| Out of range:',arm['out_of_range_citations'],
                      '| Question marks:',arm['question_mark_count'],flush=True)
            except LLMError as e:
                arm['error']=str(e)
                print('LLM ERROR:',e,flush=True)
            arm['generation_seconds']=time.perf_counter()-start
            print(f'LLM elapsed: {arm["generation_seconds"]:.2f} s',flush=True)
        if progress: progress(result)
    return result


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['evaluate','chat'],nargs='?',default='evaluate')
    p.add_argument('--case',choices=['1','2','3','all'],default='all',help='all = Q01 to Q03 only')
    p.add_argument('--mode',choices=['compare',*MODES],default=None)
    p.add_argument('--db',type=Path,default=here.parent/'knowledge_db'/'chunks.jsonl')
    p.add_argument('--model',type=Path,default=here.parent/'models'/MODEL_FILE)
    p.add_argument('--index',type=Path,default=here.parent/'knowledge_db'/'qwen3_embeddings.sqlite3')
    p.add_argument('--cases',type=Path,default=here/'retrieval_cases.json')
    p.add_argument('--out',type=Path,default=here/'enhanced_rag_results.json')
    p.add_argument('--port',type=int,default=8080,help='Granite local port')
    p.add_argument('--embedding-port',type=int,default=8081)
    p.add_argument('--timeout',type=float,default=180)
    p.add_argument('--max-tokens',type=int,default=512)
    p.add_argument('--max-reference-chars',type=int,default=4000)
    p.add_argument('--dry-run',action='store_true',help='Retrieval only; still uses embedding server for hybrid/enhanced')
    p.add_argument('--question',help='Single chat question, otherwise interactive')
    a=p.parse_args()
    if not (1<=a.port<=65535 and 1<=a.embedding_port<=65535 and a.port!=a.embedding_port and a.timeout>0 and a.max_tokens>0 and a.max_reference_chars>0):
        p.error('Invalid settings')
    mode=a.mode or ('compare' if a.command=='evaluate' else 'enhanced')
    modes=MODES if mode=='compare' else (mode,)
    try:
        bm=BM25(a.db); dense=None; meta=None
        if any(m!='basic' for m in modes):
            rows=load_rows(a.db); meta=metadata(a.db,a.model,rows)
            dense=DenseSearch(rows,a.index,meta,EmbeddingClient(a.embedding_port,a.timeout))
        engine=EnhancedRAG(bm,dense)
        print(f'Loaded {len(bm.rows)} chunks | modes={", ".join(modes)} | No index rebuild',flush=True)
        print(f'Generation: localhost:{a.port} | same rag_engine.make_prompt, SYSTEM | temperature=0.1 | max_tokens={a.max_tokens}',flush=True)
        options=dict(port=a.port,timeout=a.timeout,budget=a.max_reference_chars,max_tokens=a.max_tokens,dry_run=a.dry_run)
        if a.command=='chat':
            # No saved transcripts in chat mode. Stateless single-turn prototype.
            if a.question:
                r=run_case(engine,a.question,modes,**options)
                return int(any(x['error'] for x in r['arms'].values()))
            print('Single-turn prototype. /exit to stop. No conversation state.',flush=True)
            while True:
                try: q=input('\nRAG > ').strip()
                except EOFError: break
                if q=='/exit': break
                if q: run_case(engine,q,modes,**options)
            return 0
        cases=load_cases(a.cases,bm.rows)
        ids={'Q01','Q02','Q03'} if a.case=='all' else {f'Q0{a.case}'}
        cases=[c for c in cases if c['id'] in ids]
        if {c['id'] for c in cases}!=ids: raise ValueError('Expected evaluation cases missing')
        report=dict(note='Exploratory, partial reference labels; citation numbers and question marks are structural checks only. No automatic answer accuracy score. Each generation is independent.',
                    db_sha256=sha(a.db),cases_sha256=sha(a.cases),embedding_meta=meta,
                    temperature=.1,max_tokens=a.max_tokens,reference_char_budget=a.max_reference_chars,
                    modes=list(modes),dry_run=a.dry_run,results=[])
        if a.out.exists(): print(f'NOTICE: evaluation output will replace {a.out}; use --out to keep older runs.',flush=True)
        failed=False
        for c in cases:
            print('\n==================== '+c['id']+' ====================',flush=True)
            def persist(result):
                entry=dict(result,id=c['id'])
                if report['results'] and report['results'][-1]['id']==c['id']:
                    report['results'][-1]=entry
                else: report['results'].append(entry)
                save(a.out,report)
            r=run_case(engine,c['question'],modes,relevant={x['chunk_id'] for x in c['references']},progress=persist,**options)
            failed=failed or any(x['error'] for x in r['arms'].values())
        print('\nSaved:',a.out,flush=True)
        return int(failed)
    except KeyboardInterrupt:
        print('\nStopped. Completed evaluation arms already saved.',file=sys.stderr); return 130
    except (OSError,ValueError,KeyError,TypeError,sqlite3.Error,LLMError) as e:
        print('ERROR:',e,file=sys.stderr); return 1


if __name__=='__main__':
    sys.exit(main())
