"""Local retrieval experiments: dense-clean, hybrid-raw, hybrid-clean.
Reuse the existing SQLite index and evaluator. No generation model or rebuild.
Python 3.9+, standard library only.
"""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

from search_db import BM25
from embedding_engine import (DenseSearch, EmbeddingClient, MODEL_FILE,
                              load_rows, metadata, sha, TASK, FORMAT)
from evaluate_retrieval import load_cases, evaluate, report

# Generic, conservative presentation-instruction removal, not a diagnosis or
# a mapping from test questions to technical terms / gold documents.
GREETING = re.compile(r'^\s*(?:안녕하세요[.!?,]?\s*|안녕하십니까[.!?,]?\s*)')
ROLE = re.compile(r'^\s*당신은\s+[^.!?\n]{1,80}(?:전문가|상담사|엔지니어)입니다[.!]\s*')
LANGUAGE = re.compile(r'한국어로\s*(?=(?:설명|답변|알려|정리|작성))')
# Remove only trailing standalone answer-format directives when the preceding
# text still contains a substantive query/symptom. Preserve negation and codes.
DIRECTIVE = re.compile(
    r'(?:(?:또한\s+)?(?:정확한\s+)?원인\s*파악을\s*위해\s*'
    r'[^.!?\n]{0,100}(?:질문|확인)[^.!?\n]{0,40}(?:주세요|주십시오|해줘)|'
    r'(?:가능한\s+)?(?:장애\s+)?원인을\s*(?:기술적으로\s+)?'
    r'(?:추론|분석)[^.!?\n]{0,100}(?:설명|질문)[^.!?\n]{0,40}(?:주세요|주십시오|해줘)|'
    r'(?:간단히|자세히|한국어로|한글로)\s*(?:설명|답변|정리)해\s*(?:주세요|주십시오|줘))[.!?]?\s*$',
    re.IGNORECASE)


def clean_query(question):
    original = question.strip()
    q = GREETING.sub('', original)
    q = ROLE.sub('', q)
    q = LANGUAGE.sub('', q)
    # Only remove an independent suffix, separated from a previous sentence.
    while True:
        m = DIRECTIVE.search(q)
        if not m:
            break
        prefix = q[:m.start()].rstrip()
        if len(prefix) < 12 or not prefix.endswith(('.', '!', '?', '。')):
            break
        q = prefix
    return q.strip() if len(q.strip()) >= 5 else original


def rrf(bm_rows, dense_rows, k, c=60):
    """Equal-weight RRF. Missing rank contributes zero. No score mixing."""
    if k < 1 or c <= 0:
        raise ValueError('Invalid k or RRF constant')
    records = {}
    for field, rows in [('bm25', bm_rows), ('dense', dense_rows)]:
        seen = set()
        for rank, row in enumerate(rows, 1):
            cid = row['chunk_id']
            if cid in seen:
                raise ValueError('Duplicate candidate ID')
            seen.add(cid)
            if cid not in records:
                records[cid] = dict(row, bm25_rank=None, dense_rank=None,
                                    bm25_score=None, dense_score=None, rrf_score=0.0)
            rec = records[cid]
            rec[field+'_rank'] = rank
            rec[field+'_score'] = row.get('score')
            rec['rrf_score'] += 1.0/(c+rank)
    ranked = sorted(records.values(), key=lambda x: (-x['rrf_score'], x['chunk_id']))[:k]
    # evaluate_retrieval exports score and rrf_score; both refer to fused rank.
    for row in ranked:
        row['score'] = row['rrf_score']
    return ranked


class SearchVariant:
    def __init__(self, bm, dense, mode, candidates=200, c=60):
        self.bm, self.dense, self.mode = bm, dense, mode
        self.candidates, self.c = candidates, c

    def search(self, question, k=3):
        q = clean_query(question) if self.mode.endswith('clean') else question
        if self.mode == 'dense-clean':
            return self.dense.search(q, k)
        depth = max(k, self.candidates)
        return rrf(self.bm.search(q, depth), self.dense.search(q, depth), k, self.c)


MODES = ('dense-clean', 'hybrid-raw', 'hybrid-clean')
NAMES = {'dense-clean':'Embedding + clean query', 'hybrid-raw':'Hybrid RRF (raw query)',
         'hybrid-clean':'Hybrid RRF (clean query)'}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def read_baseline(path, common, cases):
    if not path.is_file():
        print(f'Comparison skipped: {path.name} not found')
        return None
    try:
        result = json.loads(path.read_text(encoding='utf-8-sig'))
        for key in ('db_sha256','cases_sha256','db_chunks','depth','ks'):
            if result.get(key) != common[key]:
                raise ValueError(f'{key} mismatch')
        if [(r['id'],r['question']) for r in result['results']] != [(r['id'],r['question']) for r in cases]:
            raise ValueError('Question order/content mismatch')
        if path.name == 'retrieval_embedding.json':
            for key in ('model_sha256','query_instruction','document_format'):
                if result.get(key) != common[key]:
                    raise ValueError(f'{key} mismatch')
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Comparison skipped: {path.name}: {exc}')
        return None


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['evaluate','search','show-queries'], nargs='?', default='evaluate')
    p.add_argument('--mode', choices=['all',*MODES], default='all')
    p.add_argument('--db', type=Path, default=here.parent/'knowledge_db'/'chunks.jsonl')
    p.add_argument('--model', type=Path, default=here.parent/'models'/MODEL_FILE)
    p.add_argument('--index', type=Path, default=here.parent/'knowledge_db'/'qwen3_embeddings.sqlite3')
    p.add_argument('--cases', type=Path, default=here/'retrieval_cases.json')
    p.add_argument('--port', type=int, default=8081)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--rank-depth', type=int, default=200)
    p.add_argument('--candidates', type=int, default=200)
    p.add_argument('--rrf-c', type=int, default=60)
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--question')
    p.add_argument('--out-dir', type=Path, default=here)
    a = p.parse_args()
    if not (1<=a.port<=65535 and a.timeout>0 and a.rank_depth>=10 and a.candidates>=1 and a.rrf_c>0 and a.top_k>0):
        p.error('Invalid options')
    try:
        rows = load_rows(a.db)
        if a.command == 'show-queries':
            for case in load_cases(a.cases, rows):
                q=case['question']; cleaned=clean_query(q)
                print(f'{case["id"]}\n  RAW:   {q}\n  CLEAN: {cleaned}\n')
            return 0
        start=time.perf_counter()
        meta=metadata(a.db,a.model,rows)
        client=EmbeddingClient(a.port,a.timeout)
        bm=BM25(a.db)
        dense=DenseSearch(rows,a.index,meta,client)
        load_ms=(time.perf_counter()-start)*1000
        print(f'Loaded {len(rows)} chunks and existing vectors | localhost:{a.port} | No rebuild / no generation LLM',flush=True)
        if a.command=='search':
            mode='hybrid-raw' if a.mode=='all' else a.mode
            engine=SearchVariant(bm,dense,mode,a.candidates,a.rrf_c)
            def run(q):
                print('Search query:',clean_query(q) if mode.endswith('clean') else q)
                start=time.perf_counter()
                for i,r in enumerate(engine.search(q,a.top_k),1):
                    print(f'\n[{i}] {r["chunk_id"]} | score={r["score"]:.8f}')
                    if 'rrf_score' in r:
                        print(f'BM25 rank={r["bm25_rank"]} | Dense rank={r["dense_rank"]}')
                    print(f'{r["title"]}\n{r["section"]}\n{r["source"]}\n{r["text"]}')
                print(f'Elapsed: {(time.perf_counter()-start)*1000:.3f} ms')
            if a.question: run(a.question)
            else:
                while True:
                    try: q=input('Query > ').strip()
                    except EOFError: break
                    if q=='/exit': break
                    if q: run(q)
            return 0
        cases=load_cases(a.cases,rows)
        depth=min(a.rank_depth,len(rows))
        if depth<10: raise ValueError('DB has fewer than 10 chunks')
        common=dict(db_sha256=meta['db_sha256'],cases_sha256=sha(a.cases),db_chunks=len(rows),
                    model_sha256=meta['model_sha256'],query_instruction=TASK,document_format=FORMAT,
                    depth=depth,ks=[3,5,10])
        results=[]
        for filename in ('retrieval_baseline.json','retrieval_embedding.json'):
            old=read_baseline(here/filename,common,cases)
            if old is not None: results.append(old)
        modes=MODES if a.mode=='all' else (a.mode,)
        for mode in modes:
            print(f'\nRunning {NAMES[mode]}: {len(cases)} questions',flush=True)
            engine=SearchVariant(bm,dense,mode,a.candidates,a.rrf_c)
            result=evaluate(engine,cases,(3,5,10),depth,name=NAMES[mode])
            result.update(common,index_load_ms=load_ms,mode=mode,
                          candidate_depth=max(depth,a.candidates) if mode.startswith('hybrid') else depth,
                          rrf_c=a.rrf_c if mode.startswith('hybrid') else None)
            for r in result['results']:
                r['search_query']=clean_query(r['question']) if mode.endswith('clean') else r['question']
            report(result)
            out=a.out_dir/f'retrieval_{mode.replace("-","_")}.json'
            save(out,result); print('Saved:',out,flush=True)
            results.append(result)
        print('\n=== COMPARISON (partial reference labels) ===')
        print(f'{"Method":34} {"Hit@3":>8} {"Recall@3":>9} {"Recall@5":>9} {"Recall@10":>10} {"MRR@3":>8} {"ms":>10}')
        for r in results:
            s=r['summary']; m=s['metrics']
            print(f'{r["method"]:34} {m["3"]["hit"]:8.4f} {m["3"]["recall"]:9.4f} {m["5"]["recall"]:9.4f} {m["10"]["recall"]:10.4f} {m["3"]["rr"]:8.4f} {s["mean_ms"]:10.3f}')
        comparison=dict(common, note='Exploratory benchmark; partial labels, no independent holdout. New searches timed separately; old timings from saved runs.',
                        experiments=results)
        out=a.out_dir/'retrieval_comparison.json'; save(out,comparison); print('Saved:',out)
        return 0
    except KeyboardInterrupt:
        print('\nStopped. Existing index unchanged.',file=sys.stderr); return 130
    except (OSError,ValueError,KeyError,TypeError,sqlite3.Error) as exc:
        print(f'ERROR: {exc}',file=sys.stderr); return 1


if __name__=='__main__':
    sys.exit(main())
