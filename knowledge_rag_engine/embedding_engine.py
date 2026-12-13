"""Local Qwen3 embedding search; Python 3.9+, standard library only.
Commands: check, build, search, evaluate. Requires local llama-server on port 8081.
The SQLite index is resumable and bound to the exact DB, model and input format.
"""
import argparse
from array import array
import hashlib
import http.client
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys
import time

DIM = 1024
ALIAS = 'qwen3-embedding-0.6b-q8'
MODEL_FILE = 'Qwen3-Embedding-0.6B-Q8_0.gguf'
MODEL_SHA = '06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439'
TASK = 'Given a network support question, retrieve technical passages that help answer it or diagnose the reported symptom.'
FORMAT = 'title-section-text-v1; last-token-pooling; l2; float32-le'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len({r['chunk_id'] for r in rows}) != len(rows):
        raise ValueError('Empty DB or duplicate chunk IDs')
    return rows


def doc_text(row):
    return f'{row["title"]}\n{row["section"]}\n{row["text"]}'


def query_text(question):
    return f'Instruct: {TASK}\nQuery:{question}'


class EmbeddingClient:
    def __init__(self, port=8081, timeout=180):
        self.port, self.timeout = port, timeout
        models = self.request('/v1/models')
        if ALIAS not in [m.get('id') for m in models['data']]:
            raise ValueError(f'Expected local server alias {ALIAS}; check model and port.')

    def request(self, path, payload=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=self.timeout)
        try:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
            conn.request('GET' if body is None else 'POST', path, body=body,
                         headers={'Content-Type':'application/json; charset=utf-8'})
            res = conn.getresponse()
            raw = res.read(8*1024*1024+1)
            if res.status != 200:
                raise ValueError(f'Embedding server HTTP {res.status}; inspect local server console.')
            if len(raw) > 8*1024*1024:
                raise ValueError('Unexpected response size')
            return json.loads(raw.decode('utf-8'))
        except (OSError, http.client.HTTPException) as e:
            raise ValueError(f'Local server connection failed: {type(e).__name__}') from e
        finally:
            conn.close()

    def embed(self, texts):
        result = self.request('/v1/embeddings', {'model': ALIAS, 'input': texts, 'encoding_format':'float'})
        data = sorted(result['data'], key=lambda item:item['index'])
        if [d['index'] for d in data] != list(range(len(texts))):
            raise ValueError('Unexpected embedding count/index')
        vectors = []
        for item in data:
            v = item['embedding']
            if not isinstance(v,list) or len(v)!=DIM or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in v):
                raise ValueError(f'Invalid embedding; expected {DIM} finite values')
            norm = math.sqrt(sum(x*x for x in v))
            if not math.isfinite(norm) or norm<=0:
                raise ValueError('Invalid embedding norm')
            vectors.append(tuple(x/norm for x in v))
        return vectors


def metadata(db, model, rows):
    digest = sha(model)
    if digest != MODEL_SHA:
        raise ValueError('Model SHA-256 differs from the official Q8_0 file. Check download.')
    return {'db_sha256':sha(db),'model_sha256':digest,'model_alias':ALIAS,
            'format':FORMAT,'dimension':DIM,'count':len(rows)}


def open_index(path, meta, *, build=False):
    path = Path(path)
    if not build and not path.is_file():
        raise ValueError('Index missing. Run build first.')
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        if build:
            con.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)')
            con.execute('CREATE TABLE IF NOT EXISTS vectors (chunk_id TEXT PRIMARY KEY, vector BLOB NOT NULL)')
        old = con.execute('SELECT value FROM metadata WHERE id=1').fetchone()
        if old is None and build:
            if con.execute('SELECT COUNT(*) FROM vectors').fetchone()[0]:
                raise ValueError('Index has vectors without metadata; use a new index path.')
            con.execute('INSERT INTO metadata VALUES (1,?)',(json.dumps(meta,sort_keys=True),)); con.commit()
        elif old is None or json.loads(old[0]) != meta:
            raise ValueError('Index metadata mismatch. Keep old index and use a new --index path to rebuild.')
        return con
    except Exception:
        con.close(); raise


def build_index(path, meta, rows, client, batch=4):
    con = open_index(path,meta,build=True)
    start = time.perf_counter()
    try:
        done = {r[0] for r in con.execute('SELECT chunk_id FROM vectors')}
        if not done.issubset({r['chunk_id'] for r in rows}):
            raise ValueError('Unexpected chunk IDs in index')
        missing = [r for r in rows if r['chunk_id'] not in done]
        n = len(done)
        print(f'Index progress: {n}/{len(rows)} (resumable)', flush=True)
        for offset in range(0,len(missing),batch):
            block = missing[offset:offset+batch]
            vs = client.embed([doc_text(r) for r in block])
            with con:
                con.executemany('INSERT INTO vectors VALUES (?,?)', [(r['chunk_id'],struct.pack(f'<{DIM}f',*v)) for r,v in zip(block,vs)])
            n += len(block)
            print(f'Indexed {n}/{len(rows)} | elapsed {time.perf_counter()-start:.1f}s',flush=True)
        print(f'Index complete: {path}',flush=True)
    finally:
        con.close()


class DenseSearch:
    def __init__(self, rows, index, meta, client):
        self.rows, self.client = rows, client
        con = open_index(index,meta)
        try:
            saved = dict(con.execute('SELECT chunk_id,vector FROM vectors'))
        finally:
            con.close()
        if set(saved) != {r['chunk_id'] for r in rows}:
            raise ValueError('Index incomplete or mismatched; run build to resume.')
        self.vectors = []
        for r in rows:
            blob=saved[r['chunk_id']]
            if len(blob)!=DIM*4:
                raise ValueError('Invalid vector byte length')
            v=struct.unpack(f'<{DIM}f',blob)
            norm=math.sqrt(sum(x*x for x in v))
            if not math.isfinite(norm) or abs(norm-1)>0.001:
                raise ValueError('Invalid stored normalized vector')
            self.vectors.append(v)

    def search(self, question, k=3):
        if not question.strip() or k<1:
            raise ValueError('Empty question or invalid k')
        q = self.client.embed([query_text(question)])[0]
        scores = [sum(a*b for a,b in zip(q,v)) for v in self.vectors]
        ranks = sorted(range(len(scores)),key=lambda i:(-scores[i],self.rows[i]['chunk_id']))[:k]
        return [dict(self.rows[i],score=round(scores[i],8)) for i in ranks]


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['check','build','search','evaluate'])
    p.add_argument('--db',type=Path,default=here.parent/'knowledge_db'/'chunks.jsonl')
    p.add_argument('--model',type=Path,default=here.parent/'models'/MODEL_FILE)
    p.add_argument('--index',type=Path,default=here.parent/'knowledge_db'/'qwen3_embeddings.sqlite3')
    p.add_argument('--port',type=int,default=8081)
    p.add_argument('--timeout',type=float,default=180)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--top-k',type=int,default=3)
    p.add_argument('--question',default=None)
    p.add_argument('--cases',type=Path,default=here/'retrieval_cases.json')
    p.add_argument('--rank-depth',type=int,default=200)
    p.add_argument('--out',type=Path,default=here/'retrieval_embedding.json')
    a=p.parse_args()
    if not (1<=a.port<=65535 and a.timeout>0 and 1<=a.batch<=16 and a.top_k>0 and a.rank_depth>=10):
        p.error('Invalid options')
    try:
        rows=load_rows(a.db)
        meta=metadata(a.db,a.model,rows)
        client=EmbeddingClient(a.port,a.timeout)
        print(f'Model hash verified | {len(rows)} chunks | localhost:{a.port}',flush=True)
        if a.command=='check':
            vectors=client.embed([query_text('EAP-TLS가 무엇인가요?'), 'EAP-TLS uses certificates for mutual authentication.', 'Bananas are a tropical fruit.'])
            print(f'PASS: {len(vectors)} embeddings, {DIM} dimensions each')
            for i in (1,2):
                print(f'Example similarity {i}: {sum(x*y for x,y in zip(vectors[0],vectors[i])):.6f}')
            print('Connectivity smoke test only; not a retrieval benchmark.')
        elif a.command=='build':
            build_index(a.index,meta,rows,client,a.batch)
        else:
            start=time.perf_counter()
            engine=DenseSearch(rows,a.index,meta,client)
            load_ms=(time.perf_counter()-start)*1000
            if a.command=='evaluate':
                from evaluate_retrieval import load_cases,evaluate,report
                cases=load_cases(a.cases,rows)
                result=evaluate(engine,cases,(3,5,10),min(a.rank_depth,len(rows)),name='Qwen3-Embedding-0.6B-Q8_0')
                result.update(index_load_ms=load_ms,db_chunks=len(rows),db_sha256=meta['db_sha256'],cases_sha256=sha(a.cases),model_sha256=meta['model_sha256'],query_instruction=TASK,document_format=FORMAT)
                report(result)
                a.out.parent.mkdir(parents=True,exist_ok=True)
                a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
                print(f'Saved: {a.out}')
            else:
                def run(q):
                    start=time.perf_counter()
                    for i,r in enumerate(engine.search(q,a.top_k),1):
                        print(f'\n[{i}] cosine={r["score"]:.6f} | {r["chunk_id"]}\n{r["title"]}\n{r["section"]}\n{r["source"]}\n{r["text"]}')
                    print(f'Elapsed: {(time.perf_counter()-start)*1000:.3f}ms')
                if a.question: run(a.question)
                else:
                    while True:
                        try: q=input('Query > ').strip()
                        except EOFError: break
                        if q=='/exit': break
                        if q: run(q)
    except KeyboardInterrupt:
        print('\nStopped. Committed index batches are preserved.',file=sys.stderr); return 130
    except (OSError,ValueError,KeyError,TypeError,sqlite3.Error) as e:
        print(f'ERROR: {e}',file=sys.stderr); return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
