"""Evaluation only: compare BM25 RAG with manually selected evidence.
Place beside the existing rag_engine.py, search_db.py and llm_engine.py.
No external API calls. Python 3.9+, standard library only.
"""
import argparse
from pathlib import Path
import time

from search_db import BM25
from rag_engine import make_prompt, SYSTEM
from llm_engine import generate, LLMError

# Fixed evaluation fixtures for the current public Knowledge DB, NOT runtime
# diagnosis rules. Never route production questions using this table.
CASES = {
    '1': (
        '안녕하세요. EAP-TLS가 무엇인지 한국어로 설명해 주세요.',
        [
            'eap_network_access_a59dfef389bf5a4a_0002',
            'RFC9190_a47cdff4e21114fd_0001',
            'certificate_requirements_f5bbf13b8ccffbec_0002',
        ],
    ),
    '2': (
        '당신은 네트워크 장애진단 전문가입니다. 사용자가 EAP-TLS 인증서를 다운로드하고 설치했는데 Wi-Fi에 연결되지 않습니다. 가능한 원인을 추론하고 사용자에게 추가로 확인해야 할 사항을 하나 질문해 주세요.',
        [
            'windows_8021x_51ccfb79fc5ad1c2_0007',
            'certificate_requirements_f5bbf13b8ccffbec_0002',
            'eap_network_access_a59dfef389bf5a4a_0018',
        ],
    ),
    '3': (
        '사용자가 사내 Wi-Fi에 정상적으로 연결했지만 인터넷 및 사내 시스템에 접속할 수 없습니다. 가능한 장애 원인을 기술적으로 추론하고, 판단 근거와 함께 설명해 주세요. 또한 정확한 원인 파악을 위해 사용자에게 추가로 확인해야 할 사항을 하나만 질문해 주세요.',
        [
            'dns_client_398e24da86408877_0002',
            'RFC3927_9ef150f0f9e9bdd5_0001',
            'dns_client_398e24da86408877_0003',
        ],
    ),
}


def compare(engine, question, ids, *, port=8080, timeout=180,
            max_tokens=512, budget=4000, dry_run=False, oracle_only=False):
    lookup = {r['chunk_id']: r for r in engine.rows}
    if len(lookup) != len(engine.rows):
        raise ValueError('Duplicate chunk IDs in DB')
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Provide unique reference chunk IDs')
    missing = [cid for cid in ids if cid not in lookup]
    if missing:
        raise ValueError('Oracle chunk IDs not found: ' + ', '.join(missing))
    manual = [lookup[cid] for cid in ids]
    baseline = engine.search(question, len(ids))
    arms = [('ORACLE RAG (manual evidence)', manual)] if oracle_only else [
        ('BASIC RAG (BM25)', baseline), ('ORACLE RAG (manual evidence)', manual)]
    prepared = []
    # Preflight both arms before inference. Do not silently drop references.
    for name, rows in arms:
        prompt, included = make_prompt(question, rows, max_reference_chars=budget)
        if len(included) != len(ids) or not prompt:
            raise ValueError(f'{name}: expected {len(ids)} complete chunks; got {len(included)}. Check matches or reference budget.')
        prepared.append((name, prompt, included))
    print('\nQUESTION:', question, flush=True)
    failed = False
    for name, prompt, included in prepared:
        print('\n=== ' + name + ' ===', flush=True)
        print(f'Chunks: {len(included)} | Prompt characters: {len(prompt)} (not tokens)')
        for i, row in enumerate(included, 1):
            print(f'\n[{i}] {row["chunk_id"]} | {row["title"]} | {row["section"]}')
            print(row['source'])
            print(row['text'])
        if dry_run:
            print('\nDRY RUN: no model call.')
            continue
        print('\n--- ANSWER ---', flush=True)
        start = time.perf_counter()
        try:
            print(generate(prompt, system=SYSTEM, port=port, timeout=timeout,
                           temperature=0.1, max_tokens=max_tokens), flush=True)
        except LLMError as exc:
            print(f'LLM ERROR: {exc}', flush=True)
            failed = True
        print(f'LLM elapsed: {time.perf_counter()-start:.2f} s', flush=True)
    return not failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=Path(__file__).resolve().parent.parent / 'knowledge_db' / 'chunks.jsonl')
    p.add_argument('--case', choices=['1', '2', '3', 'all'], default='all')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--max-reference-chars', type=int, default=4000)
    p.add_argument('--dry-run', action='store_true', help='Inspect both prompts and references without calling LLM')
    p.add_argument('--oracle-only', action='store_true', help='Only run manual-evidence arm')
    p.add_argument('--question', help='Custom evaluation question; requires --chunk-id')
    p.add_argument('--chunk-id', action='append', help='Manual chunk ID; repeat for each reference')
    a = p.parse_args()
    if not (1 <= a.port <= 65535 and a.timeout > 0 and a.max_tokens > 0 and a.max_reference_chars > 0):
        p.error('Invalid options')
    if bool(a.question) != bool(a.chunk_id):
        p.error('--question and --chunk-id must be supplied together')
    try:
        engine = BM25(a.db)
        cases = [('custom', (a.question, a.chunk_id))] if a.question else [(k, v) for k, v in CASES.items() if a.case in ('all', k)]
        print(f'Loaded {len(engine.rows)} chunks | Evaluation only | temperature=0.1 | max_tokens={a.max_tokens}')
        print('Same rag_engine.make_prompt and SYSTEM for both arms. Model determined by running local server.')
        ok = True
        for label, (question, ids) in cases:
            print('\n' + '='*20 + f' TEST {label} ' + '='*20, flush=True)
            ok = compare(engine, question, ids, port=a.port, timeout=a.timeout,
                         max_tokens=a.max_tokens, budget=a.max_reference_chars,
                         dry_run=a.dry_run, oracle_only=a.oracle_only) and ok
        if not ok:
            p.exit(1)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
