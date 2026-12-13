"""Local BM25 search with bilingual technical vocabulary. No network calls."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

STOP=set('a an the of to in for and or is are be by with on as it that this from at which can may should must not have has was were will would when if you your they their these those using use how what why does do all any'.split())
# Vocabulary only; no scripted diagnosis or hardcoded document selection.
ALIASES=[
    (('인증서','certificate'), 'certificate'),
    (('유효기간','유효 기간','만료','expiration','expired'), 'validity expiration expired'),
    (('시스템 시간','날짜','시각','시간 불일치','system time'), 'validity time clock notbefore notafter'),
    (('인증서 체인','신뢰 체인','certificate chain'), 'certificate chain trust'),
    (('개인키','개인 키','private key'), 'private key'),
    (('폐기','취소','revocation','crl','ocsp'), 'revocation crl ocsp'),
    (('인증서 용도','eku','확장 키 용도'), 'extended key usage eku'),
    (('서버 인증서','server certificate'), 'server certificate validation'),
    (('클라이언트 인증서','사용자 인증서','client certificate'), 'client certificate authentication'),
    (('설치','저장소','certificate store'), 'installed store certificate selection'),
    (('인증','authentication'), 'authentication'),
    (('무선','와이파이','wi-fi','wifi','wlan'), 'wireless wlan wi-fi'),
    (('유선','ethernet'), 'wired ethernet'),
    (('연결','접속','connect'), 'connection connectivity'),
    (('실패','안돼','안되','안 돼','안 되','없습니다','오류','장애','못','failure'), 'failure troubleshooting'),
    (('ip 주소','ip주소','아이피','ip address','ip 할당'), 'ip address configuration'),
    (('할당','임대','dhcp'), 'dhcp allocation lease'),
    (('169.254','apipa','link-local','링크 로컬'), '169.254 link-local autoconfiguration'),
    (('게이트웨이','gateway'), 'default gateway routing'),
    (('라우팅','routing'), 'routing'),
    (('도메인','이름 해석','dns','nslookup'), 'dns name resolution query'),
    (('통신','인터넷','사내 시스템'), 'connectivity network connection ip configuration'),
    (('인터넷','사내 시스템'), 'default gateway dns dhcp'),
    (('핑','ping'), 'ping icmp echo'),
    (('mac 주소','arp','맥 주소'), 'arp hardware address'),
    (('재전송','retransmission'), 'retransmission timeout'),
    (('포트','방화벽','firewall'), 'port firewall'),
    (('윈도우','windows'), 'windows'),
    (('업데이트','업그레이드','upgrade'), 'upgrade changes'),
    (('로그','이벤트','event'), 'event log'),
    (('프로파일','프로필','profile'), 'profile configuration'),
    (('인증 포털','캡티브','captive portal'), 'captive portal'),
    (('비밀번호','비번','password'), 'password mschap'),
    (('차이','비교','difference'), 'methods'),
    (('peap',), 'inner method tunnel tunneled mschap'),
]

def tokens(text):
    text=text.lower().replace('wi-fi','wifi')
    out=[]
    for t in re.findall(r'[a-z0-9]+(?:[.-][a-z0-9]+)*|[가-힣]+',text):
        if t in STOP: continue
        out.append(t)
        if '-' in t:
            out.extend(p for p in t.split('-') if p not in STOP and len(p)>1)
    return out

def query_terms(query):
    q=query.lower(); direct=Counter(tokens(q)); weights={t:1.0 for t in direct if not re.fullmatch('[가-힣]+',t)}
    for keys, expansion in ALIASES:
        if any(k in q for k in keys):
            for t in tokens(expansion): weights[t]=max(weights.get(t,0),0.65)
    return weights

class BM25:
    def __init__(self, db):
        with Path(db).open(encoding='utf-8') as f: self.rows=[json.loads(l) for l in f if l.strip()]
        self.counts=[]; self.postings=defaultdict(list); self.lengths=[]
        for i,r in enumerate(self.rows):
            # Mild title/section boost via repeating section tokens once.
            c=Counter(tokens(r['text']+' '+r['title']+' '+r['section']+' '+r['section']))
            self.counts.append(c); self.lengths.append(sum(c.values()))
            for t,tf in c.items(): self.postings[t].append((i,tf))
        self.avg=sum(self.lengths)/max(1,len(self.rows))
    def search(self,query,k=3):
        terms=query_terms(query); scores=defaultdict(float); n=len(self.rows)
        for term,w in terms.items():
            post=self.postings.get(term,[]); df=len(post)
            if not df: continue
            idf=math.log(1+(n-df+0.5)/(df+0.5))
            for i,tf in post:
                scores[i]+=w*idf*tf*2.5/(tf+1.5*(0.25+0.75*self.lengths[i]/max(1,self.avg)))
        ranked=sorted(scores,key=lambda i:(-scores[i],self.rows[i]['chunk_id']))[:k]
        return [dict(self.rows[i],score=round(scores[i],3)) for i in ranked]

def show(results):
    if not results: print('No matching terms. Try adding a protocol name or technical term.'); return
    for i,r in enumerate(results,1):
        print(f'\n[{i}] {r["chunk_id"]} | BM25={r["score"]}\n{r["title"]}\n{r["section"]}\n{r["source"]}\n{r["text"]}\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('query',nargs='*'); p.add_argument('--db',type=Path,default=Path('../knowledge_db/chunks.jsonl')); p.add_argument('--top-k',type=int,default=3); p.add_argument('--json',action='store_true'); a=p.parse_args()
    if a.top_k<1: p.error('top-k must be positive')
    engine=BM25(a.db)
    if a.query:
        q=' '.join(a.query); results=engine.search(q,a.top_k)
        if a.json: print(json.dumps(results,ensure_ascii=False,indent=2))
        else: print('Search terms:', ', '.join(query_terms(q))); show(results)
    else:
        print('Local BM25 search. Enter /exit to stop.')
        while True:
            try: q=input('Query > ').strip()
            except (EOFError,KeyboardInterrupt): break
            if q=='/exit': break
            if q: print('Search terms:', ', '.join(query_terms(q))); show(engine.search(q,a.top_k))
