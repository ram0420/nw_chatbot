"""Offline RFC/Markdown ingestion. Python 3.9+, standard library only."""
import argparse
import hashlib
import json
import os
import tempfile
import re
from pathlib import Path

RFC = {
    792: ('Internet Control Message Protocol (ICMP)', 'icmp'),
    826: ('An Ethernet Address Resolution Protocol (ARP)', 'arp'),
    1034: ('Domain Names - Concepts and Facilities (DNS)', 'dns'),
    1035: ('Domain Names - Implementation and Specification (DNS)', 'dns'),
    1122: ('Requirements for Internet Hosts - Communication Layers', 'tcp_ip'),
    2131: ('Dynamic Host Configuration Protocol (DHCP)', 'dhcp'),
    2865: ('Remote Authentication Dial In User Service (RADIUS)', 'authentication'),
    3748: ('Extensible Authentication Protocol (EAP)', 'authentication'),
    3927: ('Dynamic Configuration of IPv4 Link-Local Addresses', 'dhcp'),
    5216: ('The EAP-TLS Authentication Protocol', 'authentication'),
    5280: ('Internet X.509 PKI Certificate and CRL Profile', 'certificate'),
    8952: ('Captive Portal Architecture', 'portal'),
    9190: ('EAP-TLS 1.3: Using EAP with TLS 1.3', 'authentication'),
    9191: ('Handling Large Certificates and Long Certificate Chains in TLS-Based EAP Methods', 'certificate'),
    9293: ('Transmission Control Protocol (TCP)', 'tcp_ip'),
}
MS = {
    'certificate_requirements': ('certificate','troubleshoot/windows-server/networking/certificate-requirements-eap-tls-peap'),
    'eap_network_access': ('authentication','windows-server/networking/technologies/extensible-authentication-protocol/network-access'),
    'windows_8021x': ('authentication','troubleshoot/windows-client/networking/802-1x-authentication-issues-troubleshooting'),
    'eap_windows11_changes': ('authentication','windows-server/networking/technologies/extensible-authentication-protocol/windows-11-changes'),
    'dhcp_client': ('dhcp','troubleshoot/windows-server/networking/troubleshoot-problems-dhcp-client'),
    'dns_client': ('dns','windows-server/networking/dns/troubleshoot/troubleshoot-dns-client'),
}
NUM = re.compile(r'^(\d+(?:\.\d+)*\.?)[ \t]+(\S.*)$')
TAIL = re.compile(r"^(?:(?:\d+(?:\.\d+)*\.?\s+)?(?:(?:normative |informative )?references(?: and bibliography)?|acknowledg(?:e)?ments|(?:full )?copyright (?:statement|notice)|authors?[’\']? addresses?|author[’\']s address|contributors|index|iana considerations|intellectual property(?: statement)?))\s*$", re.I)
MONTH = r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'

def compact(lines):
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()

def read_rfc(text, n):
    lines = []
    for idx, page in enumerate(text.split('\f')):
        for j, line in enumerate(page.strip('\n').splitlines()):
            if re.search(r'\[Page\s+\d+\]\s*$', line):
                continue
            if idx and j < 5 and (re.match(r'^\s*RFC\s*'+str(n)+r'\b', line, re.I) or re.fullmatch(r'\s*'+MONTH+r'\s+\d{4}\s*',line)):
                continue
            lines.append(line.rstrip())
    sections = []
    heading, buf, active, skip = 'Overview', [], False, False
    def flush():
        body = compact(buf)
        if body and not skip:
            sections.append((heading, body))
    for i,line in enumerate(lines):
        st = line.strip()
        if not active:
            if (n == 792 and st == 'Introduction') or (n == 826 and st == 'Abstract') or (n not in (792,826) and re.match(r'^1\.\s+(?:INTRODUCTION|Introduction|Purpose and Scope|STATUS OF THIS MEMO)$',line)):
                active = True
            else:
                continue
        if st.lower() == 'table of contents':
            flush(); buf=[]; skip=True; continue
        if n == 1122:
            m = NUM.match(line.lstrip()) if not re.search(r'\.{3,}',line) else None
            # Section headings in RFC1122 may be indented. Avoid numbered prose.
            is_head = bool(m and len(st)<110 and (not line.startswith(' ') or re.match(r'^\s+\d+\.\d+(?:\.\d+)*\s{2,}\S',line)))
        else:
            m=NUM.match(line); is_head=bool(m and not re.search(r'\.{3,}',line) and len(st)<150)
        if n == 792:
            is_head = (not line[:1].isspace() and (st in ('Introduction','Message Formats','Summary of Message Types','References') or st.endswith('Message')))
        if n == 826:
            is_head = st == 'Abstract' or (i+1<len(lines) and re.fullmatch(r'\s*-{3,}\s*',lines[i+1]) is not None and st.endswith(':'))
        # Unnumbered back matter and appendices are not indexed in this prototype.
        if TAIL.match(st) and (not line[:1].isspace() or n==1122):
            is_head=True
        if re.match(r'^Appendix\s+[A-Z](?:\.|\s|$)',line):
            is_head=True
        if is_head:
            flush(); heading=st; buf=[]; skip=bool(TAIL.match(st) or st.startswith('Appendix') or 'STATUS OF THIS MEMO' in st)
        elif not skip:
            buf.append(line)
    flush()
    return sections

def read_md(text, microsoft=False):
    meta={}
    if text.startswith('---'):
        parts=re.split(r'^---\s*$',text,maxsplit=2,flags=re.M)
        if len(parts)==3:
            for l in parts[1].splitlines():
                m=re.match(r'^(title|ms.date|date|description|source|category|language):\s*(.*)$',l)
                if m: meta[m[1]]=m[2].strip('"\'')
            text=parts[2]
    sections=[]; stack=[]; tab=None; buf=[]; skip=False; fence=False; headings='Overview'
    def flush():
        body=compact(buf)
        if body and not skip: sections.append((headings,body))
    for line in text.splitlines():
        st=line.strip()
        if st.startswith('```'):
            fence=not fence
        if not fence and ('Try our Virtual Agent' in line or st.startswith('> [!div') or st.startswith(':::image')):
            continue
        if not fence and st=='---':
            if tab:
                flush(); buf=[]; tab=None; headings=' > '.join(x[1] for x in stack) or 'Overview'
            continue
        m=re.match(r'^(#{1,6})\s+(.+)$',line) if not fence else None
        if m:
            flush(); buf=[]
            level=len(m[1]); title=m[2].strip()
            tm=re.fullmatch(r'\[(.+)\]\(#tab/[^)]+\)',title)
            if tm:
                tab=tm[1]; headings=' > '.join([x[1] for x in stack]+[tab]); skip=False; continue
            tab=None
            while stack and stack[-1][0]>=level: stack.pop()
            stack.append((level,title)); headings=' > '.join(x[1] for x in stack)
            skip=microsoft and title.lower() in ('see also','more information','next step','related content')
        elif not skip:
            # Keep link labels, strip URLs from retrieval text, preserve table columns and code.
            if not fence:
                line=re.sub(r'\[([^\]\n]+)\]\([^\n]*?\)',r'\1',line)
                line=re.sub(r'<br\s*/?>','; ',line,flags=re.I)
                line=re.sub(r'</?li>','; ',line,flags=re.I)
                line=re.sub(r'<a\s+[^>]+>(.*?)</a>',r'\1',line,flags=re.I)
            buf.append(line)
    flush(); return meta,sections

def split_text(body, limit=1100, overlap=150):
    # Paragraph-based, bounded by characters, not exact LLM tokens.
    # Split oversized paragraphs at whitespace, avoid losing text. Table headers repeated where possible.
    units=[]; table_header=None
    for para in re.split(r'\n\s*\n',body):
        para=para.strip()
        if not para: continue
        if para.startswith('|'):
            rows=para.splitlines()
            if len(rows)>1 and re.match(r'^\|[\s:|-]+\|?$',rows[1]):
                table_header=rows[0]+'\n'+rows[1]
                for row in rows[2:]: units.append(table_header+'\n'+row)
                continue
        units.append(para)
    chunks=[]; cur=''
    for unit in units:
        while len(unit)>limit:
            if cur: chunks.append(cur); cur=''
            cut=max(unit.rfind(' ',0,limit+1),unit.rfind('\n',0,limit+1))
            if cut<limit//2: cut=limit
            chunks.append(unit[:cut].strip()); start=max(0,cut-overlap)
            while start<cut and start>0 and not unit[start-1].isspace(): start+=1
            unit=unit[start:].strip()
        if not unit: continue
        if cur and len(cur)+2+len(unit)>limit:
            chunks.append(cur); cur=''
        cur=(cur+'\n\n'+unit).strip()
    if cur: chunks.append(cur)
    return chunks

def read_plain(text):
    # Generic TXT: preserve content, recognize Markdown headings if present.
    # Do not guess section numbers or remove arbitrary lines from company notes.
    if re.search(r'^#{1,6}\s+\S', text, re.M):
        return read_md(text)[1]
    return [('Overview', text.strip())] if text.strip() else []


def rfc_title(text, number):
    # Known titles are optional metadata hints, not a whitelist.
    if number in RFC:
        return RFC[number][0]
    # Try to identify the centered title immediately before Abstract/Status.
    head = text[:6000].split('\f')[0]
    head = re.split(r'^\s*(?:Abstract|Status of This Memo|Status of this Memo)\s*$', head, maxsplit=1, flags=re.M|re.I)[0]
    groups = re.split(r'\n\s*\n', head.strip())
    for group in reversed(groups):
        lines = [l.strip() for l in group.splitlines() if l.strip()]
        if lines and not any(re.search(r'Request (?:for|For) Comments|\bISSN:|\bCategory:|\bSTD:|\bObsoletes:|\bUpdates:|\bNetwork Working Group', l) for l in lines):
            candidate = ' '.join(lines)
            if len(candidate) <= 250:
                return f'RFC {number} - {candidate}'
    return f'RFC {number}'


def write_snapshot(out, records, manifest):
    # Stage all files before replacing outputs. Each replacement is atomic on
    # the same filesystem; the three files together are not a transaction.
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.build-', dir=out) as tmp:
        temp = Path(tmp)
        (temp/'chunks.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        with (temp/'chunks.jsonl').open('w',encoding='utf-8') as f:
            for row in records:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
        (temp/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        for name in ('chunks.json','chunks.jsonl','manifest.json'):
            os.replace(temp/name,out/name)


def build(src, out, limit=1100):
    src, out = Path(src).resolve(), Path(out).resolve()
    if not src.is_dir():
        raise ValueError(f'Source directory not found: {src}')
    if src == out or src in out.parents or out in src.parents:
        raise ValueError('Source and output must be separate, non-nested folders.')
    records, manifest, ignored = [], [], []
    for p in sorted(src.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        if p.suffix.lower() not in ('.txt','.md','.markdown'):
            ignored.append(rel); continue
        raw = p.read_bytes()
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError as exc:
            raise ValueError(f'Not UTF-8: {rel}. Convert it to UTF-8 and retry.') from exc
        if not text.strip():
            raise ValueError(f'Empty source: {rel}')
        m = re.fullmatch(r'rfc(\d+)\.txt',p.name,re.I)
        meta = {}; warnings = []
        if m:
            n=int(m[1]); doc=f'RFC{n}'; kind='RFC'
            if not re.search(r'Request for Comments:\s*'+str(n)+r'\b',text[:2000],re.I):
                raise ValueError(f'RFC number mismatch: {rel}')
            title=rfc_title(text,n); category=RFC.get(n,('', 'general'))[1]
            source=f'https://www.rfc-editor.org/rfc/rfc{n}.html'
            sections=read_rfc(text,n)
            if not sections:
                sections=read_plain(text)
                warnings.append('RFC headings not recognized; used generic text parser.')
            date=None
        elif p.suffix.lower() in ('.md','.markdown'):
            is_ms=any(part.lower()=='microsoft' for part in p.relative_to(src).parts[:-1])
            kind='Microsoft' if is_ms else ('Company' if any(part.lower()=='company' for part in p.relative_to(src).parts[:-1]) else 'Markdown')
            doc=p.stem; meta,sections=read_md(text,microsoft=is_ms)
            title=meta.get('title') or next((x[0] for x in sections if x[0]!='Overview'),p.stem).split(' > ')[0]
            category,path=MS.get(p.stem,('general',None)) if is_ms else ('general',None)
            category=meta.get('category',category); date=meta.get('ms.date') or meta.get('date')
            source=meta.get('source') or ('https://learn.microsoft.com/en-us/'+path if path else rel)
        else:
            doc=p.stem; kind='Company' if any(part.lower()=='company' for part in p.relative_to(src).parts[:-1]) else 'Text'
            title=p.stem; category='general'; date=None; source=rel; sections=read_plain(text)
        if not sections:
            raise ValueError(f'No usable text: {rel}')
        language=meta.get('language') or ('ko' if re.search('[가-힣]',text) else 'en')
        # Path-based prefix avoids collisions between identically named documents.
        uid=hashlib.sha256(rel.encode('utf-8')).hexdigest()[:16]
        count=0
        for heading,body in sections:
            anchor=NUM.match(heading) if kind=='RFC' else None
            url=source+('#section-'+anchor[1].rstrip('.') if anchor else '')
            for part in split_text(body,limit,min(150,limit//4)):
                count+=1
                records.append({'chunk_id':f'{doc}_{uid}_{count:04d}', 'document':doc,'filename':p.name,'relative_path':rel,'title':title,'section':heading,'category':category,'language':language,'source_type':kind,'source':url,'document_date':date,'text':part})
        if not count:
            raise ValueError(f'No chunks created: {rel}')
        manifest.append({'document':doc,'filename':p.name,'relative_path':rel,'title':title,'sha256':hashlib.sha256(raw).hexdigest(),'source':source,'document_date':date,'sections':len(sections),'chunks':count,'warnings':warnings})
    if not manifest:
        raise ValueError('No supported documents found. Existing DB has not been replaced.')
    write_snapshot(out,records,manifest)
    print(f'Documents: {len(manifest)} | Chunks: {len(records)} | Max chars: {max(len(r["text"]) for r in records)}')
    for m in manifest:
        print(f'{m["relative_path"]}: {m["chunks"]} chunks')
        for warning in m['warnings']:
            print(f'  WARNING: {warning}')
    for rel in ignored:
        print(f'SKIPPED unsupported file: {rel}')
    print(f'Output: {out}')
    return records,manifest


if __name__=='__main__':
    base=Path(__file__).resolve().parent.parent
    parser=argparse.ArgumentParser(description='Rebuild local Knowledge DB from all TXT and Markdown files.')
    parser.add_argument('--src',type=Path,default=base/'knowledge_db_src')
    parser.add_argument('--out',type=Path,default=base/'knowledge_db')
    parser.add_argument('--max-chars',type=int,default=1100)
    args=parser.parse_args()
    if args.max_chars<400: parser.error('--max-chars must be >=400')
    try:
        build(args.src,args.out,args.max_chars)
    except (OSError,ValueError) as exc:
        parser.exit(1,f'ERROR: {exc}\n')
