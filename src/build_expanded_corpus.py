"""Extend the frozen pilot; preserve its outputs and all review columns."""
from pathlib import Path
import csv
import hashlib
import json
import re
from collections import Counter
from run_pilot import CONFIG, normalize, write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'expanded'
DATA = ROOT / 'data' / 'expanded'
TERM = re.compile(r'\b(?:safety|safe|safer|safest|safely|safeguard(?:s|ed|ing)?)\b', re.I)
PHRASES = ['AI safety', 'Safety Advisory Group', 'safety evaluations', 'safety evaluation',
           'safety training', 'safety research', 'safety testing', 'safety standards',
           'safety measures', 'deployment safeguards', 'required safeguards',
           'safety and security', 'safety protocols', 'safety policies', 'safety policy']

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / 'data/raw/retrieval_snapshot.json').read_text())
    docs = [{**d, 'retrieved_on': frozen['retrieved_on']} for d in frozen['documents']]
    docs.append(json.loads((ROOT / 'data/raw/xai_grok4_2025_retrieval.json').read_text()))
    configs = {**CONFIG, 'xai_grok4_2025': {'include': [(3, 254)], 'exclude': [(96, 103), (164, 168), (215, 224)]}}
    manifests, contexts, frequencies, phrases, cleaning = [], [], [], [], []
    for doc in docs:
        ident, cfg = doc['id'], configs[doc['id']]
        missing = set(range(doc['total_lines'])) - set(map(int, doc['lines']))
        if missing:
            raise ValueError((ident, sorted(missing)))
        blocks, positions, cursor = [], [], 0
        for number in sorted(map(int, doc['lines'])):
            if not any(a <= number <= b for a, b in cfg['include']) or any(a <= number <= b for a, b in cfg['exclude']):
                continue
            block = normalize(doc['lines'][str(number)]['text'])
            # PDF extraction sometimes joins page numbers onto the next word.
            if ident == 'xai_grok4_2025':
                block = re.sub(r'^([1-7])(?=[A-Za-z])', '', block)
                block = re.sub(r'(?<=\.) ?[1-7](?=[A-Z])', ' ', block)
            if not block or re.fullmatch(r'\d+', block):
                continue
            positions.append((cursor, cursor + len(block), number, doc['lines'][str(number)]['page']))
            blocks.append(block)
            cursor += len(block) + 1
        text = ' '.join(blocks)
        (DATA / f'{ident}.txt').write_text(text, encoding='utf-8')
        words = re.findall(r"\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b", text)
        tokens = list(re.finditer(r'\S+', text))
        emails = [m.span() for m in re.finditer(r'[\w.+-]+@[\w.-]+', text)]
        hits = [m for m in TERM.finditer(text) if not any(a <= m.start() < b for a,b in emails)]
        summary = {'document_id': ident, 'company': doc['company'], 'genre': doc['genre'],
                   'publication_date': doc['date'] or '', 'retrieved_on': doc['retrieved_on'],
                   'title': doc['title'], 'url': doc['url'], 'words': len(words),
                   'source_pdf_pages': doc['pdf_pages'] or '', 'keyword_family_mentions': len(hits),
                   'safety_mentions': sum(m.group().lower() == 'safety' for m in hits),
                   'comparison_scope': 'primary_framework' if doc['genre'] == 'risk_framework' else 'supplementary',
                   'sha256': hashlib.sha256(text.encode()).hexdigest()}
        manifests.append(summary)
        cleaning.append({'document_id':ident, 'expected_lines':doc['total_lines'], 'retrieved_lines':len(doc['lines']),
                         'include_lines':json.dumps(cfg['include']), 'exclude_lines':json.dumps(cfg['exclude']),
                         'format':'frozen indexed extraction; PDF binaries not part of retrieval snapshot',
                         'notes':'Grok model card: references and numeric tables excluded; page-number joins repaired. Other documents retain pilot boundaries; footnote/table audit remains necessary.'})
        for term in ['safety','safe','safer','safest','safely','safeguard','safeguards','safeguarded','safeguarding']:
            count = sum(m.group().lower() == term for m in hits)
            frequencies.append({'document_id':ident,'company':doc['company'],'genre':doc['genre'],'term':term,
                                'mentions':count,'per_1000_words':round(1000*count/max(1,len(words)),3)})
        phrase_spans = []
        for phrase in PHRASES:
            pattern = r'\b' + r'\s+'.join(map(re.escape, phrase.split())) + r'\b'
            matches = list(re.finditer(pattern, text, re.I))
            phrase_spans.extend((m.start(), m.end(), phrase) for m in matches)
            phrases.append({'document_id':ident,'company':doc['company'],'genre':doc['genre'],
                            'phrase':phrase,'mentions':len(matches)})
        previous_end, group = -1, 0
        for i, hit in enumerate(hits):
            j = next(j for j,t in enumerate(tokens) if t.end() > hit.start())
            start, end = tokens[max(0,j-50)].start(), tokens[min(len(tokens)-1,j+50)].end()
            if start > previous_end:
                group += 1
            previous_end = max(previous_end, end)
            source = next(p for p in positions if p[0] <= hit.start() < p[1])
            contexts.append({'context_id':f'{ident}_lex{i+1:04d}', 'document_id':ident, 'company':doc['company'],
                             'genre':doc['genre'], 'publication_date':doc['date'] or '',
                             'keyword':hit.group(), 'term':hit.group().lower(),
                             'compound_terms':'; '.join(p for a,b,p in phrase_spans if a <= hit.start() and b >= hit.end()),
                             'keyword_char_start':hit.start(),'keyword_char_end':hit.end(),
                             'context_char_start':start,'context_char_end':end,
                             'target_start_in_context':hit.start()-start,'target_end_in_context':hit.end()-start,
                             'overlap_group':f'{ident}_lexg{group:03d}',
                             'source_line':source[2], 'source_pdf_page_index':source[3] if source[3] is not None else '',
                             'source_url':doc['url'], 'context':text[start:end],
                             'manual_frame':'','manual_risk_scope':'','manual_notes':'','reviewer':''})
    write_csv(OUT / 'source_manifest.csv', manifests)
    write_csv(OUT / 'cleaning_log.csv', cleaning)
    write_csv(OUT / 'term_frequencies.csv', frequencies)
    write_csv(OUT / 'compound_frequencies.csv', phrases)
    write_csv(DATA / 'keyword_contexts.csv', contexts)
    # Each focal lexical occurrence remains recoverable; this is only a reading sample.
    first, seen = [], set()
    for row in contexts:
        if row['overlap_group'] not in seen:
            first.append(row)
            seen.add(row['overlap_group'])
    # Review files are initialized once, never silently overwritten.
    for filename, rows in [('annotation_review.csv',contexts),('annotation_first_pass_expanded.csv',first)]:
        if not (DATA / filename).exists():
            write_csv(DATA / filename, rows)
    for r in contexts:
        text=(DATA/f"{r['document_id']}.txt").read_text()
        assert text[r['keyword_char_start']:r['keyword_char_end']] == r['keyword']
        assert r['context'][r['target_start_in_context']:r['target_end_in_context']] == r['keyword']
    metrics = {'run_date':'2026-11-28','documents':len(manifests),'words':sum(d['words'] for d in manifests),
               'source_pdf_pages':sum(int(d['source_pdf_pages'] or 0) for d in manifests),
               'family_occurrences':len(contexts),'safety_occurrences':sum(r['term']=='safety' for r in contexts),
               'overlap_groups':len(seen),'primary_framework_documents':3,
               'compound_counts_nested':True, 'human_labels_completed':False}
    (OUT/'corpus_summary.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))

if __name__ == '__main__':
    main()
