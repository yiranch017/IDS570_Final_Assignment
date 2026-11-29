"""Rebuild the exploratory pilot from the frozen, line-indexed retrieval snapshot."""
from pathlib import Path
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
PROCESSED = ROOT / 'data' / 'processed'
CONFIG = {
    'openai_approach_2023': {'include': [(48, 85)], 'exclude': []},
    'openai_preparedness_v2': {'include': [(1, 1007)], 'exclude': [(29, 53), (657, 709)]},
    'anthropic_core_2023': {'include': [(47, 196)], 'exclude': []},
    'anthropic_rsp_v22': {'include': [(5, 773)], 'exclude': [(55, 79)]},
    'xai_rmf_2025': {'include': [(3, 310)], 'exclude': []},
    'xai_safety_snapshot': {'include': [(18, 46)], 'exclude': [(23, 23), (41, 41)]},
}
SEEDS = {
    'TECHNICAL': ['training', 'classifier', 'classifiers', 'filter', 'filters', 'red teaming', 'red-teaming', 'benchmark', 'benchmarks', 'evaluation', 'evaluations', 'testing', 'jailbreak', 'mitigation', 'mitigations', 'monitoring'],
    'GOVERNANCE': ['governance', 'board', 'committee', 'officer', 'accountability', 'oversight', 'regulation', 'regulatory', 'government', 'governments', 'audit', 'audits', 'whistleblower', 'transparency', 'public disclosure'],
}

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def normalize(text):
    text = re.sub(r'【\d+†([^†】]*)(?:†[^】]*)?】', r'\1', text)
    text = text.replace('\x02', '').replace('\u00ad', '').replace('\u2060', '')
    text = re.sub(r'Responsible Scaling Policy, Anthropic\s*\d*', '', text)
    text = re.sub(r'\[Input[^\]]*\]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def weak_label(text):
    lower = text.lower()
    scores = {label: sum(bool(re.search(r'(?<!\w)' + re.escape(seed) + r'(?!\w)', lower)) for seed in seeds) for label, seeds in SEEDS.items()}
    if scores['TECHNICAL'] >= 2 and scores['GOVERNANCE'] == 0:
        label = 'TECHNICAL'
    elif scores['GOVERNANCE'] >= 2 and scores['TECHNICAL'] == 0:
        label = 'GOVERNANCE'
    elif min(scores.values()) > 0:
        label = 'MIXED_CUES'
    else:
        label = 'UNRESOLVED'
    return label, scores

def main():
    OUT.mkdir(exist_ok=True)
    PROCESSED.mkdir(exist_ok=True)
    snapshot = json.loads((ROOT / 'data/raw/retrieval_snapshot.json').read_text())
    docs, contexts, manifest, coverage = [], [], [], []
    for doc in snapshot['documents']:
        ident = doc['id']
        cfg = CONFIG[ident]
        lines = doc['lines']
        missing = [i for i in range(doc['total_lines']) if str(i) not in lines]
        if missing:
            raise ValueError(f'{ident}: incomplete retrieval: {missing}')
        blocks, kept, cursor = [], [], 0
        for number in sorted(map(int, lines)):
            if not any(a <= number <= b for a, b in cfg['include']):
                continue
            if any(a <= number <= b for a, b in cfg['exclude']):
                continue
            text = normalize(lines[str(number)]['text'])
            if not text or re.fullmatch(r'\d+', text):
                continue
            blocks.append(text)
            kept.append({'line': number, 'page': lines[str(number)]['page'], 'start': cursor, 'end': cursor + len(text)})
            cursor += len(text) + 1
        text = ' '.join(blocks)
        (PROCESSED / f'{ident}.txt').write_text(text, encoding='utf-8')
        raw_text = '\n'.join(f"L{i}" + (f"@P{lines[str(i)]['page']}" if lines[str(i)]['page'] else '') + ': ' + lines[str(i)]['text'] for i in sorted(map(int, lines)))
        (ROOT / 'data/raw' / f'{ident}.txt').write_text(raw_text, encoding='utf-8')
        tokens = list(re.finditer(r'\S+', text))
        words = re.findall(r"\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b", text)
        hits = list(re.finditer(r'\bsafety\b', text, re.I))
        sha = hashlib.sha256(text.encode()).hexdigest()
        summary = {'document_id': ident, 'company': doc['company'], 'genre': doc['genre'], 'publication_date': doc['date'] or '', 'words': len(words), 'safety_mentions': len(hits), 'safety_per_1000_words': round(1000 * len(hits) / max(1, len(words)), 2), 'safe_mentions': len(re.findall(r'\bsafe\b', text, re.I)), 'safer_mentions': len(re.findall(r'\bsafer\b', text, re.I)), 'source_pdf_pages': doc['pdf_pages'] or '', 'core_2025_framework': doc['genre'] == 'risk_framework'}
        docs.append(summary)
        manifest.append({**summary, 'title': doc['title'], 'url': doc['url'], 'retrieved_on': snapshot['retrieved_on'], 'source_refs': ';'.join(doc['source_refs']), 'clean_sha256': sha, 'raw_format': 'line-indexed web-extracted text; original binary not downloaded'})
        coverage.append({'document_id': ident, 'expected_lines': doc['total_lines'], 'retrieved_lines': len(lines), 'missing_lines': len(missing), 'cleaning_include': json.dumps(cfg['include']), 'cleaning_exclude': json.dumps(cfg['exclude'])})
        for i, hit in enumerate(hits):
            tok_index = next(j for j, tok in enumerate(tokens) if tok.end() > hit.start())
            left, right = max(0, tok_index - 50), min(len(tokens), tok_index + 51)
            start, end = tokens[left].start(), tokens[right - 1].end()
            context = text[start:end]
            source_line = next(row for row in kept if row['start'] <= hit.start() <= row['end'])
            weak, scores = weak_label(context)
            contexts.append({'context_id': f'{ident}_{i+1:03d}', 'document_id': ident, 'company': doc['company'], 'genre': doc['genre'], 'publication_date': doc['date'] or '', 'is_core_framework': doc['genre'] == 'risk_framework', 'source_url': doc['url'], 'source_line': source_line['line'], 'source_pdf_page_index': source_line['page'] or '', 'keyword_char_start': hit.start(), 'context_char_start': start, 'context_char_end': end, 'target_start_in_context': hit.start()-start, 'target_end_in_context': hit.end()-start, 'keyword': hit.group(), 'context': context, 'weak_suggestion': weak, 'technical_seed_count': scores['TECHNICAL'], 'governance_seed_count': scores['GOVERNANCE'], 'manual_frame': '', 'manual_risk_scope': '', 'manual_notes': ''})
    # Overlapping windows are related observations, never independent test examples.
    for ident in CONFIG:
        rows = [r for r in contexts if r['document_id'] == ident]
        group, previous_end = 0, -1
        for row in rows:
            if row['context_char_start'] > previous_end:
                group += 1
            row['overlap_group'] = f'{ident}_g{group:03d}'
            previous_end = max(previous_end, row['context_char_end'])
    write_csv(OUT / 'document_summary.csv', docs)
    write_csv(OUT / 'source_manifest.csv', manifest)
    write_csv(OUT / 'retrieval_and_cleaning_audit.csv', coverage)
    write_csv(PROCESSED / 'safety_contexts.csv', contexts)
    write_csv(PROCESSED / 'annotation_sheet.csv', contexts)
    first_pass, first_seen = [], set()
    for row in contexts:
        if row['overlap_group'] not in first_seen:
            first_pass.append(row)
            first_seen.add(row['overlap_group'])
    write_csv(PROCESSED / 'annotation_first_pass.csv', first_pass)
    core = [r for r in contexts if r['is_core_framework']]
    write_csv(OUT / 'weak_label_diagnostics.csv', [{'scope': scope, 'suggestion': label, 'contexts': count} for scope, rows in [('all_pilot', contexts), ('2025_frameworks', core)] for label, count in sorted(Counter(r['weak_suggestion'] for r in rows).items())])
    company_rows = []
    for company in ['OpenAI', 'Anthropic', 'xAI']:
        for scope in ['all_pilot', '2025_frameworks']:
            selected = [d for d in docs if d['company'] == company and (scope == 'all_pilot' or d['core_2025_framework'])]
            word_count = sum(d['words'] for d in selected)
            mention_count = sum(d['safety_mentions'] for d in selected)
            company_rows.append({'company': company, 'scope': scope, 'documents': len(selected), 'words': word_count, 'safety_mentions': mention_count, 'safety_per_1000_words': round(1000 * mention_count / word_count, 2)})
    write_csv(OUT / 'company_summary.csv', company_rows)
    # Lexical exploration, not BERT and not validated semantic categories.
    texts = [re.sub(r'\b(openai|anthropic|xai|spacexsi|gpt|claude|grok)\b', ' ', row['context'], flags=re.I) for row in core]
    stop = sorted(set(ENGLISH_STOP_WORDS) | {'safety', 'ai', 'model', 'models'})
    vectorizer = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=2, max_df=.9, sublinear_tf=True)
    x = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()
    comparison, clusters = [], []
    for k in [2, 3, 4]:
        km = KMeans(n_clusters=k, random_state=570, n_init=20)
        labels = km.fit_predict(x)
        score = silhouette_score(x, labels, metric='cosine')
        comparison.append({'k': k, 'cosine_silhouette': round(float(score), 4), 'interpretation': 'lexical exploratory diagnostic; overlap inflates apparent structure'})
        for label in range(k):
            idx = np.flatnonzero(labels == label)
            top = terms[np.argsort(km.cluster_centers_[label])[-12:][::-1]].tolist()
            distribution = dict(Counter(core[i]['company'] for i in idx))
            representatives = idx[np.argsort(km.transform(x[idx])[:, label])[:3]]
            clusters.append({'k': k, 'cluster': label, 'contexts': len(idx), 'top_terms': '; '.join(top), 'company_counts': json.dumps(distribution, sort_keys=True), 'representative_ids': ';'.join(core[i]['context_id'] for i in representatives)})
            if k == 3:
                for i in idx:
                    core[i]['exploratory_tfidf_cluster'] = int(label)
    write_csv(OUT / 'tfidf_cluster_diagnostics.csv', comparison)
    write_csv(OUT / 'tfidf_cluster_terms.csv', clusters)
    write_csv(OUT / 'framework_contexts_clustered.csv', core)
    sensitivity = []
    seen_groups = set()
    independent = []
    for row in core:
        if row['overlap_group'] not in seen_groups:
            independent.append(row)
            seen_groups.add(row['overlap_group'])
    for mode, rows, mask_policy_terms in [('all_windows', core, False), ('one_window_per_overlap_group', independent, False), ('overlap_reduced_and_policy_names_masked', independent, True)]:
        sample_texts = [re.sub(r'\b(openai|anthropic|xai|spacexsi|gpt|claude|grok)\b', ' ', row['context'], flags=re.I) for row in rows]
        if mask_policy_terms:
            sample_texts = [re.sub(r'\b(preparedness framework|preparedness|responsible scaling|sag|asl)(?:-\d)?\b', ' ', t, flags=re.I) for t in sample_texts]
        vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=2, max_df=.9, sublinear_tf=True)
        matrix = vec.fit_transform(sample_texts)
        model = KMeans(n_clusters=3, random_state=570, n_init=20).fit(matrix)
        sensitivity.append({'mode': mode, 'contexts': len(rows), 'cosine_silhouette': round(float(silhouette_score(matrix, model.labels_, metric='cosine')), 4), 'cluster_company_nmi': round(float(normalized_mutual_info_score([r['company'] for r in rows], model.labels_)), 4), 'warning': 'descriptive sensitivity only; few source documents; no semantic ground truth'})
    write_csv(OUT / 'clustering_sensitivity.csv', sensitivity)
    # Collocates are words within ten whitespace tokens of the exact target.
    collocates = []
    for company in ['OpenAI', 'Anthropic', 'xAI']:
        counts = Counter()
        for row in core:
            if row['company'] != company:
                continue
            left = row['context'][:row['target_start_in_context']].split()[-10:]
            right = row['context'][row['target_end_in_context']:].split()[:10]
            counts.update(w.lower() for w in re.findall(r'\b[A-Za-z]+\b', ' '.join(left+right)) if w.lower() not in stop and len(w) > 2)
        collocates.extend({'company': company, 'term': word, 'window_token_count': count} for word, count in counts.most_common(20))
    write_csv(OUT / 'framework_collocates.csv', collocates)
    metrics = {'documents': len(docs), 'words': sum(d['words'] for d in docs), 'safety_mentions': len(contexts), 'core_framework_contexts': len(core), 'source_pdf_pages': sum(int(d['source_pdf_pages'] or 0) for d in docs), 'connected_overlap_groups': len(set(r['overlap_group'] for r in contexts)), 'sklearn_version': sklearn_version, 'keyword': 'exact case-insensitive safety; safe/safer counted separately', 'context_unit': 'up to 50 whitespace tokens before and after each occurrence', 'run_date': '2026-11-21', 'not_run': ['spaCy NER', 'BERT', 'supervised classifier', 'human validation']}
    (OUT / 'run_summary.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
