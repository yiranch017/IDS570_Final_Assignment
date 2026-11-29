"""Run whole-corpus spaCy NER and contextual BERT vectors of literal 'safety'."""
from pathlib import Path
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
import re

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT.parent / '.model_cache' / 'huggingface'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT.parent / '.model_cache' / 'matplotlib'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
from run_pilot import write_csv

DATA = ROOT / 'data' / 'expanded'
OUT = ROOT / 'outputs' / 'expanded'

def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def ner():
    import spacy
    nlp = spacy.load('en_core_web_sm', disable=['parser','tagger','lemmatizer','attribute_ruler'])
    manifest = read_csv(OUT/'source_manifest.csv')
    contexts = read_csv(DATA/'keyword_contexts.csv')
    entities, cooccurrences, type_counts = [], [], Counter()
    for doc in manifest:
        ident = doc['document_id']
        text = (DATA/f'{ident}.txt').read_text()
        parsed = nlp(text)
        doc_entities = []
        for e in parsed.ents:
            row = {'document_id':ident,'company':doc['company'],'genre':doc['genre'],
                   'entity':e.text,'normalized_entity':re.sub(r'\s+',' ',e.text).strip(),
                   'entity_type':e.label_,'char_start':e.start_char,'char_end':e.end_char,
                   'local_context':text[max(0,e.start_char-100):min(len(text),e.end_char+100)]}
            entities.append(row)
            doc_entities.append(row)
            type_counts[(ident,doc['company'],e.label_)] += 1
        for r in [r for r in contexts if r['document_id']==ident]:
            start, end = int(r['context_char_start']), int(r['context_char_end'])
            seen = set()
            for e in doc_entities:
                key = (e['normalized_entity'], e['entity_type'])
                if start <= e['char_start'] and e['char_end'] <= end and key not in seen:
                    seen.add(key)
                    cooccurrences.append({'context_id':r['context_id'],'document_id':ident,'company':r['company'],
                                          'term':r['term'],'overlap_group':r['overlap_group'],
                                          'entity':key[0],'entity_type':key[1]})
    write_csv(OUT/'ner_all_entities.csv',entities)
    write_csv(OUT/'ner_entity_types.csv',[{'document_id':d,'company':c,'entity_type':t,'mentions':n} for (d,c,t),n in type_counts.items()])
    totals = Counter((e['company'],e['entity_type'],e['normalized_entity']) for e in entities)
    write_csv(OUT/'ner_entity_frequencies.csv',[{'company':c,'entity_type':t,'entity':e,'mentions':n} for (c,t,e),n in totals.most_common()])
    write_csv(OUT/'ner_concept_cooccurrences.csv',cooccurrences)
    summary = defaultdict(lambda: {'contexts':set(),'safety_contexts':set(),'groups':set()})
    for r in cooccurrences:
        key = r['company'],r['entity_type'],r['entity']
        summary[key]['contexts'].add(r['context_id'])
        summary[key]['groups'].add(r['overlap_group'])
        if r['term']=='safety':
            summary[key]['safety_contexts'].add(r['context_id'])
    write_csv(OUT/'ner_concept_summary.csv',[{'company':c,'entity_type':t,'entity':e,
              'family_contexts':len(v['contexts']),'literal_safety_contexts':len(v['safety_contexts']),
              'connected_overlap_groups':len(v['groups'])} for (c,t,e),v in sorted(summary.items())])
    # A balanced audit queue includes all companies and focal entity types.
    audit = []
    rng = np.random.default_rng(570)
    for company in ['OpenAI','Anthropic','xAI']:
        for kind in ['ORG','PERSON','GPE']:
            pool = [r for r in entities if r['company']==company and r['entity_type']==kind]
            for j in rng.permutation(len(pool))[:4]:
                audit.append({**pool[j], 'correct_type':'','correct_span':'','review_notes':''})
    if not (OUT/'ner_audit_queue.csv').exists():
        write_csv(OUT/'ner_audit_queue.csv',audit)
    meta = {'spacy_version':spacy.__version__,'model':'en_core_web_sm','model_version':nlp.meta['version'],
            'all_entity_mentions':len(entities),'ORG_mentions':sum(e['entity_type']=='ORG' for e in entities),
            'human_audit_completed':False,'cooccurrence_unit':'same up-to-101-whitespace-token window; linked occurrence windows may overlap',
            'normalization':'whitespace only; entity aliases have not been manually merged'}
    (OUT/'ner_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)

def bert():
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModel
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, normalized_mutual_info_score
    from sklearn.preprocessing import normalize
    from sklearn.decomposition import PCA
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(4)
    torch.manual_seed(570)
    model_name = 'google-bert/bert-base-uncased'
    revision = '86b5e0934494bd15c9632b12f734a8a67f723594'
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    model = AutoModel.from_pretrained(model_name, revision=revision, output_hidden_states=True)
    model.eval()
    rows = [r for r in read_csv(DATA/'keyword_contexts.csv') if r['term']=='safety']
    vectors, token_audit = [], []
    for i,r in enumerate(rows):
        text = r['context']
        start, end = int(r['target_start_in_context']),int(r['target_end_in_context'])
        encoded = tokenizer(text,return_tensors='pt',return_offsets_mapping=True,truncation=False)
        offsets = encoded.pop('offset_mapping')[0].tolist()
        selected = [j for j,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
        if not selected or encoded['input_ids'].shape[1]>512:
            raise ValueError(f"Invalid or overlong target: {r['context_id']}")
        with torch.inference_mode():
            result = model(**encoded)
        # Average the last four contextual layers, then only the focal WordPieces.
        vector = torch.stack(result.hidden_states[-4:]).mean(0)[0,selected].mean(0).cpu().numpy()
        vectors.append(vector)
        token_audit.append({'context_id':r['context_id'],'target':text[start:end],
                            'wordpieces':';'.join(tokenizer.convert_ids_to_tokens(encoded['input_ids'][0,selected].tolist())),
                            'encoded_tokens':len(offsets),'target_piece_count':len(selected)})
        if (i+1)%25==0:
            print(f'BERT embedded {i+1}/{len(rows)}',flush=True)
    vectors=np.asarray(vectors)
    np.savez_compressed(OUT/'bert_safety_vectors.npz',vectors=vectors,context_ids=np.array([r['context_id'] for r in rows]))
    write_csv(OUT/'bert_token_alignment.csv',token_audit)
    diag, reps, memberships = [], [], []
    for scope in ['all_safety','overlap_reduced','framework_overlap_reduced']:
        indices, seen = [], set()
        for i,r in enumerate(rows):
            if scope=='framework_overlap_reduced' and r['genre']!='risk_framework':
                continue
            if scope!='all_safety' and r['overlap_group'] in seen:
                continue
            indices.append(i)
            seen.add(r['overlap_group'])
        matrix=normalize(vectors[indices])
        for k in [2,3,4]:
            km=KMeans(n_clusters=k,n_init=20,random_state=570).fit(matrix)
            labels=km.labels_
            diag.append({'scope':scope,'k':k,'occurrences':len(indices),
                         'cosine_silhouette':round(float(silhouette_score(matrix,labels,metric='cosine')),4),
                         'company_nmi':round(float(normalized_mutual_info_score([rows[i]['company'] for i in indices],labels)),4),
                         'genre_nmi':round(float(normalized_mutual_info_score([rows[i]['genre'] for i in indices],labels)),4)})
            for label in range(k):
                local=np.flatnonzero(labels==label)
                centroid=normalize(km.cluster_centers_[[label]])[0]
                sim=matrix[local]@centroid
                for rank,j in enumerate(local[np.argsort(-sim)[:3]],1):
                    r=rows[indices[j]]
                    reps.append({'scope':scope,'k':k,'cluster':label,'rank':rank,
                                 'context_id':r['context_id'],'company':r['company'],'context':r['context'],
                                 'cosine_to_centroid':round(float(matrix[j]@centroid),4)})
            if k==3 and scope=='framework_overlap_reduced':
                coords=PCA(n_components=2,random_state=570).fit_transform(matrix)
                fig,ax=plt.subplots(figsize=(8,5))
                colors={'OpenAI':'#2672ad','Anthropic':'#c17b54','xAI':'#4c956c'}
                markers=['o','s','^']
                for company in colors:
                    ix=[j for j,i in enumerate(indices) if rows[i]['company']==company]
                    ax.scatter(coords[ix,0],coords[ix,1],label=company,color=colors[company],alpha=.75,s=40)
                ax.set(xlabel='Principal component 1',ylabel='Principal component 2',
                       title='Contextual BERT vectors of “safety”\n2025 frameworks; one occurrence per overlap group')
                ax.legend(frameon=False)
                fig.tight_layout()
                fig.savefig(OUT/'bert_safety_pca.png',dpi=200)
                plt.close(fig)
                for j,i in enumerate(indices):
                    memberships.append({'context_id':rows[i]['context_id'],'company':rows[i]['company'],
                                        'cluster_k3':int(labels[j]),'PC1':float(coords[j,0]),'PC2':float(coords[j,1])})
    write_csv(OUT/'bert_cluster_diagnostics.csv',diag)
    write_csv(OUT/'bert_representative_contexts.csv',reps)
    write_csv(OUT/'bert_framework_membership.csv',memberships)
    # Nearest contexts from other documents are more useful than adjacent repeated mentions.
    unit=normalize(vectors)
    similarities=unit@unit.T
    neighbors=[]
    for i,r in enumerate(rows):
        candidates=[j for j in range(len(rows)) if rows[j]['document_id']!=r['document_id']]
        for j in sorted(candidates,key=lambda j:-similarities[i,j])[:3]:
            neighbors.append({'context_id':r['context_id'],'neighbor_id':rows[j]['context_id'],
                              'company':r['company'],'neighbor_company':rows[j]['company'],
                              'cosine_similarity':round(float(similarities[i,j]),4)})
    write_csv(OUT/'bert_cross_document_neighbors.csv',neighbors)
    meta={'model':model_name,'revision':revision,'transformers_version':transformers.__version__,
          'torch_version':torch.__version__,'vectors':len(rows),'dimensions':int(vectors.shape[1]),
          'pooling':'mean last four hidden layers, then mean focal WordPieces only',
          'keyword':'literal safety only; other spellings are not pooled into semantic clusters',
          'device':'cpu','fine_tuned':False,'semantic_validation_completed':False,
          'warning':'exploratory geometric groups require close reading; PCA cannot validate frames'}
    (OUT/'bert_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['ner','bert','all'])
    args=parser.parse_args()
    if args.stage in ['ner','all']:
        ner()
    if args.stage in ['bert','all']:
        bert()
