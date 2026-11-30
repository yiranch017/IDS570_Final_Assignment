"""Check scientific bookkeeping: offsets, data separation, counts, and reported metrics."""
from pathlib import Path
import csv
import json
import math
from collections import Counter,defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(name):
    with (ROOT/name).open(newline='') as f:return list(csv.DictReader(f))

def main():
    contexts=read('data/expanded/keyword_contexts.csv')
    ids={r['context_id'] for r in contexts};assert len(ids)==len(contexts)==421
    texts={r['document_id']:(ROOT/'data/expanded'/f"{r['document_id']}.txt").read_text() for r in contexts}
    for r in contexts:
        a,b=int(r['keyword_char_start']),int(r['keyword_char_end'])
        x,y=int(r['target_start_in_context']),int(r['target_end_in_context'])
        assert texts[r['document_id']][a:b]==r['keyword']==r['context'][x:y]
    vectors=np.load(ROOT/'outputs/expanded/bert_safety_vectors.npz')
    matrix=next(v for v in vectors.values() if v.ndim==2)
    assert matrix.shape==(157,768) and np.isfinite(matrix).all()
    annotations=read('data/expanded/weak_rule_annotations.csv')
    counts=Counter(r['weak_frame'] for r in annotations)
    assert counts['GOVERNANCE']>=25 and counts['TECHNICAL']>=25
    binary={r['context_id']:r for r in annotations if r['weak_frame'] in ['GOVERNANCE','TECHNICAL']}
    splits=read('outputs/expanded/classifier_grouped_splits.csv')
    assert {r['context_id'] for r in splits}==set(binary)
    folds=defaultdict(set)
    for r in splits:folds[r['document_id']].add(r['held_out_fold'])
    assert all(len(v)==1 for v in folds.values())
    heldout=read('outputs/expanded/classifier_held_out_predictions.csv')
    for variant in {r['variant'] for r in heldout}:
        rows=[r for r in heldout if r['variant']==variant]
        assert len(rows)==len(binary) and len({r['context_id'] for r in rows})==len(binary)
    metrics=json.loads((ROOT/'outputs/expanded/classifier_metrics.json').read_text())
    for r in metrics:
        cm=r['confusion_matrix']; assert sum(map(sum,cm))==len(binary)
        f1s=[]
        for i in range(2):
            tp=cm[i][i];fp=sum(cm[j][i] for j in range(2) if j!=i);fn=sum(cm[i][j] for j in range(2) if j!=i)
            f1s.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
        assert math.isclose(sum(f1s)/2,r['macro_f1'])
    all_predictions=read('outputs/expanded/classifier_all_predictions.csv')
    assert {r['context_id'] for r in all_predictions}==ids
    assert all(0<=float(r['p_technical'])<=1 for r in all_predictions)
    # Original human judgments remain separate from weak labels and assisted revisions.
    review=read('data/expanded/annotation_review.csv')
    review_by_id={r['context_id']:r for r in review}
    assert len(review_by_id)==len(review)==len(contexts) and set(review_by_id)==ids
    for row in contexts:
        assert all(review_by_id[row['context_id']][key]==value
                   for key,value in row.items() if key not in ['manual_frame','manual_risk_scope','manual_notes','reviewer'])
    human={r['context_id']:r for r in review if r['manual_frame'] and r['reviewer'].strip()}
    original=read('data/review/original_human_review.csv')
    clarified=read('data/review/immediate_function_review.csv')
    original_by_id={r['context_id']:r for r in original}
    clarified_by_id={r['context_id']:r for r in clarified}
    assert len(original_by_id)==len(original)==20 and set(original_by_id)<=set(human)
    assert len(clarified_by_id)==len(clarified)==20 and set(clarified_by_id)==set(original_by_id)
    for ident,row in original_by_id.items():
        for key in ['manual_frame','manual_notes','reviewer']:
            assert row[key]==human[ident][key]==clarified_by_id[ident][key]
        assert row['context']==human[ident]['context']
        assert row['manual_frame'] in ['TECHNICAL','GOVERNANCE','MIXED','OTHER','UNCLEAR']
    changed=[r for r in clarified if r['revision_status']=='revised interpretation']
    assert len(changed)==11
    assert all(r['individual_revised_label_human_confirmed']=='false' and
               r['rule_applied_by'].startswith('assistant') and
               r['immediate_function_frame']!=r['manual_frame'] for r in changed)
    assert not any(r.get('manual_frame') or r.get('reviewer') for r in annotations)
    evidence=read('outputs/final/close_reading_evidence.csv')
    assert len(evidence)==12 and all(r['verified_pdf_viewer_pages'] and r['verified_document_pages'] for r in evidence)
    for row in evidence:
        viewer=[int(x) for x in row['verified_pdf_viewer_pages'].split(';')]
        printed=[int(x) for x in row['verified_document_pages'].split(';')]
        offset={'openai_preparedness_v2':1,'anthropic_rsp_v22':4}.get(row['document_id'],0)
        assert printed==[p-offset for p in viewer]
        assert (row['human_reviewed']=='True')==(row['context_id'] in human)
        if row['context_id'] in human:
            assert row['original_manual_frame']==human[row['context_id']]['manual_frame']
    report_path=ROOT/'FINAL_REPORT.md'
    # The analysis repository intentionally excludes the separately maintained report.
    if report_path.exists():
        report=report_path.read_text()
        assert 'LITERATURE_' not in report and 'professor' not in report.lower()
        assert len(report.split('<!-- pagebreak -->'))==9
    result={'checks_passed':True,'occurrences':len(contexts),'focal_vectors':len(matrix),'weak_binary_labels':len(binary),
            'documents_in_grouped_evaluation':len(folds),'original_human_reviewed_occurrences':len(human),
            'assistant_revised_occurrences':len(changed),'independent_human_accuracy_estimate_available':False,
            'verified_reading_entries':len(evidence),
            'report_text_checked':report_path.exists()}
    (ROOT/'outputs/final/validation_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
