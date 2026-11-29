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
    # Weak labels cannot silently become student-reviewed evidence.
    review=read('data/expanded/annotation_review.csv')
    assert not any(r['manual_frame'] or r['reviewer'] for r in review)
    evidence=read('outputs/final/close_reading_evidence.csv')
    assert len(evidence)==12 and all(r['verified_pdf_viewer_pages'] for r in evidence)
    report_path=ROOT/'FINAL_REPORT.md'
    # The analysis repository intentionally excludes the separately maintained report.
    if report_path.exists():
        report=report_path.read_text()
        assert 'LITERATURE_' not in report and 'professor' not in report.lower()
        assert len(report.split('<!-- pagebreak -->'))==9
    result={'checks_passed':True,'occurrences':len(contexts),'focal_vectors':len(matrix),'weak_binary_labels':len(binary),
            'documents_in_grouped_evaluation':len(folds),'independent_human_labels':0,'verified_reading_entries':len(evidence),
            'report_text_checked':report_path.exists()}
    (ROOT/'outputs/final/validation_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
