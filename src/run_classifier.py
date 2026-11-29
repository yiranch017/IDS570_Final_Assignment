"""Fit reviewed labels or an explicitly selected, separately recorded weak-label pilot."""
from pathlib import Path
import argparse
import csv
import json
import re
from collections import Counter
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from run_pilot import write_csv
from build_weak_labels import CUE_PATTERN

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/expanded'
OUT=ROOT/'outputs/expanded'
CLASSES=['GOVERNANCE','TECHNICAL']
MASK=re.compile(r'\b(?:openai|anthropic|xai|grok|claude|gpt|sag|asl|rsp|rmf|preparedness(?: framework)?|responsible scaling(?: policy)?)\b',re.I)

def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def features(row,mask=False,mask_cues=False):
    # A marker makes the focal occurrence visible when a window has several terms.
    s,e=int(row['target_start_in_context']),int(row['target_end_in_context'])
    text=row['context'][:s]+' FOCALCONCEPT '+row['context'][e:]
    text = MASK.sub(' ',text) if mask else text
    return CUE_PATTERN.sub(' ',text) if mask_cues else text

def pipeline():
    return Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1,max_df=1.0,sublinear_tf=True)),
                     ('logistic',LogisticRegression(C=1.0,class_weight='balanced',max_iter=2000,random_state=570))])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--labels',type=Path,default=DATA/'annotation_review.csv')
    parser.add_argument('--label-mode',choices=['reviewed','weak'],default='reviewed')
    args=parser.parse_args()
    annotated=read(args.labels)
    if args.label_mode == 'weak':
        if not all(r.get('label_source') == 'focal_sentence_keyword_rule_v1' for r in annotated):
            raise ValueError('Weak mode requires the separately generated rule annotations.')
        labeled=[{**r,'training_frame':r['weak_frame']} for r in annotated if r.get('weak_frame') in CLASSES]
    else:
        labeled=[{**r,'training_frame':r['manual_frame']} for r in annotated if r.get('manual_frame') in CLASSES and r.get('reviewer','').strip()]
    counts=Counter(r['training_frame'] for r in labeled)
    status={'label_mode':args.label_mode,'binary_examples':len(labeled),'human_reviewed_examples':len(labeled) if args.label_mode=='reviewed' else 0,'class_counts':dict(counts),
            'required_per_class':25,'labels_file':str(args.labels.relative_to(ROOT)) if args.labels.is_relative_to(ROOT) else str(args.labels),
            'status':'awaiting_review_labels'}
    if any(counts[c]<25 for c in CLASSES):
        (OUT/'classifier_status.json').write_text(json.dumps(status,indent=2))
        print(json.dumps(status,indent=2))
        return
    groups=np.array([r['document_id'] for r in labeled])
    labels=np.array([r['training_frame'] for r in labeled])
    if len(set(groups))<3:
        raise ValueError('At least three source documents are required for the planned grouped evaluation.')
    # Keep every document intact. Overlapping contexts never cross a fold boundary.
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=570).split(labeled,labels,groups))
    for train,test in folds:
        if len(set(labels[train]))<2:
            raise ValueError('A grouped training fold lacks a focal class. Review corpus/class balance before fitting.')
        assert not set(groups[train]) & set(groups[test])
    metrics, predictions, splits=[],[],[]
    for variant,mask,mask_cues in [('original',False,False),('company_policy_names_masked',True,False),('names_and_rule_cues_masked',True,True)]:
        texts=np.array([features(r,mask,mask_cues) for r in labeled])
        pred=np.empty(len(labels),dtype=object)
        prob=np.zeros(len(labels))
        baseline_pred=np.empty(len(labels),dtype=object)
        for fold,(train,test) in enumerate(folds,1):
            model=pipeline().fit(texts[train],labels[train])
            pred[test]=model.predict(texts[test])
            j=list(model.classes_).index('TECHNICAL')
            prob[test]=model.predict_proba(texts[test])[:,j]
            dummy=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(train),1)),labels[train])
            baseline_pred[test]=dummy.predict(np.zeros((len(test),1)))
            if variant=='original':
                for i in test:
                    splits.append({'context_id':labeled[i]['context_id'],'document_id':groups[i],'held_out_fold':fold})
        report=classification_report(labels,pred,labels=CLASSES,output_dict=True,zero_division=0)
        metrics.append({'variant':variant,'macro_f1':f1_score(labels,pred,labels=CLASSES,average='macro',zero_division=0),
                        'label_mode':args.label_mode,'evaluation_target':'agreement with heuristic labels; not human semantic accuracy' if args.label_mode=='weak' else 'agreement with reviewed labels',
                        'majority_baseline_macro_f1':f1_score(labels,baseline_pred,labels=CLASSES,average='macro',zero_division=0),
                        'classification_report':report,'confusion_matrix_labels':CLASSES,
                        'confusion_matrix':confusion_matrix(labels,pred,labels=CLASSES).tolist()})
        predictions.extend({'variant':variant,'context_id':r['context_id'],'document_id':r['document_id'],
                            'true_frame':labels[i],'predicted_frame':pred[i],'p_technical':float(prob[i]),
                            'correct':bool(labels[i]==pred[i]),'context':r['context']} for i,r in enumerate(labeled))
    # The masked version is the predeclared final model, avoiding company-name shortcuts.
    final=pipeline().fit([features(r,True) for r in labeled],labels)
    all_rows=read(DATA/'keyword_contexts.csv')
    probs=final.predict_proba([features(r,True) for r in all_rows])[:,list(final.classes_).index('TECHNICAL')]
    applied=[]
    training_ids={r['context_id'] for r in labeled}
    for r,p in zip(all_rows,probs):
        applied.append({**r,'p_technical':float(p),'binary_prediction':'TECHNICAL' if p>=.5 else 'GOVERNANCE',
                        'near_half_review_flag':.4<=p<=.6,'was_training_example':r['context_id'] in training_ids,
                        'interpretation':'binary extrapolation; close reading needed for MIXED/OTHER; probability uncalibrated'})
    coeff=final.named_steps['logistic'].coef_[0]
    names=final.named_steps['tfidf'].get_feature_names_out()
    ordered=np.argsort(coeff)
    write_csv(OUT/'classifier_features.csv',[{'term':names[j],'coefficient_toward_technical':float(coeff[j])}
                                             for j in np.concatenate([ordered[:20],ordered[-20:]])])
    write_csv(OUT/'classifier_grouped_splits.csv',splits)
    write_csv(OUT/'classifier_held_out_predictions.csv',predictions)
    write_csv(OUT/'classifier_all_predictions.csv',applied)
    (OUT/'classifier_metrics.json').write_text(json.dumps(metrics,indent=2))
    status.update(status='completed_with_weak_labels' if args.label_mode=='weak' else 'completed_with_review_labels',folds=3,probability_review_interval=[.4,.6],probabilities_calibrated=False,
                  evaluation_target='rule-label agreement, not independent human accuracy' if args.label_mode=='weak' else 'reviewed-label agreement')
    (OUT/'classifier_status.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))

if __name__=='__main__':
    main()
