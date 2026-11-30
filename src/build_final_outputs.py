"""Assemble descriptive results and traceable close-reading evidence for the report."""
from pathlib import Path
from collections import Counter
import csv
import json
import os
import re
import unicodedata
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2]/'.model_cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pypdf import PdfReader
from run_pilot import write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/expanded'
FINAL = ROOT/'outputs/final'

def read(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))

def normalized(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC',text)).strip().lower()

def printed_page_number(document_id, text):
    """Read the printed locator independently of the PDF viewer's page count."""
    if document_id == 'anthropic_rsp_v22':
        match = re.search(r'responsible scaling policy, anthropic\s+(\d+)\s*$', normalized(text))
    elif document_id == 'xai_rmf_2025':
        match = re.match(r'\s*(\d+)\b', text)
    else:
        match = re.search(r'\n(\d+)\s*$', text)
    if match is None:
        raise ValueError(f'No printed page number found for {document_id}')
    return match[1]

READINGS = [
 ('openai_preparedness_v2_lex0013','Safety Advisory Group','GOVERNANCE','An advisory body recommends safeguards while leadership retains approval authority; the named committee oversees decisions.'),
 ('openai_preparedness_v2_lex0087','Reliable and Robust System Oversight','TECHNICAL','Oversight here describes detecting and preventing harmful model actions; the word alone does not identify board governance.'),
 ('openai_preparedness_v2_lex0112','protect intellectual property or safety','GOVERNANCE','Safety is a reason for limiting public disclosure, alongside intellectual property.'),
 ('anthropic_rsp_v22_lex0077','The Safeguards Report(s) will be escalated','GOVERNANCE','A report carries technical evidence into a decision by the CEO and Responsible Scaling Officer.'),
 ('anthropic_rsp_v22_lex0088','approving relevant model training','MIXED','The officer approves training or deployment on the basis of capability and safeguard assessments; evidence and authority are explicitly joined.'),
 ('anthropic_rsp_v22_lex0094','Employee agreements','GOVERNANCE','Employee agreements preserve the possibility of publicly raising safety concerns; responsibility includes channels for contestation.'),
 ('anthropic_rsp_v22_lex0064','We will document our implementation','MIXED','Implementation is translated into a Safeguards Report; the focal use links protective measures and organizational evidence.'),
 ('anthropic_rsp_v22_lex0089','Readiness: We will develop internal safety procedures','MIXED','Incident procedures connect organizational readiness to pausing training, security responses, and access restrictions.'),
 ('xai_rmf_2025_lex0023','However, to protect public safety','GOVERNANCE','Public safety helps justify redaction; the next page offers vetted external readers possible access to unredacted versions.'),
 ('xai_rmf_2025_lex0024','xAI employees have whistleblower protections','GOVERNANCE','Whistleblower protections connect safety concerns to government agencies.'),
 ('xai_rmf_2025_lex0025','We may perform a post-mortem','GOVERNANCE','The near-half prediction accompanies a proposal to learn from safety culture and systemic factors after an incident.'),
 ('xai_grok4_2025_lex0009','on top of our safety training','TECHNICAL','Safety training and a system prompt are stated model interventions; this is a supplementary model-card example.'),
]

def main():
    FINAL.mkdir(exist_ok=True)
    manifest = read('outputs/expanded/source_manifest.csv')
    terms = read('outputs/expanded/term_frequencies.csv')
    frameworks = [r for r in manifest if r['genre']=='risk_framework']
    summary=[]
    for doc in frameworks:
        n=int(doc['words']); safe=int(doc['safety_mentions']); family=int(doc['keyword_family_mentions'])
        guards=sum(int(r['mentions']) for r in terms if r['document_id']==doc['document_id'] and r['term'].startswith('safeguard'))
        summary.append({'company':doc['company'],'document_id':doc['document_id'],'words':n,'safety':safe,
                        'safeguard_family':guards,'all_family':family,'safety_per_1000':1000*safe/n,
                        'safeguard_family_per_1000':1000*guards/n,'all_family_per_1000':1000*family/n})
    write_csv(FINAL/'framework_lexical_summary.csv',summary)
    x=np.arange(3);fig,ax=plt.subplots(figsize=(7.1,2.8))
    ax.bar(x-.18,[r['safety_per_1000'] for r in summary],.36,label='Literal safety',color='#31688e')
    ax.bar(x+.18,[r['safeguard_family_per_1000'] for r in summary],.36,label='Safeguard forms',color='#bf7c47')
    ax.set_xticks(x,[r['company'] for r in summary]);ax.set_ylabel('Mentions per 1,000 words')
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,ncol=2,loc='upper right')
    ax.set_ylim(0,16);fig.tight_layout();fig.savefig(FINAL/'framework_lexical_rates.png',dpi=220);plt.close(fig)
    metrics=json.loads((OUT/'classifier_metrics.json').read_text())
    write_csv(FINAL/'classifier_comparison.csv',[{'variant':r['variant'],'macro_f1':r['macro_f1'],
              'majority_macro_f1':r['majority_baseline_macro_f1'],'governance_recall':r['classification_report']['GOVERNANCE']['recall'],
              'technical_recall':r['classification_report']['TECHNICAL']['recall'],
              'target':'held-out agreement with weak rule labels'} for r in metrics])
    predictions=read('outputs/expanded/classifier_all_predictions.csv')
    byid={r['context_id']:r for r in predictions}
    human={r['context_id']:r for r in read('data/expanded/annotation_review.csv')
           if r['manual_frame'] and r['reviewer'].strip()}
    clarified={r['context_id']:r for r in read('data/review/immediate_function_review.csv')}
    evidence=[]; pdfs={}
    for ident,anchor,frame,interpretation in READINGS:
        row=byid[ident];doc=row['document_id']
        if doc not in pdfs:pdfs[doc]=PdfReader(ROOT/'data/original_pdfs'/f'{doc}.pdf')
        pages=[i+1 for i,p in enumerate(pdfs[doc].pages) if normalized(anchor) in normalized(p.extract_text())]
        assert pages, (ident,anchor)
        printed=[printed_page_number(doc,pdfs[doc].pages[i-1].extract_text()) for i in pages]
        manual=human.get(ident,{})
        clarification=clarified.get(ident,{})
        evidence.append({'context_id':ident,'document_id':doc,'source_url':row['source_url'],
                         'verified_pdf_viewer_pages':';'.join(map(str,pages)),
                         'verified_document_pages':';'.join(printed),'verification_anchor':anchor,
                         'assistant_reading':frame,'interpretation':interpretation,
                         'p_technical_final_model':row['p_technical'],'training_example':row['was_training_example'],
                         'human_reviewed':bool(manual),
                         'original_manual_frame':manual.get('manual_frame',''),
                         'manual_reviewer':manual.get('reviewer',''),
                         'assistant_immediate_function_frame':clarification.get('immediate_function_frame',''),
                         'assistant_revision_status':clarification.get('revision_status',''),
                         'assistant_revision_human_confirmed':clarification.get('individual_revised_label_human_confirmed',''),
                         'provenance':'Initial assistant reading checked against retained PDF; original human code and assisted clarification are separate fields. Human review of the occurrence does not confirm the assistant interpretation.'})
    write_csv(FINAL/'close_reading_evidence.csv',evidence)
    types=Counter()
    for row in read('outputs/expanded/ner_entity_types.csv'):types[row['entity_type']]+=int(row['mentions'])
    write_csv(FINAL/'ner_type_summary.csv',[{'predicted_type':t,'raw_mentions':n} for t,n in types.most_common()])
    members=read('outputs/expanded/bert_framework_membership.csv')
    cluster_counts=Counter((r['cluster_k3'],r['company']) for r in members)
    write_csv(FINAL/'bert_cluster_company_counts.csv',[{'cluster':k,'company':c,'sampled_occurrences':cluster_counts[k,c]} for k in ['0','1','2'] for c in ['OpenAI','Anthropic','xAI']])
    stats={'documents':len(manifest),'words':sum(int(r['words']) for r in manifest),
           'keyword_occurrences':len(predictions),'literal_safety':sum(int(r['safety_mentions']) for r in manifest),
           'nontraining_occurrences':sum(r['was_training_example']=='False' for r in predictions),
           'near_half_all':sum(r['near_half_review_flag']=='True' for r in predictions),
           'near_half_nontraining':sum(r['was_training_example']=='False' and r['near_half_review_flag']=='True' for r in predictions),
           'original_human_reviewed_occurrences':len(human),
           'original_human_frame_counts':dict(Counter(r['manual_frame'] for r in human.values())),
           'assistant_revised_occurrences':sum(r['revision_status']=='revised interpretation' for r in clarified.values()),
           'classifier_retrained_after_review':False,
           'interpretation':'Predictions are model outputs, not estimated frame prevalence. The purposive human review is preserved separately from assistant interpretations and does not supply an independent accuracy estimate.'}
    (FINAL/'report_statistics.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
