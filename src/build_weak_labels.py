"""Transparent weak labels; never populate the independent human-review file.

These rules identify unambiguous *cue direction*, not verified semantic frames.
Mixed cues and absent cues abstain. Rule agreement is not human accuracy.
"""
from pathlib import Path
import csv
import re
from collections import Counter
import json
from run_pilot import write_csv

ROOT = Path(__file__).resolve().parents[1]
TECHNICAL_PATTERN = r'\b(?:train\w*|classifiers?|filters?|red.team\w*|benchmarks?|evaluat\w*|test\w*|jailbreak\w*|mitigat\w*|monitor\w*|refus\w*|adversarial|interpretability|detect\w*|subver\w*)\b'
GOVERNANCE_PATTERN = r'\b(?:governance|board|committee|officer|leadership|whistleblower|transparency|regulat\w*|governments?|legislation|disclos\w*|redact\w*|non.?compliance|non.disparagement|contractual|approv\w*|escalat\w*|publicly\s+rais\w*|internal\s+review)\b'
CUE_PATTERN = re.compile('(?:'+TECHNICAL_PATTERN+'|'+GOVERNANCE_PATTERN+')', re.I)

def focal_sentence(row):
    text = row['context']
    start, end = int(row['target_start_in_context']), int(row['target_end_in_context'])
    previous = list(re.finditer(r'[.!?](?:\s|$)', text[:start]))
    left = previous[-1].end() if previous else 0
    following = re.search(r'[.!?](?:\s|$)', text[end:])
    right = end + following.end() if following else len(text)
    return text[left:right].strip()

def main():
    with (ROOT/'data/expanded/keyword_contexts.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    result = []
    for row in rows:
        sentence = focal_sentence(row)
        technical = re.findall(TECHNICAL_PATTERN, sentence, re.I)
        governance = re.findall(GOVERNANCE_PATTERN, sentence, re.I)
        label = ('TECHNICAL' if technical and not governance else
                 'GOVERNANCE' if governance and not technical else
                 'MIXED_CUES' if technical and governance else 'ABSTAIN')
        result.append({**row, 'weak_frame': label, 'weak_focal_sentence': sentence,
                       'technical_cues': '; '.join(technical), 'governance_cues': '; '.join(governance),
                       'label_source': 'focal_sentence_keyword_rule_v1', 'human_reviewed': False})
    write_csv(ROOT/'data/expanded/weak_rule_annotations.csv', result)
    counts = Counter(r['weak_frame'] for r in result)
    binary = [r for r in result if r['weak_frame'] in ['TECHNICAL','GOVERNANCE']]
    metadata = {'rule_version': 1, 'counts': dict(counts), 'binary_examples': len(binary),
                'unique_binary_focal_sentences': len({r['weak_focal_sentence'] for r in binary}),
                'binary_overlap_groups': len({r['overlap_group'] for r in binary}),
                'technical_regex': TECHNICAL_PATTERN, 'governance_regex': GOVERNANCE_PATTERN,
                'unit': 'focal sentence fragment within the saved occurrence window',
                'human_validated': False,
                'limits': 'Cue proxies can mislabel the focal use; no cues is not OTHER and both cue sets is not a validated MIXED meaning. Rules were developed exploratorily on this corpus.'}
    (ROOT/'outputs/expanded/weak_rule_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k:v for k,v in metadata.items() if 'regex' not in k}, indent=2))

if __name__ == '__main__':
    main()
