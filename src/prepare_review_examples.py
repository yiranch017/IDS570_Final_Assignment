"""Save assistant-interpreted examples for review; never populate human-label columns."""
from pathlib import Path
import csv
from run_pilot import write_csv

ROOT=Path(__file__).resolve().parents[1]
# Proposed decisions made after inspecting these passages. This is a purposive
# teaching/review sample, not independent validation or a prevalence estimate.
EXAMPLES={
 'openai_preparedness_v2_lex0013':('GOVERNANCE','Safety is part of the name of an internal advisory body with a specified oversight role.'),
 'anthropic_rsp_v22_lex0020':('GOVERNANCE','Internal incident procedures appear within explicit reporting and compliance arrangements.'),
 'anthropic_rsp_v22_lex0094':('GOVERNANCE','The target concerns employees being able to raise concerns despite contractual obligations.'),
 'anthropic_rsp_v22_lex0095':('GOVERNANCE','A non-disparagement clause must not prevent raising safety concerns; overlaps the preceding example.'),
 'anthropic_rsp_v22_lex0079':('GOVERNANCE','The focal term names a report shared with governing bodies before proceeding.'),
 'anthropic_rsp_v22_lex0080':('GOVERNANCE','The focal safeguards are subject to recurring approval and re-approval; check against MIXED after full-source reading.'),
 'anthropic_rsp_v22_lex0110':('GOVERNANCE','Safeguards Reports are communicated to the Board and external trust.'),
 'openai_preparedness_v2_lex0109':('GOVERNANCE','The immediate emphasis is employee access to testing summaries and recommendations.'),
 'xai_rmf_2025_lex0023':('GOVERNANCE','Public safety is invoked to justify redacting disclosure; the harm itself is not a technical intervention.'),
 'xai_rmf_2025_lex0024':('GOVERNANCE','Whistleblower protection and reporting to government agencies organize the focal public-safety concern.'),
 'anthropic_rsp_v22_lex0086':('TECHNICAL','Safety criteria constrain which interim protections can be chosen; nearby governance heading should not decide the target label.'),
 'openai_preparedness_v2_lex0087':('TECHNICAL','Oversight detects and prevents system harm or safeguard subversion; oversight here describes operational control.'),
 'xai_rmf_2025_lex0004':('TECHNICAL','Redundant model safeguards inhibit steps in specified misuse scenarios.'),
 'xai_rmf_2025_lex0005':('TECHNICAL','The safeguards inhibit identified bottlenecks; named collaborators elsewhere do not by themselves make the target governance.'),
 'xai_rmf_2025_lex0006':('TECHNICAL','Software and AI mechanisms detect and block abuses.'),
 'openai_preparedness_v2_lex0018':('TECHNICAL','The safe-to-deploy assessment is justified through measured capability limitations; review if release authority becomes the focal emphasis.'),
 'xai_grok4_2025_lex0009':('TECHNICAL','Safety training and a system prompt are interventions intended to mitigate undesirable behaviors.'),
 'xai_grok4_2025_lex0018':('TECHNICAL','Training-data filtering and classification are linked to data quality and safety.'),
 'xai_grok4_2025_lex0002':('TECHNICAL','Safety evaluations measure specified model behaviors across risk scenarios.'),
 'openai_preparedness_v2_lex0015':('MIXED','Deployment safely is tied to safeguards, expert recommendations, and leadership approval in the same account.'),
 'openai_preparedness_v2_lex0120':('MIXED','Resourcing safeguards is embedded in leadership deployment decisions and Board oversight.'),
 'anthropic_rsp_v22_lex0088':('MIXED','Safeguard assessments are explicitly made a basis for approving model decisions.'),
 'anthropic_rsp_v22_lex0018':('MIXED','Implementing required safeguards determines whether training or deployment can proceed.'),
 'anthropic_rsp_v22_lex0017':('MIXED','Threshold-triggered policy obligations join implementation and capability assessment.'),
 'anthropic_rsp_v22_lex0081':('MIXED','Upgrading safeguards is coupled to updating the policy and conducting a follow-up assessment.'),
 'anthropic_rsp_v22_lex0084':('MIXED','The protection requirement controls restrictions on deployment and scaling.'),
 'anthropic_rsp_v22_lex0085':('MIXED','Equivalent interim safeguards are subject to approval by named responsible officers.'),
 'anthropic_rsp_v22_lex0032':('OTHER','Safety describes the field of a named organization; that is not enough to establish the focal technical/governance frame.'),
 'openai_preparedness_v2_lex0017':('OTHER','A broad statement about planning and coordination for stronger models lacks a specific mechanism or authority in the focal clause.'),
}

if __name__=='__main__':
    with (ROOT/'data/expanded/keyword_contexts.csv').open() as f:
        rows={r['context_id']:r for r in csv.DictReader(f)}
    missing=set(EXAMPLES)-set(rows)
    assert not missing,missing
    proposed=[{**rows[ident],'assistant_frame':label,'assistant_reason':reason,
               'label_provenance':'assistant passage interpretation; unreviewed by user',
               'human_reviewed':False} for ident,(label,reason) in EXAMPLES.items()]
    write_csv(ROOT/'data/expanded/assistant_annotation_examples.csv',proposed)
    print(f'{len(proposed)} proposed examples; human review fields remain blank.')
