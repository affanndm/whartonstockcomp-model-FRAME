# Decision process

## Purpose

Preserve an honest record of why securities and strategies were proposed, accepted, or rejected.

## Plain-English explanation

A screen creates a candidate, not a trade. The team checks numbers, business facts, valuation, and fit, then records a decision before execution. Rejected ideas remain useful evidence.

## Formal / technical definition

1. Generate a dated candidate.
2. Review quantitative evidence and data quality.
3. Review business and industry fundamentals.
4. Review price, valuation, and reverse DCF where appropriate.
5. Check portfolio fit against the Goal Engine budget.
6. Discuss important risks and disagreement as a team.
7. Approve or reject explicitly.
8. Record the decision and source evidence.
9. If approved, execute manually in WInS.
10. Review later against the original thesis without rewriting it.

The header-only `decisions/decision_log.csv` includes: `decision_id`, `timestamp`, `security`, `action`, `proposed_weight`, `strategic_sleeve`, `quantitative_evidence`, `fundamental_thesis`, `valuation_thesis`, `variant_perception`, `major_risks`, `portfolio_effect`, `thesis_break_conditions`, `team_decision`, `later_review`, and `lesson`. Record rejected securities and strategies too. Link larger memos under `research/` when needed.

## Inputs

Candidate research, dated data, valuation assumptions, portfolio-risk check, and team discussion.

## Outputs

An append-only decision history and later review. No fake decisions are seeded.

## Assumptions

Human approval is required for every trade. The CSV is a simple starting format; stable IDs and evidence links become mandatory as the workflow matures.

## Failure modes / limitations

Hindsight edits, missing rejected ideas, vague thesis-break conditions, or unsupported valuation assumptions erase learning. A CSV alone cannot enforce governance; team behavior must match it.

## How this affects an investment decision

The process makes the reasoning reviewable before outcomes are known and supports Trading Notes, the IPS, and the Final Report.

## Implementation status

The header-only decision log exists. No automated approval or order execution exists.
