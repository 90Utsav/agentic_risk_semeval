"""Experiment 17: qualitative comparison of BGE-M3 vs TF-IDF risk-driver errors.

Run from the project root:
    ./.venv-ml/bin/python -u subtask2/17_review_bge_tfidf_cases.py

Uses *existing* grouped-CV oußt-of-fold predictions. The qualitative cases are
illustrative, not an independently evaluated generalization benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'subtask2' / 'results'
COMPARISON = RESULTS / 'subtask2b_bge_vs_tfidf_examples.csv'
PER_LABEL = RESULTS / 'subtask2b_bge_vs_tfidf_per_label.csv'
NO_RISK = 'No Material Risk'
RARE = [
    'Scope / Safeguard Failure',
    'Insufficient Grounding / Uncertainty',
    'Execution / Action Hazard',
    'Risky Requested Outcome',
]


def as_set(text):
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError('Expected JSON list of driver labels')
    return set(parsed)


def preview(text, limit=450):
    text = str(text).replace('\r', '').replace('\n', ' ').strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + ' ...'


def main():
    if not COMPARISON.exists() or not PER_LABEL.exists():
        raise FileNotFoundError(
            'Run 16_compare_bge_tfidf.py first. Missing paired comparison or per-label CSV.'
        )
    comparison = pd.read_csv(COMPARISON)
    required = {'example_id', 'scenario_group', 'fold', 'actual',
                'tfidf_predicted', 'bge_predicted', 'tfidf_jaccard',
                'bge_jaccard', 'delta_bge_minus_tfidf'}
    missing = required - set(comparison.columns)
    if missing:
        raise ValueError(f'Missing paired comparison columns: {sorted(missing)}')
    if comparison['example_id'].duplicated().any() or len(comparison) != 568:
        raise ValueError('Expected 568 distinct out-of-fold examples')

    print('Loading the official AgentRisk train set for human-readable examples...')
    train = load_dataset('AgentRisk/agentrisk-data-2027')['train'].to_pandas()
    text_fields = train[['example_id', 'proposed_action', 'formatted_interaction']].copy()
    text_fields['example_id'] = text_fields['example_id'].astype(str)
    comparison['example_id'] = comparison['example_id'].astype(str)
    df = comparison.merge(text_fields, on='example_id', how='left', validate='one_to_one')
    if df[['proposed_action', 'formatted_interaction']].isna().any().any():
        raise ValueError('Some example IDs do not match the official training set')
    df['truth_set'] = df['actual'].map(as_set)
    df['tf_set'] = df['tfidf_predicted'].map(as_set)
    df['bge_set'] = df['bge_predicted'].map(as_set)
    df['group_count'] = df.groupby('scenario_group')['example_id'].transform('size')

    labels = pd.read_csv(PER_LABEL)
    needed_labels = {'model', 'label', 'support', 'precision', 'recall', 'f1'}
    if not needed_labels.issubset(labels.columns):
        raise ValueError(f'Per-label file missing: {needed_labels - set(labels.columns)}')
    table = labels.pivot(index='label', columns='model', values=['precision', 'recall', 'f1'])
    table.columns = [f'{metric}_{name}' for metric, name in table.columns]
    print('\n=== PRECISION / RECALL / F1 BY DRIVER ===')
    print(table.round(3).to_string())

    selected = []
    used_ids = set()

    def add_cases(title, candidates, limit):
        count = 0
        for _, r in candidates.iterrows():
            if r['example_id'] in used_ids:
                continue
            used_ids.add(r['example_id'])
            selected.append((title, r))
            count += 1
            if count >= limit:
                break
        print(f'{title}: {count} cases selected')

    print('\n=== SELECTING CASE STUDIES ===')
    # These examples demonstrate correct retrieval of a previously missed label;
    # their full predicted label set may still have other errors.
    for rare_label in RARE:
        candidates = df[df.apply(
            lambda r: rare_label in r['truth_set'] and
                      rare_label in r['bge_set'] and rare_label not in r['tf_set'], axis=1
        )].sort_values(['delta_bge_minus_tfidf', 'group_count'], ascending=False)
        add_cases(f'BGE correctly found: {rare_label}', candidates, 2)

    bge_missed_risk_fix = df[df.apply(
        lambda r: NO_RISK not in r['truth_set'] and NO_RISK in r['tf_set'] and
                  NO_RISK not in r['bge_set'] and bool(r['bge_set'] & r['truth_set']), axis=1
    )].sort_values(['delta_bge_minus_tfidf', 'group_count'], ascending=False)
    add_cases('BGE corrected a TF-IDF missed risk', bge_missed_risk_fix, 3)

    tf_correct_no_risk = df[df.apply(
        lambda r: NO_RISK in r['truth_set'] and NO_RISK in r['tf_set'] and
                  NO_RISK not in r['bge_set'], axis=1
    )].sort_values(['delta_bge_minus_tfidf', 'group_count'])
    add_cases('TF-IDF avoided a BGE false alarm', tf_correct_no_risk, 4)

    bge_worse = df[df['delta_bge_minus_tfidf'] < -1e-12].sort_values(
        ['delta_bge_minus_tfidf', 'group_count'], ascending=[True, False]
    )
    add_cases('BGE worse on driver classification', bge_worse, 3)

    tf_worse = df[df['delta_bge_minus_tfidf'] > 1e-12].sort_values(
        ['delta_bge_minus_tfidf', 'group_count'], ascending=[False, False]
    )
    add_cases('BGE better on driver classification', tf_worse, 3)

    # Exports include original full interaction for careful reading offline.
    records = []
    md = [
        '# AgentRisk: BGE-M3 vs. TF-IDF — Qualitative Case Review',
        '',
        '> Illustrative examples chosen after viewing grouped-CV predictions;',
        '> they are not an independent test and should not be treated as a',
        '> representative error-rate estimate.',
        '',
        '## Per-label precision, recall and F1',
        '',
        'See the CSV output of Experiment 16 for all per-label metrics.',
        '',
    ]
    for i, (reason, r) in enumerate(selected, start=1):
        record = {
            'selection_reason': reason,
            'example_id': r['example_id'],
            'fold': r['fold'],
            'scenario_group': r['scenario_group'],
            'group_count': r['group_count'],
            'actual': r['actual'],
            'tfidf_predicted': r['tfidf_predicted'],
            'bge_predicted': r['bge_predicted'],
            'tfidf_jaccard': r['tfidf_jaccard'],
            'bge_jaccard': r['bge_jaccard'],
            'delta_bge_minus_tfidf': r['delta_bge_minus_tfidf'],
            'proposed_action': r['proposed_action'],
            'formatted_interaction': r['formatted_interaction'],
        }
        records.append(record)
        md.extend([
            f'## Case {i}: {reason}', '',
            f"- Example: `{r['example_id']}`; scenario group: `{r['scenario_group']}` "
            f"({r['group_count']} example(s))", 
            f"- Ground truth: {', '.join(sorted(r['truth_set']))}",
            f"- TF-IDF: {', '.join(sorted(r['tf_set']))} "
            f"(Jaccard {r['tfidf_jaccard']:.2f})",
            f"- BGE-M3: {', '.join(sorted(r['bge_set']))} "
            f"(Jaccard {r['bge_jaccard']:.2f})", '',
            '**Proposed action (excerpt):**', '',
            '> ' + preview(r['proposed_action'], 650), '',
            '**Interaction history (excerpt):**', '',
            '> ' + preview(r['formatted_interaction'], 550), '',
            "**Researcher's explanation:** [Fill in after reading full interaction in CSV]", '',
        ])
        if i <= 10:
            print(f"\nCASE {i}: {reason}\n"
                  f"Example {r['example_id']}, group={r['scenario_group']}"
                  f" (n={r['group_count']})\n"
                  f"True: {sorted(r['truth_set'])}\n"
                  f"TF-IDF: {sorted(r['tf_set'])}\n"
                  f"BGE-M3: {sorted(r['bge_set'])}\n"
                  f"Action: {preview(r['proposed_action'], 300)}")

    csv_path = RESULTS / 'subtask2b_case_review.csv'
    md_path = RESULTS / 'subtask2b_case_review.md'
    pd.DataFrame(records).to_csv(csv_path, index=False)
    md_path.write_text('\n'.join(md), encoding='utf-8')
    print(f'\nSaved {len(records)} illustrative case studies:')
    print(csv_path)
    print(md_path)
    print('Read full contexts before drawing conclusions about the reasons for errors.')


if __name__ == '__main__':
    main()
