"""Summarize downloaded runs without requiring torch, wandb, or ESPnet."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def summarize(root):
    rows = []
    for path in sorted(root.glob('*/summary.json')):
        summary = json.loads(path.read_text())
        samples_path = path.parent / 'samples.jsonl'
        samples = [json.loads(line) for line in samples_path.read_text().splitlines()] if samples_path.exists() else []
        ties = [row for row in samples if row['route_reason'] == 'reward_tie']
        distinct_ties = [row for row in ties if row['unique_normalized_texts'] > 1]
        rows.append({
            'run': path.parent.name, 'mode': summary['mode'],
            'processed': summary['processed'], 'updates': summary['updates'],
            'usable_ratio': summary['usable_ratio'], 'reward_tie_groups': len(ties),
            'lexically_distinct_tie_groups': len(distinct_ties),
            'fallback_count': summary['fallback_count'],
            'generation_seconds': sum(row['generation_seconds'] for row in samples),
            'mean_reward_std': mean(row['reward_std'] for row in samples) if samples else None,
            'elapsed_seconds': summary['elapsed_seconds'],
            'wer': summary.get('evaluation', {}).get('wer'),
            'number_normalized_wer': summary.get('evaluation', {}).get('number_normalized_wer'),
            'baseline_number_normalized_wer': summary.get('baseline_evaluation', {}).get('number_normalized_wer'),
            'wandb_verified': (path.parent / 'wandb_verified.json').exists(),
        })
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    args = parser.parse_args()
    rows = summarize(args.runs)
    if not rows:
        raise SystemExit('No completed run summaries found')
    destination = args.runs / 'comparison.csv'
    with destination.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(destination)
