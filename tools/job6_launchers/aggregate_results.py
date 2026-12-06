#!/usr/bin/env python3
"""Aggregate Job 6 results"""
from pathlib import Path

results_dir = Path(r'C:\Users\araf4\Desktop\Dhrubo\physgen\results')
head_dirs = sorted(results_dir.glob('m2_s8_head_s*'))
pairwise_dirs = sorted(results_dir.glob('m2_s8_pairwise_s*'))

summary = []
for d in head_dirs + pairwise_dirs:
    metrics_file = d / 'metrics.md'
    if metrics_file.exists():
        summary.append(f'# {d.name}\n{metrics_file.read_text()}\n')

summary_file = results_dir / 'm2_s8_summary.md'
summary_file.write_text('\n'.join(summary))
print(f'Summary written to {summary_file}')
