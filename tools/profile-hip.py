"""Summarize ROCprofiler CSV from tools/prefill-parity.cpp with NANO_GPU_MASK=1."""
import argparse
import csv
import json
from collections import Counter, defaultdict


def category(name):
    if 'mul_mat_q<' in name:
        return 'quantized_matmul'
    if 'lightning_indexer' in name:
        return 'indexer'
    if 'top_k_mask' in name:
        return 'topk_mask'
    if 'top_k_radix' in name:
        return 'topk'
    if 'flash_attn' in name or 'fattn' in name:
        return 'attention'
    if 'causal_mask_kernel' in name:
        return 'mask'
    return 'other'


def summarize(rows):
    # A mask launch begins each trunk batch. Ignore decode and partial batches.
    times = defaultdict(Counter)
    batches = Counter()
    stage = None
    for row in rows:
        kind = category(row['Kernel_Name'])
        if kind == 'mask':
            height = int(row['Grid_Size_Y'])
            width = int(row['Grid_Size_X'])
            stage = None
            if height == 256:
                if 524288 - 2048 < width <= 524288:
                    stage = '512K'
                elif 262144 - 2048 < width <= 262144:
                    stage = '256K'
                elif 65536 < width <= 69632:
                    stage = '64K-68K'
                elif 30720 < width <= 32768:
                    stage = '30K-32K'
                elif 6144 < width <= 8192:
                    stage = '6K-8K'
            if stage:
                batches[stage] += 1
        if stage:
            times[stage][kind] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
    if batches['512K'] != 8 or batches['256K'] != 8:
        raise ValueError('Expected 8 zero-prefix batches at each boundary. Check the probe, mask flags and trace.')
    result = {}
    for stage, duration in times.items():
        total = sum(duration.values())
        result[stage] = {
            'batches': batches[stage],
            'ms_per_batch': {k: round(ns / batches[stage] / 1e6, 3) for k, ns in duration.items()},
            'kernel_time_pct': {k: round(100 * ns / total, 2) for k, ns in duration.items()},
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=argparse.FileType('r'))
    args = parser.parse_args()
    print(json.dumps(summarize(csv.DictReader(args.trace)), indent=2))
