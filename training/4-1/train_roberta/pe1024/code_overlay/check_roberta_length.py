"""Build a worst-length fit smoke split, or score the widened model on the fixed 4-1 split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer


def tokens(tokenizer, path):
    with path.open(encoding='utf-8') as f:
        utt = sorted(json.load(f)['utterances'], key=lambda x: (int(x['startAt']), int(x['endAt'])))
    joined = ''
    for u in utt:
        if joined:
            joined += ' '
        joined += str(u.get('text', ''))
    return len(tokenizer(joined, add_special_tokens=False, truncation=False, verbose=False)['input_ids'])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--backbone', type=Path, required=True)
    a.add_argument('--fit', type=Path)
    a.add_argument('--smoke-fit', type=Path)
    a.add_argument('--baseline', type=Path)
    a.add_argument('--candidate', type=Path)
    a.add_argument('--out', type=Path)
    args = a.parse_args()
    tok = AutoTokenizer.from_pretrained(args.backbone, local_files_only=True)
    if args.smoke_fit:
        audio = {}
        for path in (args.data / 'audio_cache_aut/train').glob('index_*.json'):
            audio.update(json.loads(path.read_text()))
        rows = []
        for stem in args.fit.read_text().split():
            n = tokens(tok, args.data / 'train/label' / (stem + '.json'))
            rows.append((stem, n, sum(audio[stem])))
        long = sorted(rows, key=lambda row: (row[1], row[2]), reverse=True)[:4]
        long += [r for r in sorted(rows, key=lambda row: (min(row[1], 1023) * row[2]), reverse=True)
                 if r not in long][:4]
        args.smoke_fit.write_text(''.join(row[0] + '\n' for row in long))
        print(json.dumps({'fit_calls': len(rows), 'over_511': sum(r[1] > 511 for r in rows),
                          'over_1023': sum(r[1] > 1023 for r in rows),
                          'largest_fit': max(r[1] for r in rows), 'smoke_token_frames': [r[1:] for r in long]}))
        return
    sys.path[:0] = [str(Path(__file__).parent / 'tools/ledger')]
    from m4_format import load_targets, check_probs, load_probs
    from m4_metrics import EvalSet, per_call_41, bootstrap

    labels = args.data / 'test/label'
    val = EvalSet(*load_targets(str(labels)))
    old, new = load_probs(args.baseline), load_probs(args.candidate)
    for d in (old, new):
        check_probs(d, val.label_files, val.n_utt, 'RoBERTa 4-1')
    tok_len = np.asarray([tokens(tok, labels / file) for file in val.label_files])
    old_j, new_j = per_call_41(val, old['probs'] >= .5), per_call_41(val, new['probs'] >= .5)
    report = {'old_cap_content': 511, 'new_cap_content': 1023,
              'old_truncated_calls': int((tok_len > 511).sum()), 'new_truncated_calls': int((tok_len > 1023).sum()),
              'old_dropped_tokens': int((tok_len - 511).clip(0).sum()),
              'new_dropped_tokens': int((tok_len - 1023).clip(0).sum())}
    for name, mask in [('all', tok_len >= 0), ('originally_truncated', tok_len > 511), ('unaffected', tok_len <= 511)]:
        group = type('Size', (), {'n_utt': val.n_utt[mask]})()
        report[name] = dict(calls=int(mask.sum()), original_41=float(old_j[mask].mean()),
                            extended_41=float(new_j[mask].mean()), **bootstrap(group, old_j[mask], new_j[mask], '4-1'))
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
