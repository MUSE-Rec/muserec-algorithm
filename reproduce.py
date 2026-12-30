"""Train and evaluate the report profiles, one seed at a time, from the repository root."""

import argparse
import json
from pathlib import Path
import shlex
from statistics import mean, stdev
import subprocess
import sys

from core import TrainConfig
from utils.artifact_identity import resolve_trained_run_dir
from utils.config_init import ConfigInit


def profile(dataset, seed, device):
    """Keep upstream content and RQ-VAE settings fixed across recommender seeds."""
    mind = dataset == 'mindf'
    return dict(
        config='config/trainer/sid-uid-content-multi-decoder.yaml',
        data=dataset, seed=seed, device=device, model='scratch',
        maxitems=256, model_max_length=512, batch_size=16 if mind else 64,
        accumulate_batch=4 if mind else 1, main_metric='ndcg@10|loss' if mind else 'ndcg@10',
        sid_codebook_size=128 if mind else 512, sid_export='recon' if mind else 'coll',
        sid_epochs=0 if mind else 300, code_beam_width=20, code_beam_chunk_size=80,
        multi_candidate_topk=100 if mind else 20, multi_uid_weight=.75 if mind else .5,
        representation_pair_bias=True, representation_pair_bias_mode='head',
        representation_pair_bias_residual_scale=.30 if mind else .03,
        content_embedding_normalize=False, content_embedding_dim=0)


def checkpoint(options):
    parsed = ConfigInit([], {}, []).parse_kwargs(options.copy())
    config = TrainConfig.from_refconfig(parsed)
    return resolve_trained_run_dir(config) / 'best.pt'


def summary(rows):
    """Average across independent training seeds, using sample SD."""
    result = {}
    for head in rows[0]['metrics']:
        result[head] = {}
        for metric in rows[0]['metrics'][head]:
            values = [r['metrics'][head][metric] for r in rows]
            result[head][metric] = dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', choices=['mindf', 'beautyfull'], required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Specify distinct seeds.')
    rules = ['fixed'] if args.data == 'mindf' else ['fixed', 'learned']
    collected = {rule: [] for rule in rules}

    def run(*cmd):
        cmd = [sys.executable, *map(str, cmd)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    for seed in args.seeds:
        opts = profile(args.data, seed, args.device)
        path = checkpoint(opts)
        if not args.eval_only:
            flags = [x for k, v in opts.items() for x in ('--' + k, str(v).lower() if isinstance(v, bool) else v)]
            run('trainer.py', *flags)
        for rule in rules:
            run('evaluate.py', path, '--device', args.device, '--fusion', rule)
            if not args.dry_run:
                collected[rule].append(json.loads(path.with_suffix('.' + rule + '.json').read_text()))
    if not args.dry_run:
        report = {rule: dict(summary=summary(rows), runs=rows) for rule, rows in collected.items()}
        out = Path('artifacts') / (args.data + '-' + '-'.join(map(str, args.seeds)) + '.json')
        out.write_text(json.dumps(report, indent=2) + '\n')
        print(out)


if __name__ == '__main__':
    main()
