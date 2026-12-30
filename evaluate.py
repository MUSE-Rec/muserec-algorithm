"""Evaluate a joint scratch checkpoint on MIND or BeautyFull with cached SID decoding."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.utils.data import DataLoader

from core.cached_decoding import JointBatch, Decode
from core.dataset import CompiledTestSampleDataset
from independent_decoder_fusion import _load_config
from trainer import Trainer


def features(uid, steps, keep):
    """Compute score features only on unique candidates. Never use the target here."""
    parts = []
    for scores in (uid, steps.sum(-1)):
        delta = scores - scores.masked_fill(~keep, -torch.inf).amax(1, keepdim=True)
        probs = delta.masked_fill(~keep, -torch.inf).softmax(1)
        count = keep.sum(1, keepdim=True)
        centered = scores - (scores * keep).sum(1, keepdim=True) / count
        dev = ((centered.square() * keep).sum(1, keepdim=True) / count).sqrt()
        parts.extend([scores, delta, centered / dev.clamp_min(1e-6), probs])
    return torch.cat([torch.stack(parts, dim=-1), steps], dim=-1)


@torch.inference_mode()
def collect(engine, data, batch_size, learned, cache):
    """Score the top-20 union. Preserve every test query, including retrieval misses."""
    rows = []
    loader = DataLoader(CompiledTestSampleDataset(data), batch_size=batch_size, collate_fn=list)
    for batch in loader:
        decoder = Decode(engine, batch, cache=cache)
        logits = engine.m._uid_logits(decoder.root).float()
        uid = logits.topk(20, dim=1).indices
        sid = decoder.beam(20, per_slot=learned)
        ids = torch.cat((uid, sid), dim=1).sort(dim=1).values
        keep = torch.ones_like(ids, dtype=torch.bool)
        keep[:, 1:] = ids[:, 1:] != ids[:, :-1]
        x = features(logits.gather(1, ids), decoder.rescore(ids), keep)
        y = torch.tensor([r['target_uid'] for r in batch])
        rows.append((uid.cpu(), sid.cpu(), ids.cpu(), keep.cpu(), x.cpu(), y))
    if not rows:
        raise ValueError('Empty split. Check dataset files and preprocessing.')
    return tuple(torch.cat(column).numpy() for column in zip(*rows))


def fit(validation):
    """Use validation queries with a positive in the union. No test labels enter fitting."""
    _, _, ids, keep, x, y = validation
    hits = ids == y[:, None]
    use = keep & hits.any(axis=1, keepdims=True)
    if not use.any():
        raise ValueError('No validation target retrieved. Check the checkpoint and catalog.')
    model = HistGradientBoostingClassifier(
        max_iter=60, learning_rate=.08, max_leaf_nodes=7, min_samples_leaf=100,
        l2_regularization=4., early_stopping=False, random_state=42)
    return model.fit(x[use], hits[use])


def metrics(items, y):
    hits = items == y[:, None]
    discount = 1 / np.log2(np.arange(items.shape[1]) + 2)
    out = {}
    for k in (5, 10, 20):
        out[f'recall@{k}'] = float(hits[:, :k].any(axis=1).mean())
        out[f'ndcg@{k}'] = float((hits[:, :k] @ discount[:k]).mean())
    return out


def evaluate(test, ranker=None):
    uid, sid, ids, keep, x, y = test
    scores = np.full(keep.shape, -np.inf)
    if ranker is None:
        scores[keep] = .5 * (x[..., 2] + x[..., 6])[keep]
    else:
        scores[keep] = ranker.predict_proba(x[keep])[:, 1]
    order = np.argsort(-scores, axis=1, kind='stable')[:, :20]
    fused = np.take_along_axis(ids, order, axis=1)
    return {name: metrics(items, y) for name, items in [('uid', uid), ('sid', sid), ('fusion', fused)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--fusion', choices=['fixed', 'learned'], default='fixed')
    parser.add_argument('--no-cache', action='store_true')
    args = parser.parse_args()
    config = _load_config(args.checkpoint, args.device)
    learned = args.fusion == 'learned'
    if config.data not in ('mindf', 'beautyfull') or (learned and config.data != 'beautyfull'):
        parser.error('Use mindf with fixed fusion or beautyfull with fixed or learned fusion.')
    trainer = Trainer(config)
    trainer._load_checkpoint_for_eval(args.checkpoint)
    engine = JointBatch(trainer.model_core.eval())
    settings = (args.batch_size, learned, not args.no_cache)
    ranker = fit(collect(engine, trainer.compiled.valid, *settings)) if learned else None
    test = collect(engine, trainer.compiled.test, *settings)
    result = dict(dataset=config.data, seed=config.seed, fusion_rule=args.fusion,
                  queries=len(test[-1]), metrics=evaluate(test, ranker))
    output = args.checkpoint.with_suffix('.' + args.fusion + '.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(output, output.read_text())


if __name__ == '__main__':
    main()
