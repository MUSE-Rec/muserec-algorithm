"""Exercise joint markers, cache equivalence, union scoring and calibration offline."""

from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from transformers import LlamaConfig, LlamaModel

from core.model import SequentialRecModel
from core.cached_decoding import JointBatch, Decode, SID, DENSE
from evaluate import collect, evaluate, fit, features, metrics
import pandas as pd


def tiny_model():
    """Use real attention and production serialization with a synthetic catalog."""
    torch.manual_seed(42)
    m = SequentialRecModel.__new__(SequentialRecModel)
    nn.Module.__init__(m)
    views = (SID, 'uid', DENSE)
    cfg = NS(representation_names=views, target_names=views[:2],
             representation_kind={SID: 'sid', 'uid': 'uid', DENSE: 'embedding'}.__getitem__)
    m.config = NS(is_multi_task=True, repr_combine='concat', compile_config=cfg, alignment_weight=0.)
    m.codes = torch.tensor([[i, 32 + i % 4, 64 + i % 3, 96] for i in range(32)])
    m._sid_item_code_buffer_names = {SID: 'codes'}
    m.compiled = NS(
        special_vocab={'marker_to_index': {m._target_marker_name(): 0, DENSE: 1}},
        prompt_main={'item_separator_ids': [1]},
        item_views={'uid': list(range(32)), SID: m.codes.tolist(), DENSE: list(range(32))},
        sid_metadata_for=lambda name: dict(base_num_quantizers=3, codebook_size=32,
                                           collision_token_offset=96, collision_vocab_size=1))
    m._sid_decoding_mode = lambda name: 'sequential'
    m._sid_decoding_value = lambda *args: .1
    m.code_collision_loss_weight = .1
    m.compute_dtype = torch.float32
    m.attention_representation_to_id = {'model': 0, SID: 1, 'uid': 2, DENSE: 3}
    m.representation_pair_bias_enabled = True
    m.representation_pair_bias_zero_sum_weight = 0.
    m.representation_pair_bias_mode = 'head'
    m.representation_pair_bias = torch.randn(4, 4)
    m.representation_pair_bias_head_residual = torch.randn(2, 4, 4)
    m.representation_pair_bias_residual_scale = .3
    m.type_marker_embedding = nn.Embedding(2, 16)
    m.uid_embedding = nn.Embedding(32, 16)
    m.uid_head = nn.Linear(16, 32)
    m.sid_embeddings = nn.ModuleDict({SID: nn.Embedding(97, 16)})
    m.sid_heads = nn.ModuleDict({SID: nn.Linear(16, 97)})
    m.embedding_tables = nn.ModuleDict({DENSE: nn.Embedding(32, 16)})
    m.embedding_projections = nn.ModuleDict({DENSE: nn.Linear(16, 16)})
    model = LlamaModel(LlamaConfig(vocab_size=8, hidden_size=16, intermediate_size=32,
                                  num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1))
    m.encoder = NS(model=model.eval(), embed_model_tokens=model.get_input_embeddings())
    return m.eval()


def test_joint_prediction_matches_training_prefix():
    m = tiny_model()
    spec = m._build_sample_specs(dict(history_uids=[1, 2]))
    x, t = m._embed_specs_with_representation_ids(spec)
    assert t.tolist() == [0, 1, 1, 1, 1, 2, 3, 3, 0] * 2 + [0]
    for target in (0, 31):
        train = m._build_finetune_sample_inputs_multi(dict(sequence_uids=[1, 2, target]))
        torch.testing.assert_close(train['inputs_embeds'][:len(x)], x)
        torch.testing.assert_close(train['representation_ids'][:len(t)], t)


@torch.inference_mode()
def test_cached_beams_and_union():
    engine = JointBatch(tiny_model())
    batch = [dict(history_uids=[1, 2]), dict(history_uids=[0])]
    cached, full = [Decode(engine, batch, cache=flag) for flag in (True, False)]
    for per_slot in (False, True):
        ids = cached.beam(per_slot=per_slot)
        torch.testing.assert_close(ids, full.beam(per_slot=per_slot))
        torch.testing.assert_close(cached.rescore(ids), full.rescore(ids), atol=1e-5, rtol=1e-5)
    data = pd.DataFrame([dict(uid=i, history_uids=[1, 2], target_uid=i, history_item_count=2,
                              total_input_length=19, target_pos=2) for i in range(32)])
    scores = collect(engine, data, 8, True, True)
    for ranker in (None, fit(scores)):
        result = evaluate(scores, ranker)
        assert result['fusion']['recall@20'] == 20/32


def test_features_mask_and_retrieval_misses():
    x = features(torch.tensor([[1., 1., 3.]]), torch.ones(1, 3, 4),
                 torch.tensor([[True, False, True]]))
    assert x.shape == (1, 3, 12)
    assert x[0, :, 2].tolist() == [-1., -1., 1.]
    assert x[0, 1, 3] == 0.
    ranks = np.tile(np.arange(20), (2, 1))
    assert metrics(ranks, np.array([0, 25]))['ndcg@10'] == .5
