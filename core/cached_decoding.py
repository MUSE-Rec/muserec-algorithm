"""Parallel SID beam expansion and rescoring with a shared history cache."""
import numpy as np
import torch


SID = 'sid_content'
DENSE = 'embedding_content'


def tensor(data, model):
    return torch.as_tensor(data, dtype=torch.long, device=model.device)


class JointBatch:
    """Index the catalog once and pad each batch on the right."""

    def __init__(self, model):
        self.m = model
        self.views = tuple(model.config.compile_config.representation_names)
        self.targets = tuple(model.config.compile_config.target_names)
        if self.targets != (SID, 'uid'):
            raise ValueError('Expected a joint SID + UID checkpoint')
        assert self.views[:len(self.targets)] == self.targets
        assert not model.config.alignment_weight and not model.representation_pair_bias_zero_sum_weight
        if SID in self.views:
            self.codes = model._sid_item_codes(SID).long()
            assert self.codes.shape[1] == 4
            self.slots = [model._sid_slot_allowed_codes(i, SID) for i in range(4)]
            self.weights = model._sid_loss_weights(torch.arange(4, device=model.device), SID)
            self.trie = build_trie(self.codes, self.slots)

    def pack(self, batch):
        """Build the exact same prompt as the standard checkpoint evaluator."""
        m = self.m
        rows = [m._embed_specs_with_representation_ids(m._build_sample_specs(row)) for row in batch]
        x, t = zip(*rows)
        length = tensor([len(row) for row in x], m)
        x = torch.nn.utils.rnn.pad_sequence(x, batch_first=True).to(m.compute_dtype)
        t = torch.nn.utils.rnn.pad_sequence(t, batch_first=True)
        keep = torch.arange(x.size(1), device=m.device)[None] < length[:, None]
        return x, t, keep, length


def build_trie(codes, slots):
    """Dense child indices at each level. Leaf indices are catalog item IDs."""
    array = codes.cpu().numpy()
    if len(np.unique(array, axis=0)) != len(array):
        raise ValueError('The disambiguated SID must identify exactly one item')
    parent = np.zeros(len(array), dtype=int)
    edges = []
    for i, slot in enumerate(slots):
        child = (np.arange(len(array)) if i == len(slots)-1 else
                 np.unique(array[:, :i+1], axis=0, return_inverse=True)[1].reshape(-1))
        table = np.full((parent.max()+1, len(slot)), -1, dtype=np.int32)
        table[parent, array[:, i] - slot[0]] = child
        edges.append(torch.from_numpy(table).to(codes.device))
        parent = child
    return edges


class Decode:
    """Decode independent branches in a block-diagonal causal mask.

    All prefixes see the same history. Within the suffix, each candidate can
    see only its own earlier tokens. Rotary positions restart for each branch.
    """

    def __init__(self, engine, batch, cache=True):
        self.engine = engine
        self.m = m = engine.m
        self.x, self.t, self.keep, self.n = engine.pack(batch)
        self.size = len(batch)
        self.width = self.x.shape[1]
        mask = m._representation_attention_mask(self.keep.long(), self.t)
        result = m.encoder.model(inputs_embeds=self.x, attention_mask=mask, use_cache=cache, return_dict=True)
        self.cache = result.past_key_values if cache else None
        self.root = result.last_hidden_state[torch.arange(self.size, device=m.device), self.n - 1]
        if cache and not hasattr(self.cache, 'crop'):
            raise RuntimeError('Expected a mutable Transformers cache with crop support')

    def extend(self, codes):
        m = self.m
        b, count, depth = codes.shape
        length = count * depth
        suffix = m.sid_embeddings[SID](codes.flatten(1))
        new_types = self.t.new_full((b, length), m.attention_representation_to_id[SID])
        all_types = torch.cat((self.t, new_types), dim=1)
        pos = torch.arange(length, device=m.device)
        group = pos // depth
        block = (group[:, None] == group[None]) & (pos[:, None] >= pos[None])
        positions = self.n[:, None] + pos[None] % depth
        if self.cache is None:
            inputs = torch.cat((self.x, suffix), dim=1)
            positions = torch.cat((torch.arange(self.width, device=m.device).expand(b, -1), positions), dim=1)
            query_types = all_types
            visible = torch.cat((self.keep, torch.ones_like(new_types, dtype=torch.bool)), dim=1)
            idx = torch.arange(self.width + length, device=m.device)
            allowed = (idx[:, None] >= idx[None]) & visible[:, None, :]
            allowed[:, self.width:, self.width:] = block
        else:
            inputs = suffix
            query_types = new_types
            allowed = torch.cat((self.keep[:, None, :].expand(-1, length, -1),
                                 block.expand(b, -1, -1)), dim=2)
        mask = inputs.new_zeros((b, 1, *allowed.shape[1:]))
        if m.representation_pair_bias_enabled:
            bias = m.representation_pair_bias[None] + (
                m.representation_pair_bias_residual_scale * m.representation_pair_bias_head_residual)
            mask = bias[:, query_types[:, :, None], all_types[:, None, :]].permute(1, 0, 2, 3)
        mask = mask.masked_fill(~allowed[:, None], torch.finfo(inputs.dtype).min)
        out = m.encoder.model(inputs_embeds=inputs, position_ids=positions, attention_mask=mask,
                              past_key_values=self.cache, use_cache=self.cache is not None, return_dict=True)
        if self.cache is not None:
            self.cache.crop(self.width)
        return out.last_hidden_state[:, -length:].reshape(b, count, depth, -1)

    def beam(self, width=20, per_slot=False):
        """Apply the same global log-softmax and then the legal-prefix constraint."""
        b = self.size
        parent = self.n.new_zeros(b, 1)
        prefixes = self.n.new_empty(b, 1, 0)
        score = self.root.new_zeros(b, 1)
        for i, (slot, table) in enumerate(zip(self.engine.slots, self.engine.trie)):
            hidden = self.root[:, None] if i == 0 else self.extend(prefixes)[:, :, -1]
            logits = self.m._sid_logits(hidden, SID).float()
            allowed = logits[..., slot[0]:slot[-1]+1]
            logp = allowed.log_softmax(-1) if per_slot else logits.log_softmax(-1)[..., slot[0]:slot[-1]+1]
            children = table[parent]
            values = (score[..., None] + logp).masked_fill(children < 0, -torch.inf)
            score, indices = values.flatten(1).topk(width, dim=1)
            parent = children.flatten(1).gather(1, indices).long()
            prior = indices // len(slot)
            code = indices % len(slot) + slot[0]
            prefixes = torch.cat([prefixes.gather(1, prior[..., None].expand(-1, -1, i)),
                                  code[..., None]], dim=2)
        return parent

    def rescore(self, candidates):
        """Return the per-slot constrained log probabilities, including disambiguation."""
        codes = self.engine.codes[candidates]
        suffix = self.extend(codes[..., :-1])
        steps = []
        for i, slot in enumerate(self.engine.slots):
            h = self.root[:, None] if i == 0 else suffix[:, :, i-1]
            logits = self.m._sid_logits(h, SID).float()[..., slot[0]:slot[-1]+1]
            logp = logits.log_softmax(-1).expand(-1, candidates.shape[1], -1)
            steps.append(logp.gather(2, codes[:, :, i:i+1] - slot[0]).squeeze(2))
        return torch.stack(steps, dim=-1)
