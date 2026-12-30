"""Chronological leave-two-out split, shared by all BeautyFull experiments."""

import json
from collections import Counter

from processors.base_processor import Processor


class BeautyFullProcessor(Processor):
    VER = 'beautyfull-loo-v1'
    VALID_RATIO = 0.0  # No split by user.

    def load_public_sets(self):
        if self.processed_valid:
            return super().load_public_sets()

        source = self.load_formatted()
        paths = self._paths()
        users = self.users[[self.UID_COL, self.HIS_COL]]
        # The compiler trains on every transition in finetune and evaluates only
        # the final transition of each validation/test sequence.
        self.finetune_set = users.assign(history=users.history.map(lambda s: s[:-2]))
        self.valid_set = users.assign(history=users.history.map(lambda s: s[:-1]))
        self.test_set = users.copy()
        train_counts = Counter(item for seq in self.finetune_set.history for item in seq)
        for table, end in ((self.valid_set, -2), (self.test_set, -1)):
            table['same_time'] = self.users.timestamps.map(lambda t: t[end] == t[end - 1])
            table['train_count'] = table.history.map(lambda s: train_counts[s[-1]])
        self.num_finetune = self.num_test = len(users)
        for split, table in [('items', self.items), ('finetune', self.finetune_set),
                             ('valid', self.valid_set), ('test', self.test_set)]:
            table.to_parquet(paths[split], index=False)

        self._save_stats()
        stats = self._load_meta(paths['stats'])
        stats.update(interactions=int(users.history.map(len).sum()), train_events=sum(train_counts.values()),
                     train_targets=sum(train_counts.values()) - len(users),
                     test_time_ties=int(self.test_set.same_time.sum()),
                     valid_time_ties=int(self.valid_set.same_time.sum()),
                     test_cold=int((self.test_set.train_count == 0).sum()),
                     repeated_user_item_pairs=sum(len(s) - len(set(s)) for s in users.history),
                     missing_titles=int(self.items.missing_title.sum()))
        paths['stats'].write_text(json.dumps(stats, indent=2) + '\n')
        self._save_meta(source)
        meta = self._load_meta(paths['meta'])
        meta.update(split='leave-two-out', source_sha256=source['source_sha256'])
        paths['meta'].write_text(json.dumps(meta, indent=2) + '\n')

    @property
    def processed_valid(self):
        if not super().processed_valid:
            return False
        processed = self._load_meta(self._paths()['meta'])
        formatted = self._load_meta(self._formatted_paths()['meta'])
        return processed.get('source_sha256') == formatted.get('source_sha256')
