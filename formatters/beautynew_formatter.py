"""Build the denser Beauty 2014 5-core cohort.

Select users deterministically, retain recent interactions, and preserve the experimental split seed.
"""

from ast import literal_eval
import gzip
import json

import pandas as pd

from formatters.base_amazon_formatter import AmazonFormatter
from utils.stable_random import stable_shuffle


class BeautyNewFormatter(AmazonFormatter):
    VER = 'v1.2-beauty-2014-core'
    USE_ALL_USERS_IN_PROCESSOR = True

    CORE_REVIEW_FILE = 'reviews_Beauty_5.json.gz'
    CORE_ITEM_LIMIT = 2880
    CORE_USER_LIMIT = 5047
    CORE_MIN_HISTORY = 4
    CORE_MAX_HISTORY = 19
    CORE_COHORT_SEED = 'beauty:cohort'

    def __init__(self, data_dir=None):
        super().__init__(subset='Beauty', data_dir=str(data_dir) if data_dir is not None else None)

    @classmethod
    def get_seed(cls):
        # Preserve the split used when this cohort was launched as beauty.
        return 'beauty'

    def _cache_meta_matches(self, cached_meta):
        return cached_meta.get('data_dir') == self.data_dir

    def load_items(self):
        path = self._resolve_path('meta_Beauty.json.gz', 'metadata')
        items = []
        with gzip.open(path, 'rt', encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # The original 2014 metadata uses Python dictionary literals.
                    row = literal_eval(line)
                items.append((row.get(self.IID_COL), row.get('title')))
        return self._normalize_items(pd.DataFrame(items, columns=[self.IID_COL, 'title']))

    def load_users(self):
        """Select the reproducible cohort and restrict the item table to its observed vocabulary."""
        path = self._resolve_path(self.CORE_REVIEW_FILE, 'review')
        reviews = self._normalize_interactions(self._load_data(path))
        positive = reviews[(reviews[self.RAT_COL] >= 4) & reviews[self.IID_COL].isin(self.items[self.IID_COL])]
        counts = positive.groupby(self.IID_COL).size().to_dict()
        ranked_items = sorted(counts, key=lambda item: (-counts[item], item))
        catalog = ranked_items[:self.CORE_ITEM_LIMIT]

        in_catalog = positive[positive[self.IID_COL].isin(catalog)]
        histories = (
            in_catalog.sort_values([self.DAT_COL, self.IID_COL])
            .groupby(self.UID_COL)[self.IID_COL].agg(list)
        )
        eligible = histories[histories.map(len) >= self.CORE_MIN_HISTORY]
        if eligible.empty:
            raise ValueError('Beauty 2014 has no eligible user histories after catalog filtering')
        order = stable_shuffle(sorted(positive[self.UID_COL].unique()), seed=self.CORE_COHORT_SEED)
        selected = [user for user in order if user in eligible.index][:self.CORE_USER_LIMIT]
        histories = eligible.loc[selected].map(lambda history: history[-self.CORE_MAX_HISTORY:])

        observed_items = {item for history in histories for item in history}
        self.items = self.items[self.items[self.IID_COL].isin(observed_items)].reset_index(drop=True)
        return histories.rename(self.HIS_COL).reset_index()
