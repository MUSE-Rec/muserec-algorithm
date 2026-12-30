"""Amazon Beauty 2014, complete 5-core release, including low ratings."""

import ast
from collections import defaultdict
import gzip
import hashlib
import html
import json
from pathlib import Path

import pandas as pd

from formatters.base_formatter import BaseFormatter


class BeautyFullFormatter(BaseFormatter):
    VER = 'beauty-2014-5core-v1'
    UID_COL, IID_COL, HIS_COL = 'reviewerID', 'asin', 'history'
    REQUIRE_STRINGIFY = True
    USE_ALL_USERS_IN_PROCESSOR = True
    REVIEWS = 'reviews_Beauty_5.json.gz'
    METADATA = 'meta_Beauty.json.gz'

    @property
    def default_attrs(self):
        return ['title']

    def _source(self, name):
        if not self.data_dir:
            raise ValueError('Configure beautyfull = /path/to/Beauty2014 in .data')
        return Path(self.data_dir) / name

    def _fingerprints(self):
        return {name: hashlib.sha256(self._source(name).read_bytes()).hexdigest()
                for name in (self.REVIEWS, self.METADATA)}

    def _extra_meta(self):
        return {'source_sha256': self._fingerprints(), 'order': 'unixReviewTime, source line'}

    def _cache_meta_matches(self, cached_meta):
        return not self.data_dir or cached_meta.get('source_sha256') == self._fingerprints()

    def load_items(self):
        # Build the catalog from interactions, not all ASINs in the metadata dump.
        self.events = defaultdict(list)
        catalog = set()
        with gzip.open(self._source(self.REVIEWS), 'rt', encoding='utf8') as src:
            for line, raw in enumerate(src):
                row = json.loads(raw)
                asin = row[self.IID_COL]
                catalog.add(asin)
                self.events[row[self.UID_COL]].append((int(row['unixReviewTime']), line, asin))

        titles = {}
        with gzip.open(self._source(self.METADATA), 'rt', encoding='utf8') as src:
            for raw in src:
                # The original metadata uses Python literals, not standard JSON.
                row = ast.literal_eval(raw)
                asin = row[self.IID_COL]
                if asin in catalog and row.get('title'):
                    titles.setdefault(asin, ' '.join(html.unescape(row['title']).split()))
        return pd.DataFrame([(asin, titles.get(asin) or 'Unknown product', not titles.get(asin))
                             for asin in sorted(catalog)], columns=[self.IID_COL, 'title', 'missing_title'])

    def load_users(self):
        rows = []
        for uid, events in sorted(self.events.items()):
            # Timestamps are day-resolution. Source order is a tie breaker, not a measured order.
            dates, _, items = zip(*sorted(events))
            if len(items) < 5 or len(set(items)) != len(items):
                raise ValueError('Expected complete 5-core users with unique reviewer/ASIN pairs')
            rows.append((uid, list(items), list(dates)))
        return pd.DataFrame(rows, columns=[self.UID_COL, self.HIS_COL, 'timestamps'])

    def _extra_stats(self):
        return {'interactions': int(self.users.history.map(len).sum()),
                'missing_titles': int(self.items.missing_title.sum())}
