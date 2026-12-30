import gzip
import json

import pandas as pd
import pytest

from utils import data
from utils.function import load_processor


def write_gz(path, rows):
    with gzip.open(path, 'wt') as out:
        for line in rows:
            out.write(line + '\n')


def test_all_events_loo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(data.DATA_DIRS, 'beautyfull', str(tmp_path))
    rows = [dict(reviewerID=u, asin=i, unixReviewTime=t, overall=1)
            for u in ('u1', 'u2') for i, t in zip('CABED', [3, 1, 2, 4, 4])]
    reviews = tmp_path / 'reviews_Beauty_5.json.gz'
    write_gz(reviews, map(json.dumps, rows))
    write_gz(tmp_path / 'meta_Beauty.json.gz', [repr(dict(asin=i, title=i)) for i in 'ABCEX'])
    for _ in range(2):
        p = load_processor('beautyfull').load()
        assert list(p.items.asin) == list('ABCDE')
        assert p.items.missing_title.sum() == 1
        assert p.finetune_set.history.tolist() == [list('ABC')] * 2
        assert p.valid_set.history.tolist() == [list('ABCE')] * 2
        assert p.test_set.history.tolist() == [list('ABCED')] * 2
        assert p.test_set.same_time.all() and not p.valid_set.same_time.any()
        assert p.test_set.train_count.sum() == 0
        assert p.processed_valid
        stats = json.loads(p._paths()['stats'].read_text())
        assert stats['train_targets'] == 4 and stats['interactions'] == 10
        assert not pd.read_parquet(p._paths()['finetune']).reviewerID.duplicated().any()

    write_gz(reviews, map(json.dumps, rows + rows[:1]))
    assert not p.processed_valid
    with pytest.raises(ValueError, match='unique'):
        load_processor('beautyfull').load()
