"""Verify Amazon input formats and the two Beauty dataset selectors.

Use small temporary fixtures instead of downloading review data.
"""

import gzip
import json

import pytest
import pandas as pd

from formatters.automotive_formatter import AutomotiveFormatter
from formatters.beauty_formatter import BeautyFormatter
from formatters.beautynew_formatter import BeautyNewFormatter
from formatters.books_formatter import BooksFormatter
from formatters.cds_formatter import CDsFormatter
from utils.function import load_formatter, load_processor


def _write_jsonl_gzip(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row) + '\n')


def test_beauty_formatter_reads_all_beauty_files(tmp_path):
    _write_jsonl_gzip(
        tmp_path / 'meta_All_Beauty.json.gz',
        [
            {'asin': 'A1', 'title': 'Face &amp; Wash!'},
            {'asin': 'A2', 'title': 'Night Cream'},
        ],
    )
    _write_jsonl_gzip(
        tmp_path / 'All_Beauty.json.gz',
        [
            {'reviewerID': 'U1', 'asin': 'A2', 'overall': 5, 'reviewTime': '02 01, 2020'},
            {'reviewerID': 'U1', 'asin': 'A1', 'overall': 4, 'reviewTime': '01 01, 2020'},
            {'reviewerID': 'U1', 'asin': 'A2', 'overall': 2, 'reviewTime': '03 01, 2020'},
        ],
    )

    formatter = BeautyFormatter(data_dir=tmp_path)
    formatter.items = formatter.load_items()
    users = formatter.load_users()

    assert formatter.items['asin'].tolist() == ['A1', 'A2']
    assert users.to_dict('records') == [{'reviewerID': 'U1', 'history': ['A1', 'A2']}]


def test_beauty_2014_cohort_keeps_recent_positive_catalog_interactions(tmp_path, monkeypatch):
    rows = [
        ('U1', 'A3', 5, '03 01, 2014'),
        ('U1', 'A1', 4, '01 01, 2014'),
        ('U1', 'A2', 5, '02 01, 2014'),
        ('U1', 'A4', 5, '04 01, 2014'),
        ('U2', 'A1', 5, '01 01, 2014'),
        ('U2', 'A2', 3, '02 01, 2014'),
    ]
    _write_jsonl_gzip(
        tmp_path / 'reviews_Beauty_5.json.gz',
        [
            {'reviewerID': user, 'asin': item, 'overall': rating, 'reviewTime': date}
            for user, item, rating, date in rows
        ],
    )
    with gzip.open(tmp_path / 'meta_Beauty.json.gz', 'wt', encoding='utf-8') as file:
        for item in ('A1', 'A2', 'A3', 'A4'):
            file.write(repr({'asin': item, 'title': f'Title {item}'}) + '\n')

    monkeypatch.setattr(BeautyNewFormatter, 'CORE_ITEM_LIMIT', 3)
    monkeypatch.setattr(BeautyNewFormatter, 'CORE_MIN_HISTORY', 2)
    monkeypatch.setattr(BeautyNewFormatter, 'CORE_MAX_HISTORY', 2)
    formatter = load_formatter('beautynew', data_dir=tmp_path)
    formatter.items = formatter.load_items()
    users = formatter.load_users()

    assert formatter.USE_ALL_USERS_IN_PROCESSOR
    assert formatter.items['asin'].tolist() == ['A2', 'A3']
    assert users.to_dict('records') == [{'reviewerID': 'U1', 'history': ['A2', 'A3']}]


def test_beauty_dataset_names_select_separate_pipelines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old = load_formatter('beauty', data_dir=tmp_path)
    new = load_formatter('beautynew', data_dir=tmp_path)
    assert isinstance(old, BeautyFormatter)
    assert isinstance(new, BeautyNewFormatter)
    assert new.get_seed() == old.get_seed()
    assert load_processor('beauty').store_dir != load_processor('beautynew').store_dir


@pytest.mark.parametrize(
    ('formatter_class', 'subset'),
    [
        (BeautyFormatter, 'All_Beauty'),
        (CDsFormatter, 'CDs_and_Vinyl'),
        (BooksFormatter, 'Books'),
        (AutomotiveFormatter, 'Automotive'),
    ],
)
def test_amazon_formatters_use_explicit_dataset_filenames(tmp_path, formatter_class, subset):
    formatter = formatter_class(data_dir=tmp_path)
    assert formatter.subset == subset
    formatter.items = pd.DataFrame({'asin': []})

    with pytest.raises(FileNotFoundError, match=f'{subset}.json.gz'):
        formatter.load_users()
