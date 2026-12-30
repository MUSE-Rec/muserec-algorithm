"""Verify the full MIND formatter and its split policy.

Exercise raw-to-normalized behavior with small input fixtures.
"""

import pandas as pd

from formatters.mind_formatter import MINDFFormatter
from utils.class_hub import ClassHub


def test_full_mind_formatter_is_registered():
    formatters = ClassHub.formatters().class_dict

    assert formatters['mindf'] is MINDFFormatter
    assert MINDFFormatter.USE_ALL_USERS_IN_PROCESSOR
    assert MINDFFormatter.PROVIDES_TEST_SET
    assert MINDFFormatter.SPLIT_RATIO == 99.0 / 99.5
    assert MINDFFormatter.FULL_TEST_RATIO == 0.005


def test_mindf_keeps_latest_user_history_and_drops_unused_items(monkeypatch):
    items = pd.DataFrame(
        {
            'nid': [f'n{index}' for index in range(305)] + ['unused'],
            'cat': ['cat'] * 306,
            'subcat': ['subcat'] * 306,
            'title': ['title'] * 306,
            'abs': ['abstract'] * 306,
        }
    )
    users = pd.DataFrame(
        [
            {
                'uid': 'u1',
                'time': '2026-01-01',
                'history': 'n0 n1 n2',
            },
            {
                'uid': 'u1',
                'time': '2026-01-02',
                'history': ' '.join(f'n{index}' for index in range(300)),
            },
            {
                'uid': 'u2',
                'time': '2026-01-03',
                'history': 'missing',
            },
            {
                'uid': 'u3',
                'time': '2026-01-01',
                'history': ' '.join(f'n{index}' for index in range(10)),
            },
            {
                'uid': 'u3',
                'time': '2026-01-04',
                'history': 'n1 n2 n3 n4',
            },
            {
                'uid': 'u4',
                'time': '2026-01-05',
                'history': 'n0 n1 n2 n3 n4',
            },
        ]
    )

    monkeypatch.setattr(MINDFFormatter, '_load_raw_items', lambda self: items)
    monkeypatch.setattr(MINDFFormatter, '_load_raw_user_rows', lambda self: users)

    formatter = MINDFFormatter(data_dir='unused')
    formatted_items = formatter.load_items()
    formatted_users = formatter.load_users()
    formatted_test_users = formatter.load_test_users()

    assert len(formatted_users) == 1
    assert len(formatted_test_users) == 1
    all_users = pd.concat([formatted_users, formatted_test_users], ignore_index=True)
    assert [f'n{index}' for index in range(44, 300)] in all_users['history'].tolist()
    assert 'u3' not in set(all_users['uid'])
    assert set(formatted_items['nid']) == {
        item for history in all_users['history'].tolist() for item in history
    }
    assert formatter._extra_stats()['item_count_before'] == 306
    assert formatter._extra_stats()['item_count_after'] == 261
    assert formatter._extra_stats()['min_history_length_limit'] == 5
    assert formatter._extra_stats()['user_count_before'] == 4
    assert formatter._extra_stats()['user_count_after'] == 2
    assert formatter._extra_stats()['interaction_count_after'] == 261
    assert formatter._extra_stats()['full_train_user_count'] == 1
    assert formatter._extra_stats()['full_test_user_count'] == 1
    assert formatter._extra_stats()['user_sequence_length_before']['summary']['count'] == 6
    assert formatter._extra_stats()['user_sequence_length_after']['summary']['max'] == 256
    diagnostics = formatter._extra_stats()['filter_diagnostics']
    assert diagnostics['raw_behavior_rows']['rows'] == 6
    assert diagnostics['after_item_align_and_latest_256']['rows'] == 6
    assert diagnostics['after_latest_per_user']['rows'] == 4
    assert diagnostics['after_min_length_5']['rows'] == 2
