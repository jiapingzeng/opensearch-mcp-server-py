# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Payload helpers the cluster overview uses: typed _cat tables and the per-section caps."""

import json
import pytest
from tools.ui_resources import (
    CLUSTER_OVERVIEW_VIEW_URI,
    STRUCTURED_CONTENT_MAX_BYTES,
    STRUCTURED_CONTENT_MAX_COLUMNS,
    STRUCTURED_CONTENT_MAX_ROWS,
    cap_section_tables,
    cat_table_payload,
    resource_meta,
    view_description,
)


CAT_INDICES = [
    {
        'health': 'yellow',
        'status': 'open',
        'index': 'logs',
        'pri': '1',
        'docs.count': '6',
        'store.size': '12.5kb',
        'pri.store.size': '12.5kb',
    },
    {
        'health': 'green',
        'status': 'open',
        'index': 'ts',
        'pri': '1',
        'docs.count': '33',
        'store.size': '1.1mb',
        'pri.store.size': '1.1mb',
    },
]


class TestCatTablePayloads:
    def test_types_numbers_and_byte_sizes(self):
        payload = cat_table_payload(CAT_INDICES, 'c1', 'Indices', '_cat/indices')
        assert payload['kind'] == 'cat_table' and payload['cluster'] == 'c1'
        assert payload['meta']['title'] == 'Indices'
        types = dict(zip(payload['columns'], payload['meta']['column_types']))
        assert types == {
            'health': 'string',
            'status': 'string',
            'index': 'string',
            'pri': 'number',
            'docs.count': 'number',
            'store.size': 'bytes',
            'pri.store.size': 'bytes',
        }
        row = dict(zip(payload['columns'], payload['rows'][1]))
        assert row['docs.count'] == 33
        assert row['store.size'] == round(1.1 * 1024 * 1024)
        assert dict(zip(payload['columns'], payload['rows'][0]))['store.size'] == 12800

    def test_mixed_and_missing_values(self):
        rows = [
            {'state': 'STARTED', 'docs': '10', 'store': '1kb', 'node': 'n1', 'load': '1.5'},
            {'state': 'UNASSIGNED', 'docs': None, 'store': None, 'node': None, 'load': '0'},
            {'state': 'STARTED', 'docs': 'n/a', 'store': '2gb', 'extra': 'x', 'load': '2'},
        ]
        payload = cat_table_payload(rows, '', 'Shards', '_cat/shards')
        types = dict(zip(payload['columns'], payload['meta']['column_types']))
        assert types['docs'] == 'string'  # one non-numeric value keeps the raw strings
        assert types['store'] == 'bytes' and types['load'] == 'number'
        assert payload['columns'][-1] == 'extra'
        assert payload['rows'][1][:3] == ['UNASSIGNED', None, None]
        assert payload['rows'][0][4] == 1.5 and payload['rows'][1][4] == 0

    @pytest.mark.parametrize('entries', [None, {'a': 1}, ['x'], 'text'])
    def test_non_table_input(self, entries):
        assert cat_table_payload(entries, '', 't', 's') is None

    def test_identifier_columns_and_leading_zeros_stay_strings(self):
        rows = [
            {'index': '2024', 'shard': '0', 'prirep': 'p', 'ip': '10', 'node': '1', 'id': '42',
             'name': '7', 'node.id': '3', 'zip': '02134', 'code': '007', 'docs': '12'},
            {'index': '2025', 'shard': '1', 'prirep': 'r', 'ip': '11', 'node': '2', 'id': '43',
             'name': '8', 'node.id': '4', 'zip': '10001', 'code': '12', 'docs': '0'},
        ]  # fmt: skip
        payload = cat_table_payload(rows, '', 'Shards', '_cat/shards')
        types = dict(zip(payload['columns'], payload['meta']['column_types']))
        assert types == {**dict.fromkeys(rows[0], 'string'), 'docs': 'number'}
        first = dict(zip(payload['columns'], payload['rows'][0]))
        assert first['index'] == '2024' and first['shard'] == '0' and first['id'] == '42'
        assert first['zip'] == '02134' and first['code'] == '007'
        assert (
            first['docs'] == 12 and dict(zip(payload['columns'], payload['rows'][1]))['docs'] == 0
        )

    def test_unsafe_integers(self):
        cat = cat_table_payload([{'docs': '9007199254740993'}, {'docs': '3'}], '', 'T', 's')
        assert cat['rows'] == [['9007199254740993'], [3]]
        assert cat['meta']['integer_strings'] == ['docs']


def _section(rows, columns=('a',), **meta):
    return {'status': 'ok', 'columns': list(columns), 'rows': rows, 'meta': dict(meta)}


class TestSectionCaps:
    def test_rows_and_columns_are_cut_per_table(self):
        wide = [f'c{i}' for i in range(STRUCTURED_CONTENT_MAX_COLUMNS + 2)]
        tables = [
            _section([[1]] * (STRUCTURED_CONTENT_MAX_ROWS + 1)),
            _section([list(range(len(wide)))], wide, column_types=['number'] * len(wide)),
            _section([[1]]),
        ]
        payload = {'sections': dict(zip('xyz', tables))}
        cap_section_tables(payload, tables)
        rows, cols, small = tables
        assert len(rows['rows']) == STRUCTURED_CONTENT_MAX_ROWS
        assert rows['meta'] == {'truncated': True, 'row_count': STRUCTURED_CONTENT_MAX_ROWS + 1}
        assert len(cols['columns']) == STRUCTURED_CONTENT_MAX_COLUMNS
        assert len(cols['meta']['column_types']) == STRUCTURED_CONTENT_MAX_COLUMNS
        assert cols['meta']['column_count'] == len(wide) and 'row_count' not in cols['meta']
        assert small['meta'] == {}

    def test_the_largest_table_is_halved_until_the_payload_fits(self):
        big = _section([['x' * 300_000]] * 8)
        small = _section([['y']])
        payload = {'sections': {'big': big, 'small': small}}
        cap_section_tables(payload, [big, small])
        assert len(json.dumps(payload).encode()) <= STRUCTURED_CONTENT_MAX_BYTES
        assert len(big['rows']) == 2 and big['meta'] == {'truncated': True, 'row_count': 8}
        assert small['rows'] == [['y']] and small['meta'] == {}


class TestOverviewView:
    def test_resource_meta_grants_clipboard(self):
        assert resource_meta(CLUSTER_OVERVIEW_VIEW_URI) == {
            'ui': {'prefersBorder': True, 'permissions': {'clipboardWrite': {}}}
        }

    def test_present_tool_note_only_for_known_clients(self):
        from tools.tools import TOOL_REGISTRY

        info = TOOL_REGISTRY['ClusterOverviewTool']
        assert view_description(info, False) == info['description']
        assert view_description(info, True) == (
            f'{info["description"]} The details are in the view, so do not repeat them.'
        )
