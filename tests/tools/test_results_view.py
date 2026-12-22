# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The results view: search hits and PPL rows payloads, aggregations and the Dashboards link."""

import json
import pytest
from importlib import resources
from tools.ui_resources import (
    RESULTS_VIEW_URI,
    STRUCTURED_CONTENT_MAX_BYTES,
    cap_structured_content,
    dashboards_base_url,
    discover_ppl_url,
    finalize_view_payload,
    ppl_rows_payload,
    resource_meta,
    search_hits_payload,
    tool_ui_meta,
    view_structured_content,
)
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import unquote


SEARCH_RESPONSE = {
    'took': 3,
    'timed_out': False,
    '_shards': {'total': 1, 'successful': 1, 'skipped': 0, 'failed': 0},
    'hits': {
        'total': {'value': 2, 'relation': 'eq'},
        'max_score': 1.0,
        'hits': [
            {'_index': 'logs', '_id': '1', '_score': 1.0, '_source': {'a': 1, 'b': 'x'}},
            {'_index': 'logs', '_id': '2', '_score': 0.5, '_source': {'b': 'y', 'c': {'d': 2}}},
        ],
    },
}

PPL_RESPONSE = {
    'schema': [{'name': 'count()', 'type': 'bigint'}, {'name': 'host', 'type': 'string'}],
    'datarows': [[2, 'h1'], [1, 'h2']],
    'total': 2,
    'size': 2,
    'status': 200,
}


class TestSearchAndPplPayloads:
    def test_search_hits_shape(self):
        payload = search_hits_payload(SEARCH_RESPONSE, 'c1', 'logs')
        assert payload['kind'] == 'search_hits'
        assert payload['version'] == 1
        assert payload['cluster'] == 'c1'
        assert payload['columns'] == ['_index', '_id', '_score', 'a', 'b', 'c']
        assert payload['rows'] == [
            ['logs', '1', 1.0, 1, 'x', None],
            ['logs', '2', 0.5, None, 'y', {'d': 2}],
        ]
        meta = payload['meta']
        assert meta['total'] == 2 and meta['total_relation'] == 'eq'
        assert meta['took'] == 3 and meta['timed_out'] is False
        assert meta['_shards']['successful'] == 1
        assert meta['from'] == 0
        assert 'aggregations' not in meta

    @pytest.mark.parametrize(
        'query_dsl,expected',
        [
            ({'from': 20, 'query': {}}, 20),
            ('{"from": 10}', 10),
            ('not json', 0),
            ({'from': -1}, 0),
            ({'from': True}, 0),
            (None, 0),
        ],
    )
    def test_search_hits_page_offset(self, query_dsl, expected):
        payload = search_hits_payload(SEARCH_RESPONSE, '', 'logs', query_dsl)
        assert payload['meta']['from'] == expected

    def test_search_hits_aggregations_as_tables(self):
        response = {
            **SEARCH_RESPONSE,
            'aggregations': {
                'by_service': {
                    'buckets': [
                        {'key': 'auth', 'doc_count': 2, 'avg_latency': {'value': 11.5}},
                        {'key': 'search', 'doc_count': 1, 'avg_latency': {'value': 410.0}},
                    ]
                },
                'by_filter': {'buckets': {'errors': {'doc_count': 3}}},
                'max_latency': {'value': 950.0},
            },
        }
        tables = {
            t['name']: t for t in search_hits_payload(response, '', 'logs')['meta']['aggregations']
        }
        assert tables['by_service']['columns'] == ['key', 'doc_count', 'avg_latency']
        assert tables['by_service']['rows'] == [['auth', 2, 11.5], ['search', 1, 410.0]]
        assert tables['by_filter']['rows'] == [['errors', 3]]
        assert tables['max_latency']['rows'] == [[950.0]]

    @pytest.mark.parametrize('response', ['text', None, {'error': 'x'}, {'hits': []}])
    def test_search_hits_non_search_response(self, response):
        assert search_hits_payload(response, '', 'i') is None

    def test_unsafe_integers_become_strings_with_their_paths(self):
        big, small = 2**53 + 1, 2**53 - 1
        response = {
            'hits': {
                'hits': [
                    {
                        '_index': 'i',
                        '_id': '1',
                        '_score': 1.0,
                        '_source': {
                            'big': big,
                            'neg': -(2**63),
                            'ok': small,
                            'flag': True,
                            'user': {'id': 2**63 - 1, 'n': 1},
                            'tags': [big, 2],
                        },
                    },
                    {'_index': 'i', '_id': '2', '_score': 1.0, '_source': {'big': 5}},
                ]
            }
        }
        payload = search_hits_payload(response, '', 'i')
        cols = payload['columns']
        row = dict(zip(cols, payload['rows'][0]))
        assert row['big'] == '9007199254740993' and row['neg'] == '-9223372036854775808'
        assert row['ok'] == small and row['flag'] is True
        assert row['user'] == {'id': '9223372036854775807', 'n': 1}
        assert row['tags'] == ['9007199254740993', 2]
        assert dict(zip(cols, payload['rows'][1]))['big'] == 5
        assert payload['meta']['integer_strings'] == ['big', 'neg', 'user.id', 'tags']
        assert 'integer_strings' not in search_hits_payload(SEARCH_RESPONSE, '', 'logs')['meta']

    def test_ppl_unsafe_integers(self):
        ppl = ppl_rows_payload(
            {'schema': [{'name': 'id', 'type': 'bigint'}], 'datarows': [[2**60], [1], None]},
            '',
            'q',
        )
        assert ppl['rows'] == [[str(2**60)], [1], None]
        assert ppl['meta']['integer_strings'] == ['id']

    def test_agg_tables_keep_unsafe_integer_keys(self):
        response = {
            **SEARCH_RESPONSE,
            'aggregations': {'ids': {'buckets': [{'key': 2**62, 'doc_count': 1}]}},
        }
        table = search_hits_payload(response, '', 'logs')['meta']['aggregations'][0]
        assert table['rows'] == [[str(2**62), 1]]
        assert table['integer_strings'] == ['key']

    def test_ppl_rows_shape(self):
        payload = ppl_rows_payload(PPL_RESPONSE, 'c1', 'source=x | stats count() by host')
        assert payload['kind'] == 'ppl_rows'
        assert payload['columns'] == ['count()', 'host']
        assert payload['rows'] == [[2, 'h1'], [1, 'h2']]
        assert payload['meta']['column_types'] == ['bigint', 'string']

    @pytest.mark.parametrize('response', ['a|b\n1|2', None, {'schema': []}])
    def test_ppl_rows_non_jdbc_response(self, response):
        assert ppl_rows_payload(response, '', 'q') is None


class TestAggregations:
    @staticmethod
    def tables(aggregations, query_dsl=None):
        response = {**SEARCH_RESPONSE, 'aggregations': aggregations}
        meta = search_hits_payload(response, '', 'logs', query_dsl)['meta']
        named = {t['name']: t for t in meta.get('aggregations', [])}
        return named, meta.get('aggregation_notes', [])

    def test_percentiles_top_level_and_as_sub_columns(self):
        pct = {'values': {'50.0': 12.0, '99.0': 80.5, '99.0_as_string': '80.5ms'}}
        named, notes = self.tables(
            {
                'p': pct,
                'p_list': {'values': [{'key': 50.0, 'value': 1.0}, {'key': 99.0, 'value': 2.0}]},
                'by_svc': {'buckets': [{'key': 'api', 'doc_count': 3, 'lat': pct}]},
            }
        )
        assert named['p']['columns'] == ['key', 'value']
        assert named['p']['rows'] == [['50.0', 12.0], ['99.0', 80.5]]
        assert named['p_list']['rows'] == [['50.0', 1.0], ['99.0', 2.0]]
        assert named['by_svc']['columns'] == ['key', 'doc_count', 'lat[50.0]', 'lat[99.0]']
        assert named['by_svc']['rows'] == [['api', 3, 12.0, 80.5]]
        assert notes == []

    def test_top_hits_as_rows_and_as_sub_summary(self):
        hits = {
            'hits': {
                'total': {'value': 2},
                'hits': [
                    {'_index': 'logs', '_id': 'a', '_score': 1.0, '_source': {'msg': 'x'}},
                    {'_index': 'logs', '_id': 'b', '_score': 0.5, '_source': {'msg': 'y'}},
                ],
            }
        }
        named, _ = self.tables(
            {'latest': hits, 'by_svc': {'buckets': [{'key': 'api', 'doc_count': 2, 'top': hits}]}}
        )
        assert named['latest']['columns'] == ['_index', '_id', '_score', 'msg']
        assert named['latest']['rows'] == [['logs', 'a', 1.0, 'x'], ['logs', 'b', 0.5, 'y']]
        assert named['by_svc']['rows'] == [['api', 2, [{'msg': 'x'}, {'msg': 'y'}]]]

    def test_single_bucket_aggregations_recurse(self):
        named, notes = self.tables(
            {
                'errors': {
                    'doc_count': 4,
                    'avg_lat': {'value': 9.5},
                    'by_code': {'buckets': [{'key': 500, 'doc_count': 3}]},
                },
                'by_svc': {
                    'buckets': [
                        {
                            'key': 'api',
                            'doc_count': 5,
                            'items': {'doc_count': 7, 'max_price': {'value': 3.0}},
                        }
                    ]
                },
            }
        )
        assert named['errors']['columns'] == ['doc_count', 'avg_lat']
        assert named['errors']['rows'] == [[4, 9.5]]
        assert named['errors > by_code']['rows'] == [[500, 3]]
        assert named['by_svc']['columns'] == [
            'key',
            'doc_count',
            'items.doc_count',
            'items.max_price',
        ]
        assert named['by_svc']['rows'] == [['api', 5, 7, 3.0]]
        assert notes == []

    def test_composite_keys_and_sub_buckets_carry_parent_keys(self):
        named, _ = self.tables(
            {
                'combo': {
                    'after_key': {'svc': 'web', 'day': 2},
                    'buckets': [
                        {'key': {'svc': 'api', 'day': 1}, 'doc_count': 2},
                        {'key': {'svc': 'web', 'day': 2}, 'doc_count': 1},
                    ],
                },
                'by_svc': {
                    'buckets': [
                        {
                            'key': 'api',
                            'doc_count': 3,
                            'by_day': {
                                'buckets': [
                                    {'key_as_string': '2026-11-01', 'key': 1, 'doc_count': 2},
                                    {'key_as_string': '2026-11-02', 'key': 2, 'doc_count': 1},
                                ]
                            },
                        },
                        {'key': 'web', 'doc_count': 1, 'by_day': {'buckets': []}},
                    ]
                },
            }
        )
        assert named['combo']['columns'] == ['svc', 'day', 'doc_count']
        assert named['combo']['rows'] == [['api', 1, 2], ['web', 2, 1]]
        assert named['by_svc']['rows'] == [['api', 3], ['web', 1]]
        assert named['by_svc > by_day']['columns'] == ['by_svc', 'key', 'doc_count']
        assert named['by_svc > by_day']['rows'] == [
            ['api', '2026-11-01', 2],
            ['api', '2026-11-02', 1],
        ]

    def test_metric_shapes(self):
        named, notes = self.tables(
            {
                'st': {'count': 2, 'min': 1.0, 'max': 3.0, 'avg': 2.0, 'sum': 4.0},
                'ext': {'count': 2, 'std_deviation_bounds': {'upper': 5.0, 'lower': -1.0}},
                'box': {
                    'bounds': {'top_left': {'lat': 1.0, 'lon': 2.0}, 'bottom_right': {'lat': 0.5}}
                },
                'empty_avg': {'value': None},
            }
        )
        assert named['st']['columns'] == ['count', 'min', 'max', 'avg', 'sum']
        assert named['ext']['columns'] == [
            'count',
            'std_deviation_bounds.upper',
            'std_deviation_bounds.lower',
        ]
        assert named['box']['rows'] == [[1.0, 2.0, 0.5]]
        assert named['empty_avg']['rows'] == [[None]]
        assert notes == []

    def test_reserved_and_colliding_sub_aggregation_names_get_a_prefix(self):
        dsl = {
            'aggs': {
                'by_host': {
                    'terms': {'field': 'h'},
                    'aggs': {
                        'meta': {'max': {'field': 'a'}},
                        'price_as_string': {'avg': {'field': 'p'}},
                    },
                }
            }
        }
        bucket = {
            'key': 'h1',
            'key_as_string': 'H1',
            'doc_count': 5,
            'meta': {'value': 1},
            'price_as_string': {'value': 9, 'value_as_string': '9.0'},
        }
        named, notes = self.tables({'by_host': {'meta': {'team': 'x'}, 'buckets': [bucket]}}, dsl)
        assert named['by_host']['columns'] == [
            'key',
            'doc_count',
            'agg:meta',
            'agg:price_as_string',
        ]
        assert named['by_host']['rows'] == [['H1', 5, 1, '9.0']]
        assert notes == []

    def test_aggregation_meta_without_request_body_is_skipped(self):
        named, _ = self.tables(
            {
                'f': {
                    'doc_count': 2,
                    'meta': {'team': 'x'},
                    'from_as_string': 'a',
                    'm': {'value': 1},
                }
            }
        )
        assert named['f']['columns'] == ['doc_count', 'm']

    def test_sub_aggregation_named_like_a_parent_column_keeps_both(self):
        path = {'buckets': [{'key': '/a', 'doc_count': 2, 'host': {'value': 42}}]}
        named, _ = self.tables(
            {
                'host': {'buckets': [{'key': 'h1', 'doc_count': 5, 'path': path}]},
                'svc': {
                    'buckets': [
                        {
                            'key': 'api',
                            'doc_count': 3,
                            'f': {'doc_count': 1},
                            'f.doc_count': {'value': 7},
                            'top': {'hits': {'hits': []}},
                            'g': {'doc_count': 1, 'top': {'hits': {'hits': [{'_source': {}}]}}},
                        }
                    ]
                },
            }
        )
        assert named['host > path']['columns'] == ['host', 'key', 'doc_count', 'agg:host']
        assert named['host > path']['rows'] == [['h1', '/a', 2, 42]]
        assert named['svc']['columns'] == [
            'key',
            'doc_count',
            'f.doc_count',
            'agg:f.doc_count',
            'top',
            'g.doc_count',
            'g.top',
        ]

    def test_bucket_pipeline_keys_are_shown(self):
        named, notes = self.tables(
            {
                'm': {'value': 3, 'keys': ['a', 'b']},
                'svc': {
                    'buckets': [{'key': 'api', 'doc_count': 1, 'lo': {'value': 1, 'keys': ['x']}}]
                },
            }
        )
        assert named['m']['columns'] == ['value', 'keys']
        assert named['m']['rows'] == [[3, ['a', 'b']]]
        assert named['svc']['columns'] == ['key', 'doc_count', 'lo', 'lo.keys']
        assert named['svc']['rows'] == [['api', 1, 1, ['x']]]
        assert notes == []

    def test_unsupported_aggregations_get_a_note_with_their_type(self):
        dsl = {
            'size': 0,
            'aggs': {
                'm': {'matrix_stats': {'fields': ['a']}},
                'weird': {'scripted_metric': {}},
                'by_svc': {'terms': {'field': 's'}, 'aggs': {'sm': {'scripted_metric': {}}}},
            },
        }
        named, notes = self.tables(
            {
                'm': {'doc_count': 3, 'fields': [{'name': 'a', 'count': 3}]},
                'weird': {'value': [1, 2]},
                'by_svc': {'buckets': [{'key': 'api', 'doc_count': 1, 'sm': {'value': [1]}}]},
                'nonsense': 'text',
            },
            json.dumps(dsl),
        )
        assert notes == [
            'aggregation m (matrix_stats) is only partly shown; see the text result',
            'aggregation weird (scripted_metric) is not shown; see the text result',
            'aggregation by_svc > sm (scripted_metric) is not shown; see the text result',
            'aggregation nonsense (unknown) is not shown; see the text result',
        ]
        assert named['m']['rows'] == [[3]]
        assert 'weird' not in named
        assert named['by_svc']['rows'] == [['api', 1]]


class TestCaps:
    def test_cap_keeps_small_payload(self):
        payload = search_hits_payload(SEARCH_RESPONSE, '', 'logs')
        assert cap_structured_content(payload) == payload

    def test_cap_truncates_aggregation_tables(self):
        payload = search_hits_payload(SEARCH_RESPONSE, '', 'logs')
        payload['meta']['aggregations'] = [
            {'name': 'big', 'columns': ['key', 'doc_count'], 'rows': [['k', 1]] * 501}
        ]
        capped = cap_structured_content(payload)
        table = capped['meta']['aggregations'][0]
        assert len(table['rows']) == 500 and table['truncated'] is True
        assert table['row_count'] == 501
        assert 'truncated' not in capped['meta']

    def test_byte_cap_halves_the_largest_aggregation_table(self):
        payload = search_hits_payload(SEARCH_RESPONSE, '', 'logs')
        payload['meta']['aggregations'] = [
            {'name': 'small', 'columns': ['key', 'doc_count'], 'rows': [['a', 1]]},
            {'name': 'big', 'columns': ['key', 'doc_count'], 'rows': [['x' * 300_000, 1]] * 8},
        ]
        capped = cap_structured_content(payload)
        small, big = capped['meta']['aggregations']
        assert capped['rows'] == payload['rows'] and 'truncated' not in capped['meta']
        assert small == {'name': 'small', 'columns': ['key', 'doc_count'], 'rows': [['a', 1]]}
        assert len(big['rows']) == 2 and big['truncated'] is True and big['row_count'] == 8
        assert len(json.dumps(capped)) <= STRUCTURED_CONTENT_MAX_BYTES


class TestViewPayload:
    def _info(self, kind='search_hits', **extra):
        from tools.tool_annotations import read_only_annotations

        return {
            'ui_resource_uri': RESULTS_VIEW_URI,
            'ui_kind': kind,
            'annotations': read_only_annotations('t'),
            **extra,
        }

    def test_finalize_adds_tool_refreshable_and_presentation(self):
        payload = finalize_view_payload(
            ppl_rows_payload(PPL_RESPONSE, '', 'q'),
            'ppl_rows',
            'PPL',
            {'intent': 'n'},
            False,
            True,
        )
        assert payload['tool'] == 'PPL' and payload['intent'] == 'n'
        assert payload['refreshable'] is True
        assert payload['rows'] == PPL_RESPONSE['datarows']

    def test_view_structured_content_builds_from_view_data(self):
        items = [{'type': 'text', 'text': 't', 'view_data': SEARCH_RESPONSE}]
        args = SimpleNamespace(opensearch_cluster_name='c1', index='logs', query_dsl={'from': 2})
        sc = view_structured_content(
            'SearchIndexTool', self._info(ui_app_callable=True), 'Search', items, args, {}, False
        )
        assert sc['kind'] == 'search_hits' and sc['cluster'] == 'c1'
        assert sc['tool'] == 'Search' and sc['refreshable'] is True
        assert sc['meta']['index'] == 'logs' and sc['meta']['from'] == 2

    def test_ppl_view_structured_content(self):
        items = [{'type': 'text', 'text': 't', 'view_data': PPL_RESPONSE}]
        args = SimpleNamespace(opensearch_cluster_name='', query='source=x')
        sc = view_structured_content(
            'PPLQueryTool', self._info('ppl_rows'), 'P', items, args, {}, False
        )
        assert sc['kind'] == 'ppl_rows' and sc['meta']['query'] == 'source=x'


class TestDashboardsLink:
    @pytest.fixture(autouse=True)
    def single(self):
        with patch('mcp_server_opensearch.global_state.get_mode', return_value='single'):
            yield

    def test_no_link_without_env(self, monkeypatch):
        monkeypatch.delenv('OPENSEARCH_DASHBOARDS_URL', raising=False)
        assert discover_ppl_url('source=logs') is None

    def test_ppl_link(self, monkeypatch):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', 'https://osd.example.com/base/')
        url = discover_ppl_url("source=logs | where msg = 'it!s'")
        assert url.startswith('https://osd.example.com/base/app/data-explorer/discover#?_q=')
        state = unquote(url.split('_q=', 1)[1])
        assert state == (
            "(filters:!(),query:(dataset:(id:'::logs',title:'logs',type:INDEXES),"
            "language:PPL,query:'source=logs | where msg = !'it!!s!''))"
        )

    def test_backticks_stripped_from_source(self, monkeypatch):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', 'http://127.0.0.1:5601')
        state = unquote(discover_ppl_url('source=`logs-*` | head 5').split('_q=', 1)[1])
        assert "dataset:(id:'::logs-*',title:'logs-*',type:INDEXES)" in state
        assert "query:'source=`logs-*` | head 5'" in state
        assert discover_ppl_url('source=`` | head 5') is None

    def test_no_link_without_source_or_in_multi_mode(self, monkeypatch):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', 'http://127.0.0.1:5601')
        assert discover_ppl_url('describe logs') is None
        with patch('mcp_server_opensearch.global_state.get_mode', return_value='multi'):
            assert discover_ppl_url('source=logs') is None

    @pytest.mark.parametrize(
        'value',
        [
            'osd.example.com',
            'javascript:alert(1)',
            'file:///x',
            'https://user:pass@osd.example.com',
            'https://user@osd.example.com',
            'https://osd.example.com/?tenant=x',
            'https://osd.example.com/#/home',
            'https://osd.example.com/;p',
            'https://',
            'http://127.0.0.1:5601/?',
            'http://127.0.0.1:5601/#',
            'http://127.0.0.1:5601?',
            'http://127.0.0.1:99999',
            'http://127.0.0.1:0',
            'http://127.0.0.1:',
            'http://127.0.0.1:abc',
            'http://exa mple.com',
            'http://example.com/a b',
            'http://127.0.0.1:5601/"><script>',
            "http://127.0.0.1:5601/it's",
            'http://127.0.0.1:5601/<x>',
            'http://ex\tample.com',
            'http://-bad-.example.com',
        ],
    )
    def test_malformed_url_rejected(self, monkeypatch, value):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', value)
        with pytest.raises(ValueError, match='OPENSEARCH_DASHBOARDS_URL'):
            dashboards_base_url()

    @pytest.mark.parametrize(
        'value,expected',
        [
            ('https://osd.example.com:5601/osd/', 'https://osd.example.com:5601/osd'),
            ('http://127.0.0.1:5601', 'http://127.0.0.1:5601'),
            ('http://[::1]:5601/', 'http://[::1]:5601'),
            ('http://osd_dashboards:5601', 'http://osd_dashboards:5601'),
            ('HTTPS://OSD.example.com/a%20b/', 'https://OSD.example.com/a%20b'),
        ],
    )
    def test_valid_url_with_port_and_path(self, monkeypatch, value, expected):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', value)
        assert dashboards_base_url() == expected

    def test_link_built_on_a_path_prefix(self, monkeypatch):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', 'http://[::1]:5601/osd/')
        assert discover_ppl_url('source=logs').startswith(
            'http://[::1]:5601/osd/app/data-explorer/discover#?_q=('
        )


class TestBindings:
    def test_registry_bindings(self):
        from tools.tools import TOOL_REGISTRY

        bound = {
            k: (v['ui_resource_uri'], v['ui_kind'])
            for k, v in TOOL_REGISTRY.items()
            if v.get('ui_resource_uri') == RESULTS_VIEW_URI
        }
        assert bound == {
            'SearchIndexTool': (RESULTS_VIEW_URI, 'search_hits'),
            'PPLQueryTool': (RESULTS_VIEW_URI, 'ppl_rows'),
        }

    def test_both_tools_are_app_callable(self):
        from tools.tools import TOOL_REGISTRY

        for key in ('SearchIndexTool', 'PPLQueryTool'):
            assert tool_ui_meta(key, TOOL_REGISTRY[key]) == {
                'resourceUri': RESULTS_VIEW_URI,
                'visibility': ['model', 'app'],
            }

    def test_presentation_args(self):
        from tools.tools import TOOL_REGISTRY
        from tools.ui_resources import takes_presentation_args, takes_suggestions

        for key in ('SearchIndexTool', 'PPLQueryTool'):
            assert takes_presentation_args(TOOL_REGISTRY[key])
            assert takes_suggestions(TOOL_REGISTRY[key])

    def test_resource_meta_grants_clipboard(self):
        assert resource_meta(RESULTS_VIEW_URI) == {
            'ui': {'prefersBorder': True, 'permissions': {'clipboardWrite': {}}}
        }


class TestToolsExposeViewData:
    """Tools attach the raw response for the handler; the text is unchanged with the flag on or off."""

    def setup_method(self):
        self.mock_client = Mock()
        self.mock_client.search = AsyncMock(return_value=SEARCH_RESPONSE)
        self.mock_client.transport.perform_request = AsyncMock(return_value=PPL_RESPONSE)
        self.mock_client.info = AsyncMock(return_value={'version': {'number': '2.19.0'}})
        self.patcher = patch('opensearch.client.initialize_client', return_value=self.mock_client)
        self.patcher.start()
        import sys

        for module in ['tools.tools', 'opensearch.helper']:
            sys.modules.pop(module, None)
        import tools.tools as t

        self.t = t

    def teardown_method(self):
        self.patcher.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('flag', ['true', 'false'])
    @pytest.mark.parametrize('fmt', ['json', 'csv'])
    async def test_search(self, monkeypatch, flag, fmt):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', flag)
        args = self.t.SearchIndexArgs(
            index='logs', query_dsl={'match_all': {}}, opensearch_cluster_name='', format=fmt
        )
        result = await self.t.search_index_tool(args)
        assert result[0]['view_data'] == SEARCH_RESPONSE
        assert result[0]['text'].startswith(f'Search results from logs ({fmt.upper()} format)')
        assert set(result[0]) == {'type', 'text', 'view_data'}

    @pytest.mark.asyncio
    async def test_ppl(self):
        args = self.t.PplQueryArgs(opensearch_cluster_name='', query='source=x')
        result = await self.t.ppl_query_tool(args)
        assert result[0]['view_data'] == PPL_RESPONSE
        assert result[0]['text'].startswith('PPL query results:')

    @pytest.mark.asyncio
    async def test_search_error_has_no_view_data(self):
        self.mock_client.search.side_effect = Exception('boom')
        args = self.t.SearchIndexArgs(
            index='logs', query_dsl={'match_all': {}}, opensearch_cluster_name=''
        )
        result = await self.t.search_index_tool(args)
        assert result[0].get('is_error') is True
        assert 'view_data' not in result[0]

    def test_tools_module_does_not_read_the_flag(self):
        source = resources.files('tools').joinpath('tools.py').read_text(encoding='utf-8')
        assert 'apps_enabled' not in source
