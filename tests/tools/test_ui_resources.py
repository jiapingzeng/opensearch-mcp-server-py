# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import pytest
import re
from importlib import resources
from tools.tool_annotations import read_only_annotations, write_annotations
from tools.ui_resources import (
    MAX_SAFE_INTEGER,
    STRUCTURED_CONTENT_MAX_BYTES,
    STRUCTURED_CONTENT_MAX_COLUMNS,
    STRUCTURED_CONTENT_MAX_ROWS,
    UI_RESOURCES,
    _exact_rows,
    apps_enabled,
    bound_resource_uris,
    cap_structured_content,
    finalize_view_payload,
    load_ui_html,
    resource_meta,
    split_presentation_args,
    takes_presentation_args,
    takes_suggestions,
    tool_ui_meta,
    view_description,
    view_input_schema,
    view_structured_content,
)
from types import SimpleNamespace
from unittest.mock import Mock, patch


# Shared view components: every view loads common.js, then the components it uses.
COMPONENTS = {'common.js', 'table.js', 'charts.js', 'tree.js'}
# Registered by the rows_view fixture in tests/conftest.py.
TEST_VIEW_URI = 'ui://opensearch/test-rows'


def _rows(n, width=1, value='x'):
    return [[value] * width for _ in range(n)]


def _payload(rows, columns=None, **extra):
    return {
        'kind': 'test_rows',
        'version': 1,
        'columns': columns or ['a'],
        'rows': rows,
        **extra,
    }


class TestFlag:
    @pytest.mark.parametrize(
        'value,expected', [('true', True), ('TRUE', True), ('false', False), ('', False)]
    )
    def test_apps_enabled(self, monkeypatch, value, expected):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', value)
        assert apps_enabled() is expected

    def test_apps_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        assert apps_enabled() is False


class TestExactIntegers:
    def test_unsafe_integers_become_strings_with_their_paths(self):
        big = MAX_SAFE_INTEGER + 2
        rows, paths = _exact_rows(
            ['a', 'b', 'c'],
            [[big, {'id': -big, 'n': 1}, True], [1, {'id': 2}, [big]], 'not a row'],
        )
        assert rows == [
            [str(big), {'id': str(-big), 'n': 1}, True],
            [1, {'id': 2}, [str(big)]],
            'not a row',
        ]
        assert paths == ['a', 'b.id', 'c']

    def test_safe_integers_and_extra_cells_are_unchanged(self):
        rows = [[MAX_SAFE_INTEGER, -MAX_SAFE_INTEGER, 1.5e300, 'extra']]
        assert _exact_rows(['a', 'b', 'c'], rows) == (rows, [])


class TestCaps:
    def test_cap_keeps_small_payload(self):
        payload = _payload([['x'], ['y']], meta={'k': 1})
        assert cap_structured_content(payload) == payload

    def test_cap_truncates_rows_and_columns(self):
        columns = [f'c{i}' for i in range(120)]
        rows = [list(range(120)) for _ in range(600)]
        payload = _payload(rows, columns, meta={'column_types': ['int'] * 120})
        capped = cap_structured_content(payload)
        assert len(capped['rows']) == STRUCTURED_CONTENT_MAX_ROWS
        assert len(capped['columns']) == STRUCTURED_CONTENT_MAX_COLUMNS
        assert all(len(r) == STRUCTURED_CONTENT_MAX_COLUMNS for r in capped['rows'])
        assert capped['meta'] == {
            'column_types': ['int'] * 100,
            'truncated': True,
            'row_count': 600,
            'column_count': 120,
        }
        assert len(payload['rows']) == 600  # input not mutated

    def test_byte_cap_counts_utf8_bytes_of_raw_json(self):
        # 5 x 60,000 CJK characters: 900 KB as UTF-8, 1.8 MB if counted with \u escapes.
        payload = _payload(_rows(5, value='\u4e2d' * 60_000))
        capped = cap_structured_content(payload)
        assert len(capped['rows']) == 5 and 'truncated' not in capped.get('meta', {})
        wire = json.dumps(capped, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        assert 900_000 < len(wire) <= STRUCTURED_CONTENT_MAX_BYTES
        over = _rows(5, value='\u4e2d' * 120_000)  # 1.8 MB as UTF-8
        capped = cap_structured_content({**payload, 'rows': over})
        assert len(capped['rows']) == 2 and capped['meta']['row_count'] == 5

    def test_byte_cap_survives_lone_surrogates(self):
        assert cap_structured_content(_payload([['\ud800x']]))['rows'] == [['\ud800x']]

    def test_byte_cap_halves_rows_until_it_fits(self):
        capped = cap_structured_content(_payload(_rows(10, value='x' * 200_000)))
        assert len(capped['rows']) == 5
        assert capped['meta'] == {'truncated': True, 'row_count': 10}
        assert len(json.dumps(capped)) <= STRUCTURED_CONTENT_MAX_BYTES

    def test_cap_names_only_the_dimension_that_was_cut(self):
        columns = [f'c{i}' for i in range(STRUCTURED_CONTENT_MAX_COLUMNS + 5)]
        capped = cap_structured_content(_payload([list(range(len(columns)))] * 3, columns))
        assert capped['meta'] == {
            'truncated': True,
            'column_count': STRUCTURED_CONTENT_MAX_COLUMNS + 5,
        }
        assert len(capped['rows']) == 3

    def test_byte_cap_can_reach_zero_rows(self):
        capped = cap_structured_content(_payload([['x' * (STRUCTURED_CONTENT_MAX_BYTES + 1)]]))
        assert capped['rows'] == []
        assert capped['meta']['truncated'] is True and capped['meta']['row_count'] == 1

    def test_too_large_only_when_zero_rows_still_exceed(self):
        payload = _payload(
            [['small']],
            meta={'index': 'i' * (STRUCTURED_CONTENT_MAX_BYTES + 1)},
            tool='SearchIndexTool',
            refreshable=True,
            intent='why',
        )
        marker = cap_structured_content(payload)
        assert marker['omitted'] == 'too_large'
        assert marker['bytes'] > STRUCTURED_CONTENT_MAX_BYTES
        assert {k: marker[k] for k in ('tool', 'refreshable', 'intent')} == {
            'tool': 'SearchIndexTool',
            'refreshable': True,
            'intent': 'why',
        }
        assert 'rows' not in marker

    def test_too_large_payload_without_rows(self):
        payload = {'kind': 'tree', 'version': 1, 'tree': 'x' * (STRUCTURED_CONTENT_MAX_BYTES + 1)}
        assert cap_structured_content(payload)['omitted'] == 'too_large'

    def test_cap_truncates_extra_tables(self):
        tables = [{'name': 'big', 'columns': ['key', 'doc_count'], 'rows': [['k', 1]] * 501}]
        capped = cap_structured_content(_payload([['x']], meta={'aggregations': tables}))
        table = capped['meta']['aggregations'][0]
        assert len(table['rows']) == 500 and table['truncated'] is True
        assert table['row_count'] == 501
        assert 'truncated' not in capped['meta']

    def test_cap_reports_only_columns_when_only_columns_are_cut(self):
        columns = [f'c{i}' for i in range(STRUCTURED_CONTENT_MAX_COLUMNS + 1)]
        tables = [{'name': 'wide', 'columns': columns, 'rows': [list(range(len(columns)))] * 3}]
        table = cap_structured_content(_payload([['x']], meta={'aggregations': tables}))['meta'][
            'aggregations'
        ][0]
        assert table['truncated'] is True and 'row_count' not in table
        assert table['column_count'] == STRUCTURED_CONTENT_MAX_COLUMNS + 1
        assert len(table['columns']) == STRUCTURED_CONTENT_MAX_COLUMNS and len(table['rows']) == 3

    def test_byte_cap_halves_the_largest_table(self):
        tables = [
            {'name': 'small', 'columns': ['key', 'doc_count'], 'rows': [['a', 1]]},
            {'name': 'big', 'columns': ['key', 'doc_count'], 'rows': [['x' * 300_000, 1]] * 8},
        ]
        payload = _payload([['x'], ['y']], meta={'aggregations': tables})
        capped = cap_structured_content(payload)
        small, big = capped['meta']['aggregations']
        assert 'omitted' not in capped
        assert capped['rows'] == payload['rows'] and 'truncated' not in capped['meta']
        assert small == {'name': 'small', 'columns': ['key', 'doc_count'], 'rows': [['a', 1]]}
        assert len(big['rows']) == 2 and big['truncated'] is True and big['row_count'] == 8
        assert len(json.dumps(capped)) <= STRUCTURED_CONTENT_MAX_BYTES

    def test_byte_cap_halves_main_and_extra_tables_by_size(self):
        tables = [{'name': 'g', 'columns': ['k'], 'rows': [['g' * 200_000]] * 4}]
        payload = _payload([['h' * 200_000]] * 4, meta={'aggregations': tables})
        capped = cap_structured_content(payload)
        assert len(capped['rows']) + len(capped['meta']['aggregations'][0]['rows']) <= 5
        assert capped['rows'] and capped['meta']['aggregations'][0]['rows']
        assert capped['meta']['truncated'] is True
        assert len(json.dumps(capped)) <= STRUCTURED_CONTENT_MAX_BYTES


def _info(kind='test_rows', **extra):
    return {
        'ui_resource_uri': TEST_VIEW_URI,
        'ui_kind': kind,
        'annotations': read_only_annotations('t'),
        'description': 'Lists rows',
        **extra,
    }


class TestViewPayload:
    def test_finalize_adds_tool_refreshable_and_presentation(self):
        payload = finalize_view_payload(
            _payload([[1]]), 'test_rows', 'Rows', {'intent': 'n'}, False, True
        )
        assert payload['tool'] == 'Rows' and payload['intent'] == 'n'
        assert payload['refreshable'] is True
        assert payload['rows'] == [[1]]

    @pytest.mark.parametrize(
        'structured,is_error,reason',
        [
            (None, False, 'unsupported_format'),
            (None, True, 'error'),
            ({'rows': []}, True, 'error'),
        ],
    )
    def test_finalize_markers(self, structured, is_error, reason):
        payload = finalize_view_payload(structured, 'test_rows', 'Rows', {}, is_error)
        assert payload == {'kind': 'test_rows', 'version': 1, 'omitted': reason, 'tool': 'Rows'}

    def test_view_structured_content_builds_from_view_data(self, rows_view):
        big = MAX_SAFE_INTEGER + 1
        items = [{'type': 'text', 'text': 't', 'view_data': {'columns': ['n'], 'rows': [[big]]}}]
        args = SimpleNamespace(opensearch_cluster_name='c1')
        sc = view_structured_content(
            'RowsTool', _info(ui_app_callable=True), 'Rows', items, args, {}, False
        )
        assert sc == {
            'kind': 'test_rows',
            'version': 1,
            'cluster': 'c1',
            'columns': ['n'],
            'rows': [[str(big)]],
            'meta': {'integer_strings': ['n']},
            'tool': 'Rows',
            'refreshable': True,
        }

    def test_view_structured_content_without_view_data(self, rows_view):
        sc = view_structured_content(
            'X', _info(), 'X', [{'type': 'text', 'text': 't'}], None, {}, False
        )
        assert sc['omitted'] == 'unsupported_format' and 'refreshable' not in sc

    def test_view_structured_content_builder_failure(self, rows_view):
        items = [{'type': 'text', 'text': 't', 'view_data': {'rows': []}}]
        broken = Mock(side_effect=TypeError('bad'))
        with patch.dict('tools.ui_resources.VIEW_BUILDERS', {'test_rows': broken}):
            sc = view_structured_content('X', _info(), 'X', items, None, {'intent': 'i'}, False)
        assert sc['omitted'] == 'unsupported_format' and sc['intent'] == 'i'

    def test_view_structured_content_finalize_failure(self, rows_view):
        with patch('tools.ui_resources.finalize_view_payload', side_effect=RuntimeError('boom')):
            sc = view_structured_content('X', _info(), 'X', [], None, {}, False)
        assert sc == {
            'kind': 'test_rows',
            'version': 1,
            'omitted': 'unsupported_format',
            'tool': 'X',
        }


class TestPresentationArgs:
    def test_split(self):
        args, presentation = split_presentation_args(
            {'index': 'i', 'intent': 'n', 'suggestions': ['a', 'b']}
        )
        assert args == {'index': 'i'}
        assert presentation == {'intent': 'n', 'suggestions': ['a', 'b']}
        assert split_presentation_args({'index': 'i', 'suggestions': []}) == ({'index': 'i'}, {})
        assert split_presentation_args({'intent': '  '}) == ({}, {})

    def test_suggestions_left_alone_when_not_allowed(self):
        assert split_presentation_args({'intent': 'n', 'suggestions': ['a']}, False) == (
            {'suggestions': ['a']},
            {'intent': 'n'},
        )

    @pytest.mark.parametrize(
        'args',
        [
            {'intent': 1},
            {'intent': 'x' * 2001},
            {'suggestions': 'a'},
            {'suggestions': ['a', 'b', 'c', 'd']},
            {'suggestions': ['']},
            {'suggestions': ['x' * 121]},
            {'intent': 'rtl\u202eoverride'},
            {'intent': 'nul\x00'},
            {'intent': 'esc\x1b[31m'},
            {'suggestions': ['soft\u00adhyphen']},
            {'suggestions': ['tab\there']},
            {'suggestions': ['bom\ufeff']},
            {'intent': 'lrm\u200e'},
            {'intent': 'rlm\u200f'},
            {'intent': 'isolate\u2066x\u2069'},
            {'intent': 'embed\u202ax\u202c'},
            {'intent': 'zero\u200bwidth'},
            {'intent': 'word\u2060joiner'},
            {'intent': 'arabic letter mark\u061c'},
            {'intent': 'smuggled tags \U000e0041\U000e0042'},
            {'intent': 'tags without a flag \U000e0067\U000e0062\U000e007f'},
            {'suggestions': ['zero\u200bwidth']},
            {
                'intent': '\U0001f3f4'
                + ''.join(chr(0xE0000 + ord(c)) for c in 'a' * 43)
                + '\U000e007f'
            },
            {'intent': 'short flag \U0001f3f4\U000e0067\U000e0062\U000e007f'},
            {
                'intent': 'fake flags \U0001f3f4\U000e0069\U000e0067\U000e006e\U000e006f\U000e0072'
                '\U000e0065\U000e007f\U0001f3f4\U000e0064\U000e0065\U000e006c\U000e0065\U000e0074'
                '\U000e0065\U000e007f'
            },
            {'suggestions': ['fake flag \U0001f3f4' + '\U000e0061' * 6 + '\U000e007f']},
            {'intent': 'khmer inherent vowels a\u17b4b\u17b5c'},
            {'intent': 'mongolian selectors a\u180bb\u180cc\u180dd\u180fe'},
            {'intent': 'unassigned format a\u2065b'},
            {'intent': 'unassigned specials a\ufff0b\ufff8c'},
            {'intent': 'invisible operator a\u2061b'},
            {'intent': 'shorthand format a\U0001bca0b'},
            {'intent': 'musical format a\U0001d173b'},
            {'suggestions': ['unassigned tags ab\U000e0080\U000e00ff']},
            {'suggestions': ['unassigned ignorables ab\U000e01f0\U000e0fff']},
            {'intent': 'joiner between box drawing \u2500\u200d\u2500'},
            {'intent': 'selectors on box drawing \u2500\ufe0e\u2500\ufe0f'},
            {'intent': 'de\u200dlete'},
            {'intent': 'trailing joiner \U0001f468\u200d'},
            {'intent': 'joiner run \U0001f468\u200d\u200d\U0001f469'},
            {'intent': 'joiner then letter \U0001f468\u200dx'},
            {'intent': 'selector after letter x\ufe0f'},
            {'intent': 'selector before keycap after letter x\ufe0f\u20e3'},
            {'intent': 'keycap selector without keycap 1\ufe0f'},
            {'intent': 'text selector in keycap 1\ufe0e\u20e3'},
            {'intent': 'selectors \u2764\ufe0f\ufe0f'},
            {'intent': 'vs1 \u2764\ufe00'},
            {'intent': 'supplement x\U000e0100\U000e01ef'},
            {'intent': 'grapheme joiner a\u034fb'},
            {'intent': 'fillers \u115f\u1160'},
            {'intent': 'hangul filler a\u3164b'},
            {'intent': 'halfwidth filler a\uffa0b'},
            {'intent': 'zwnj a\u200cb'},
            {'intent': 'zwj a\u200db'},
            {'intent': 'virama joiner before Latin \u0915\u094d\u200dx'},
            {'intent': 'virama non-joiner before Latin \u0915\u094d\u200cx'},
            {'intent': 'virama joiner before another script \u0915\u094d\u200d\u0995'},
            {'intent': 'virama joiner at end \u0915\u094d\u200d'},
            {'intent': 'virama joiner run \u0915\u094d\u200d\u200d\u0937'},
            {'intent': 'joiner before virama \u0915\u200d\u094d\u0937'},
        ],
    )
    def test_invalid_and_invisible_text_rejected(self, args):
        with pytest.raises(ValueError):
            split_presentation_args(args)

    def test_intent_allows_newlines_and_tabs(self):
        assert split_presentation_args({'intent': 'a\nb\tc'}) == ({}, {'intent': 'a\nb\tc'})

    @pytest.mark.parametrize(
        'text',
        [
            'team \U0001f468\u200d\U0001f469\u200d\U0001f467',
            'heart \u2764\ufe0f and text style \u2764\ufe0e',
            'flag \U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f',
            'flag \U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f',
            'flag \U0001f3f4\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f',
            'pirate \U0001f3f4\u200d\u2620\ufe0f',
            'rainbow \U0001f3f3\ufe0f\u200d\U0001f308',
            'skin tone \U0001f44d\U0001f3fd',
            'skin tone family \U0001f469\U0001f3fb\u200d\u2764\ufe0f\u200d\U0001f468\U0001f3fc',
            'health worker \U0001f9d1\U0001f3fe\u200d\u2695\ufe0f',
            '\u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd',
            'keycaps 1\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3 and bare 2\u20e3',
            'Devanagari half form \u0915\u094d\u200d\u0937',
            'Devanagari explicit virama \u0915\u094d\u200c\u0937',
            'Malayalam chillu \u0d28\u0d4d\u200d\u0d31',
            'Bengali ya-phala \u09b0\u09cd\u200d\u09af',
            'Brahmi conjunct \U00011013\U00011046\u200d\U00011030',
            'emoji-style punctuation and arrows \u203c\ufe0f \u2194\ufe0f \u3030\ufe0f',
        ],
    )
    def test_emoji_and_scripts_accepted(self, text):
        assert split_presentation_args({'intent': text, 'suggestions': [text]}) == (
            {},
            {'intent': text, 'suggestions': [text]},
        )

    def test_view_input_schema(self):
        schema = {'type': 'object', 'properties': {'q': {'type': 'string'}}}
        extended = view_input_schema(schema)
        assert set(extended['properties']) == {'q', 'intent', 'suggestions'}
        assert 'Why this query' in extended['properties']['intent']['description']
        assert 'next steps' in extended['properties']['suggestions']['description']
        assert set(schema['properties']) == {'q'}
        assert set(view_input_schema(schema, False)['properties']) == {'q', 'intent'}

    def test_presentation_kinds(self, rows_view, monkeypatch):
        from tools import ui_resources

        assert takes_presentation_args(_info()) and takes_suggestions(_info())
        assert not takes_presentation_args({'ui_kind': 'test_rows'})
        monkeypatch.setattr(ui_resources, 'PRESENTATION_KINDS', frozenset())
        monkeypatch.setattr(ui_resources, 'INTENT_ONLY_KINDS', frozenset({'test_rows'}))
        assert takes_presentation_args(_info()) and not takes_suggestions(_info())


class TestToolVisibility:
    def test_view_bound_read_tool_is_app_visible_only_when_app_callable(self, rows_view):
        assert tool_ui_meta('RowsTool', _info(ui_app_callable=True)) == {
            'resourceUri': rows_view,
            'visibility': ['model', 'app'],
        }
        assert tool_ui_meta('RowsTool', _info()) == {
            'resourceUri': rows_view,
            'visibility': ['model'],
        }

    def test_write_unbound_and_generic_tools_stay_model_only(self, rows_view):
        write = _info(
            ui_app_callable=True,
            annotations=write_annotations('w', destructive=False, idempotent=False),
        )
        assert tool_ui_meta('W', write)['visibility'] == ['model']
        assert tool_ui_meta('GenericOpenSearchApiTool', _info(ui_app_callable=True)) == {
            'resourceUri': rows_view,
            'visibility': ['model'],
        }
        assert tool_ui_meta('Plain', {'ui_app_callable': True}) == {'visibility': ['model']}
        unknown = _info(ui_resource_uri='ui://unknown/view', ui_app_callable=True)
        assert tool_ui_meta('U', unknown) == {'visibility': ['model']}
        assert tool_ui_meta('K', _info(kind='no_builder', ui_app_callable=True)) == {
            'visibility': ['model']
        }

    def test_registry_binds_no_views_yet(self):
        from tools.tools import TOOL_REGISTRY

        assert not any(v.get('ui_resource_uri') for v in TOOL_REGISTRY.values())


class TestDescriptions:
    def test_note_only_for_known_clients(self, rows_view):
        assert view_description(_info(), True) == 'Lists rows. The user also sees a table.'
        assert view_description(_info(), False) == 'Lists rows'

    def test_customized_or_unbound_descriptions_unchanged(self, rows_view):
        assert view_description(_info(description_customized=True), True) == 'Lists rows'
        assert view_description({'description': 'd'}, True) == 'd'

    @pytest.mark.parametrize(
        'base,expected',
        [
            ('Lists rows.', 'Lists rows. The user also sees a table.'),
            ('Lists rows:  ', 'Lists rows: The user also sees a table.'),
            ('Why?', 'Why? The user also sees a table.'),
        ],
    )
    def test_note_punctuation(self, rows_view, base, expected):
        assert view_description(_info(description=base), True) == expected


class TestRegistry:
    SINKS = (
        r'innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\s*\(|new\s+Function\s*\('
        r'|setTimeout\s*\(\s*[\'"]|setInterval\s*\(\s*[\'"]'
    )

    def _check_self_contained(self, html):
        assert html.startswith('<!DOCTYPE html>')
        assert '{{' not in html
        assert 'ui/initialize' in html and 'startView(' in html
        assert '<script src' not in html and '<link' not in html
        assert '@import' not in html and 'url(' not in html
        assert 'fetch(' not in html and 'XMLHttpRequest' not in html
        assert 'WebSocket' not in html and 'EventSource' not in html
        urls = re.findall(r'https?://[^\s\'"]*', html)
        assert urls == ['http://www.w3.org/2000/svg']  # SVG namespace, not a load
        assert html.count('</script>') == 1  # no script text can close the inline script early

    @pytest.mark.parametrize('uri', sorted(UI_RESOURCES))
    def test_view_assembles_and_is_self_contained(self, uri):
        html = load_ui_html(uri)
        self._check_self_contained(html)
        assert html.count('startView(') == 2  # definition and one call

    def test_runtime_assembles_and_is_self_contained(self, rows_view):
        html = load_ui_html(rows_view)
        self._check_self_contained(html)
        assert '<title>OpenSearch test rows</title>' in html
        assert 'function buildDataSection(' in html

    @pytest.mark.parametrize(
        'name',
        sorted(
            p.name
            for p in resources.files('tools.ui').iterdir()
            if p.name.endswith(('.html', '.js', '.css'))
        ),
    )
    def test_view_files_have_no_html_injection_sinks(self, name):
        text = resources.files('tools.ui').joinpath(name).read_text(encoding='utf-8')
        sinks = re.findall(self.SINKS, text)
        assert sinks == [], f'{name} uses {sinks}; build DOM nodes and set textContent instead'

    def test_every_ui_file_is_a_component_or_used_by_a_view(self):
        files = {
            p.name
            for p in resources.files('tools.ui').iterdir()
            if p.name.endswith(('.html', '.js', '.css'))
        }
        used = {'shell.html', 'common.css', *COMPONENTS}
        for spec in UI_RESOURCES.values():
            used.update(spec['scripts'])
        assert files == used

    def test_every_view_loads_common_first(self):
        for spec in UI_RESOURCES.values():
            assert spec['scripts'][0] == 'common.js'

    def test_resource_meta(self, rows_view, monkeypatch):
        clip = {'ui': {'prefersBorder': True, 'permissions': {'clipboardWrite': {}}}}
        assert resource_meta(rows_view) == clip
        monkeypatch.setitem(UI_RESOURCES[rows_view], 'clipboard', False)
        assert resource_meta(rows_view) == {'ui': {'prefersBorder': True}}

    def test_bound_resource_uris_only_for_enabled_tools(self, rows_view):
        tools = {
            'A': {'ui_resource_uri': rows_view},
            'B': {'ui_resource_uri': rows_view},
            'C': {},
            'D': {'ui_resource_uri': 'ui://unknown/view'},
        }
        assert bound_resource_uris(tools) == [rows_view]
        assert bound_resource_uris({'C': {}}) == []
