# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

import os
import pytest


TEST_VIEW_URI = 'ui://opensearch/test-rows'


def _test_rows_builder(raw, args):
    from tools.ui_resources import _exact_rows, _structured

    if not isinstance(raw, dict) or not isinstance(raw.get('rows'), list):
        return None
    rows, exact = _exact_rows(raw['columns'], raw['rows'])
    meta = {'integer_strings': exact} if exact else {}
    cluster = getattr(args, 'opensearch_cluster_name', '') or ''
    return _structured('test_rows', cluster, raw['columns'], rows, meta)


@pytest.fixture
def rows_view(monkeypatch):
    """Register a test-only MCP Apps view, kind test_rows, that takes intent and suggestions.

    The framework ships no views of its own; this stands in for one so its tests do not depend
    on a particular view.
    """
    from tools import ui_resources

    monkeypatch.setitem(
        ui_resources.UI_RESOURCES,
        TEST_VIEW_URI,
        {
            'name': 'opensearch-test-rows',
            'title': 'OpenSearch test rows',
            'description': 'Test view.',
            'scripts': ['common.js', 'table.js'],
            'clipboard': True,
        },
    )
    monkeypatch.setitem(ui_resources.VIEW_BUILDERS, 'test_rows', _test_rows_builder)
    monkeypatch.setitem(ui_resources.VIEW_NOTES, TEST_VIEW_URI, 'The user also sees a table.')
    monkeypatch.setattr(
        ui_resources, 'PRESENTATION_KINDS', ui_resources.PRESENTATION_KINDS | {'test_rows'}
    )
    ui_resources.load_ui_html.cache_clear()
    yield TEST_VIEW_URI
    ui_resources.load_ui_html.cache_clear()


def pytest_addoption(parser):
    parser.addoption(
        '--run-evals',
        action='store_true',
        default=False,
        help='Run LLM eval tests that call the Anthropic API (requires ANTHROPIC_API_KEY)',
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--run-evals'):
        skip = pytest.mark.skip(
            reason='LLM eval tests are skipped by default; pass --run-evals to run them'
        )
        for item in items:
            if item.get_closest_marker('eval'):
                item.add_marker(skip)
    elif not os.environ.get('ANTHROPIC_API_KEY'):
        skip = pytest.mark.skip(reason='ANTHROPIC_API_KEY environment variable is not set')
        for item in items:
            if item.get_closest_marker('eval'):
                item.add_marker(skip)
