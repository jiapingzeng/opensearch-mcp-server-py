# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Task-oriented (ui_present) tool support, through a test-only present tool on the test view."""

import pytest
from mcp.client.client import Client
from mcp.client.extension import advertise
from mcp.server import Server
from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID
from mcp_server_opensearch.mcp_handlers import build_handlers, configure_apps
from tools.present_tools import resolve_present_tools
from tools.tool_annotations import read_only_annotations
from tools.tool_params import baseToolArgs
from unittest.mock import patch


UI_CLIENT = [advertise(EXTENSION_ID, {'mimeTypes': [APP_MIME_TYPE]})]
DEPENDENCIES = ['GetShardsTool', 'ListIndexTool', 'SearchIndexTool']


async def _summary(args):
    return [{'type': 'text', 'text': 'summary', 'view_data': {'columns': ['a'], 'rows': [[1]]}}]


def _present_tool(view_uri):
    return {
        'display_name': 'SummaryTool',
        'ui_resource_uri': view_uri,
        'ui_kind': 'test_rows',
        'ui_app_callable': True,
        'ui_present': {
            'requires': ['GetShardsTool', 'ListIndexTool'],
            'instruction': 'When the user asks for a summary, call {name}.',
        },
        'description': 'Shows a summary.',
        'input_schema': baseToolArgs.model_json_schema(),
        'function': _summary,
        'args_model': baseToolArgs,
        'http_methods': 'GET',
        'annotations': read_only_annotations('Summary'),
    }


@pytest.fixture
def enabled(rows_view):
    """Enabled tools as get_tools returns them: single mode keys by display name."""
    from tools.tools import TOOL_REGISTRY

    def build(drop=(), renames=None, multi=False):
        out = {}
        for key in [*DEPENDENCIES, 'SummaryTool']:
            if key in drop:
                continue
            info = dict(_present_tool(rows_view) if key == 'SummaryTool' else TOOL_REGISTRY[key])
            info['display_name'] = (renames or {}).get(key, key)
            info['category'] = 'core_tools'
            out[key if multi else info['display_name']] = info
        return out

    return build


@pytest.fixture(autouse=True)
def single_mode(monkeypatch):
    from mcp_server_opensearch import global_state

    monkeypatch.setattr(global_state, '_current_mode', 'single')
    with (
        patch('opensearch.client.is_serverless_connection', return_value=False),
        patch('tools.tool_params.get_mode', return_value='single'),
    ):
        yield


def _server(tools):
    server = Server('opensearch-mcp-server', **build_handlers(tools))
    configure_apps(server, tools)
    return server


async def _list(tools, ui=True):
    async with Client(_server(tools), extensions=UI_CLIENT if ui else None) as c:
        listed = {t.name: t for t in (await c.list_tools()).tools}
        try:
            uris = [str(r.uri) for r in (await c.list_resources()).resources]
        except Exception:
            uris = None
    return listed, uris


class TestResolve:
    def test_dependencies_match_by_function_under_any_name(self, enabled):
        tools = enabled(renames={'ListIndexTool': 'Index_List'})
        plan = resolve_present_tools(tools)['SummaryTool']
        assert plan['listed'] is True and plan['missing'] == []
        assert plan['names'] == {'GetShardsTool': 'GetShardsTool', 'ListIndexTool': 'Index_List'}
        multi = resolve_present_tools(enabled(multi=True, drop=['ListIndexTool']))
        assert multi['SummaryTool']['listed'] is False
        assert multi['SummaryTool']['missing'] == ['ListIndexTool']


class TestListing:
    @pytest.mark.asyncio
    async def test_flag_off_the_tool_does_not_exist(self, monkeypatch, enabled):
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        listed, uris = await _list(enabled())
        assert 'SummaryTool' not in listed and uris is None
        async with Client(_server(enabled()), extensions=UI_CLIENT) as c:
            r = await c.call_tool('SummaryTool', {})
        assert r.is_error and r.content[0].text == 'Unknown or disabled tool: SummaryTool'

    def test_enabled_tools_log_lists_only_served_tools(self, monkeypatch, caplog, enabled):
        caplog.set_level('INFO')
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        build_handlers(enabled())
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        build_handlers(enabled(drop=['ListIndexTool']))
        build_handlers(enabled())
        logged = [
            r.getMessage() for r in caplog.records if r.getMessage().startswith('Enabled tools:')
        ]
        assert ['SummaryTool' in line for line in logged] == [False, False, True]
        assert any(
            r.getMessage() == 'SummaryTool is not listed: it needs ListIndexTool'
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_ui_client_lists_and_calls_the_present_tool(self, monkeypatch, enabled):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        listed, uris = await _list(enabled())
        meta = listed['SummaryTool'].meta
        assert meta['ui'] == {
            'resourceUri': 'ui://opensearch/test-rows',
            'visibility': ['model', 'app'],
        }
        assert uris == ['ui://opensearch/results', 'ui://opensearch/test-rows']
        async with Client(_server(enabled()), extensions=UI_CLIENT) as c:
            r = await c.call_tool('SummaryTool', {})
        assert r.content[0].text == 'summary'
        assert r.structured_content['tool'] == 'SummaryTool'
        assert r.structured_content['rows'] == [[1]]

    @pytest.mark.asyncio
    async def test_non_ui_client_matches_flag_off_and_gets_a_clear_error(
        self, monkeypatch, enabled
    ):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        on, _ = await _list(enabled(), ui=False)
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED')
        off, _ = await _list(enabled(), ui=False)
        assert [t.model_dump() for t in on.values()] == [t.model_dump() for t in off.values()]
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        tools = enabled(renames={'ListIndexTool': 'Index_List'})
        async with Client(_server(tools)) as c:
            r = await c.call_tool('SummaryTool', {})
        assert r.is_error and r.structured_content is None
        assert r.content[0].text == (
            'SummaryTool shows an interactive view, which this client cannot display (it does '
            'not support the MCP Apps extension io.modelcontextprotocol/ui). Use '
            'GetShardsTool, Index_List for text results instead.'
        )

    @pytest.mark.asyncio
    async def test_a_filtered_required_dependency_removes_the_tool(self, monkeypatch, enabled):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        tools = enabled(drop=['ListIndexTool'])
        listed, uris = await _list(tools)
        assert 'SummaryTool' not in listed and uris == ['ui://opensearch/results']
        async with Client(_server(tools), extensions=UI_CLIENT) as c:
            r = await c.call_tool('SummaryTool', {})
        assert r.content[0].text == 'Unknown or disabled tool: SummaryTool'


async def _guidance(tools, ui=True):
    async with Client(_server(tools), extensions=UI_CLIENT if ui else None) as c:
        return c.instructions, {t.name: t.description for t in (await c.list_tools()).tools}


class TestModelGuidance:
    @pytest.mark.asyncio
    async def test_instruction_line_and_description_note(self, monkeypatch, enabled):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        instructions, listed = await _guidance(enabled(renames={'SummaryTool': 'Summary_Dash'}))
        assert '- When the user asks for a summary, call Summary_Dash.' in instructions
        assert '- Results of SearchIndexTool also render as interactive views.' in instructions
        assert listed['Summary_Dash'] == (
            'Shows a summary. The details are in the view, so do not repeat them.'
        )

    @pytest.mark.asyncio
    async def test_an_unlisted_tool_gets_no_instruction(self, monkeypatch, enabled):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        instructions, _ = await _guidance(enabled(drop=['ListIndexTool']))
        assert 'summary' not in instructions

    @pytest.mark.asyncio
    async def test_customized_description_is_sent_as_written(self, monkeypatch, enabled):
        from tools.config import _apply_validated_configs

        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        tools = enabled()
        _apply_validated_configs(tools, {'SummaryTool': {'description': 'Custom.'}})
        _, listed = await _guidance(tools)
        assert listed['SummaryTool'] == 'Custom.'
