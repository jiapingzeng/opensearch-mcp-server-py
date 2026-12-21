# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
import pytest
from mcp.client.client import Client
from mcp.client.extension import advertise
from mcp.server import Server
from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID
from mcp.shared.exceptions import MCPError
from mcp.types import (
    METHOD_NOT_FOUND,
    ClientCapabilities,
    DiscoverResult,
    ResourcesCapability,
    RootsCapability,
    SamplingCapability,
    ServerCapabilities,
    ToolsCapability,
)
from mcp_server_opensearch.mcp_handlers import (
    _gate_handshake,
    apps_instructions,
    build_handlers,
    client_apps_support,
    configure_apps,
)
from tools.tool_annotations import read_only_annotations, write_annotations
from tools.tool_params import SearchIndexArgs
from tools.tool_params import validate_args_for_mode as real_validate_args_for_mode
from tools.ui_resources import STRUCTURED_CONTENT_MAX_BYTES
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


ROWS = {'columns': ['host', 'n'], 'rows': [['h1', 1], ['h2', 2]]}
UI_CLIENT = [advertise(EXTENSION_ID, {'mimeTypes': [APP_MIME_TYPE]})]
UNKNOWN = SimpleNamespace(session=SimpleNamespace(client_capabilities=None), request=None)
VIEW_URI = 'ui://opensearch/test-rows'


def _tool(function, bound=True, category='core_tools', **extra):
    info = {
        'display_name': None,
        'description': 'd',
        'input_schema': {'type': 'object', 'properties': {'index': {'type': 'string'}}},
        'args_model': Mock(),
        'function': function,
        'category': category,
        'annotations': read_only_annotations('t'),
        **extra,
    }
    if bound:
        info.update(ui_resource_uri=VIEW_URI, ui_kind='test_rows')
    return info


def _registry():
    rows = AsyncMock(return_value=[{'type': 'text', 'text': 'rows', 'view_data': ROWS}])
    plain = AsyncMock(return_value=[{'type': 'text', 'text': 'indices'}])
    tools = {
        'RowsTool': _tool(rows, ui_app_callable=True),
        'ListIndexTool': _tool(plain, bound=False),
    }
    for name, info in tools.items():
        info['display_name'] = name
    return tools


def _server(tools):
    server = Server('opensearch-mcp-server', **build_handlers(tools))
    configure_apps(server, tools)
    return server


def _wire(result):
    dumped = result.model_dump(by_alias=True, exclude_none=True, mode='json')
    return {k: v for k, v in dumped.items() if k in ('content', 'isError', 'structuredContent')}


@pytest.fixture
def apps_on(monkeypatch):
    monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')


@pytest.fixture
def apps_off(monkeypatch):
    monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)


@pytest.fixture(autouse=True)
def single_mode(monkeypatch, rows_view):
    from mcp_server_opensearch import global_state

    # Set the mode itself: patching get_mode leaks a mock into modules first imported here.
    monkeypatch.setattr(global_state, '_current_mode', 'single')
    with (
        patch('tools.tool_params.get_mode', return_value='single'),
        patch('opensearch.client.is_serverless_connection', return_value=False),
        patch(
            'tools.tool_params.validate_args_for_mode',
            side_effect=lambda a, m: SimpleNamespace(**a),
        ),
    ):
        yield


class TestClientSupport:
    def _ctx(self, caps):
        return SimpleNamespace(session=SimpleNamespace(client_capabilities=caps))

    def test_unknown_when_capabilities_missing(self):
        assert client_apps_support(self._ctx(None)) is None

    def test_false_when_known_without_ui(self):
        assert client_apps_support(self._ctx(ClientCapabilities())) is False
        no_mime = ClientCapabilities(extensions={EXTENSION_ID: {}})
        assert client_apps_support(self._ctx(no_mime)) is False

    def test_true_when_ui_advertised(self):
        caps = ClientCapabilities(extensions={EXTENSION_ID: {'mimeTypes': [APP_MIME_TYPE]}})
        assert client_apps_support(self._ctx(caps)) is True


class TestHandshakeGate:
    RESULT = {
        'protocolVersion': '2025-11-25',
        'capabilities': {
            'tools': {'listChanged': False},
            'resources': {'subscribe': False, 'listChanged': False},
            'extensions': {EXTENSION_ID: {}, 'other.example/ext': {}},
        },
    }

    async def _run(self, method, params, caps=None):
        ctx = SimpleNamespace(
            method=method, params=params, session=SimpleNamespace(client_capabilities=caps)
        )
        return await _gate_handshake(ctx, AsyncMock(return_value=self.RESULT))

    @pytest.mark.asyncio
    async def test_legacy_initialize_without_ui_gets_flag_off_capabilities(self):
        result = await self._run('initialize', {'capabilities': {}})
        assert result['capabilities'] == {
            'tools': {'listChanged': False},
            'extensions': {'other.example/ext': {}},
        }

    @pytest.mark.asyncio
    async def test_legacy_initialize_with_ui_unchanged(self):
        ui = {'extensions': {EXTENSION_ID: {'mimeTypes': [APP_MIME_TYPE]}}}
        assert await self._run('initialize', {'capabilities': ui}) == self.RESULT

    @pytest.mark.asyncio
    async def test_discover_with_unknown_capabilities_unchanged(self):
        assert await self._run('server/discover', {}) == self.RESULT

    @pytest.mark.asyncio
    async def test_discover_with_known_non_ui_capabilities_gets_flag_off(self):
        caps = ClientCapabilities(
            roots=RootsCapability(list_changed=True),
            sampling=SamplingCapability(),
            extensions={'other.example/ext': {}},
        )
        result = await self._run('server/discover', {}, caps)
        assert result['capabilities'] == {
            'tools': {'listChanged': False},
            'extensions': {'other.example/ext': {}},
        }

    @pytest.mark.asyncio
    async def test_base_model_result_is_normalized_then_gated(self):
        model = DiscoverResult(
            supported_versions=['2026-07-28'],
            capabilities=ServerCapabilities(
                tools=ToolsCapability(list_changed=False),
                resources=ResourcesCapability(subscribe=False, list_changed=False),
                extensions={EXTENSION_ID: {}},
            ),
        )
        ctx = SimpleNamespace(
            method='server/discover',
            params={},
            session=SimpleNamespace(client_capabilities=ClientCapabilities()),
        )
        dumped = model.model_dump(by_alias=True, mode='json', exclude_none=True)
        result = await _gate_handshake(ctx, AsyncMock(return_value=model))
        assert result == {**dumped, 'capabilities': {'tools': {'listChanged': False}}}
        assert result['supportedVersions'] == ['2026-07-28']

    @pytest.mark.asyncio
    async def test_unexpected_result_type_logs_warning_and_passes_through(self, caplog):
        ctx = SimpleNamespace(method='initialize', params={}, session=None)
        sentinel = object()
        with caplog.at_level(logging.WARNING, logger='mcp_server_opensearch.mcp_handlers'):
            assert await _gate_handshake(ctx, AsyncMock(return_value=sentinel)) is sentinel
        assert 'MCP Apps gating skipped for initialize' in caplog.text

    @pytest.mark.asyncio
    async def test_other_methods_untouched(self):
        assert await self._run('tools/list', {}) == self.RESULT


class TestFlagOff:
    def test_capabilities_unchanged(self, apps_off):
        caps = _server(_registry()).get_capabilities()
        assert caps.extensions is None
        assert caps.resources is None

    @pytest.mark.asyncio
    async def test_tools_list_unchanged(self, apps_off):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            tools = (await client.list_tools()).tools
        assert [t.meta for t in tools] == [{'category': 'core_tools'}, {'category': 'core_tools'}]
        assert all('intent' not in t.input_schema['properties'] for t in tools)

    @pytest.mark.asyncio
    async def test_resources_not_served(self, apps_off):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            with pytest.raises(MCPError):
                await client.list_resources()

    @pytest.mark.asyncio
    async def test_call_tool_has_no_structured_content(self, apps_off):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {})
        assert result.structured_content is None
        assert _wire(result) == {
            'content': [{'type': 'text', 'text': 'rows'}],
            'isError': False,
        }


class TestSharedHandlerParity:
    """The shared handler, flag off and flag on with a non-Apps client, behaves the same."""

    @pytest.fixture(params=['off', 'gated'])
    def mode(self, request, monkeypatch):
        if request.param == 'off':
            monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        else:
            monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        return request.param

    @pytest.mark.asyncio
    async def test_tool_exception_becomes_error_text(self, mode):
        tools = _registry()
        tools['RowsTool']['function'].side_effect = RuntimeError('boom')
        async with Client(_server(tools)) as client:
            result = await client.call_tool('RowsTool', {})
        assert _wire(result) == {'content': [{'type': 'text', 'text': 'boom'}], 'isError': True}

    @pytest.mark.asyncio
    async def test_mcp_error_propagates(self, mode):
        tools = _registry()
        tools['RowsTool']['function'].side_effect = MCPError(code=-32001, message='nope')
        async with Client(_server(tools)) as client:
            with pytest.raises(MCPError, match='nope'):
                await client.call_tool('RowsTool', {})

    @pytest.mark.asyncio
    async def test_custom_display_name(self, mode):
        tools = _registry()
        tools['RowsTool']['display_name'] = 'FindRows'
        async with Client(_server(tools)) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            result = await client.call_tool('FindRows', {'index': 'logs'})
        assert names == ['FindRows', 'ListIndexTool']
        assert _wire(result) == {'content': [{'type': 'text', 'text': 'rows'}], 'isError': False}

    @pytest.mark.asyncio
    async def test_unknown_tool(self, mode):
        async with Client(_server(_registry())) as client:
            result = await client.call_tool('NoSuchTool', {})
        assert _wire(result) == {
            'content': [{'type': 'text', 'text': 'Unknown or disabled tool: NoSuchTool'}],
            'isError': True,
        }

    @pytest.mark.asyncio
    async def test_tools_list_and_handshake_match_flag_off(self, mode, monkeypatch):
        async with Client(_server(_registry())) as client:
            tools = [t.model_dump() for t in (await client.list_tools()).tools]
            caps = client.server_capabilities.model_dump(exclude_none=True)
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        async with Client(_server(_registry())) as client:
            assert tools == [t.model_dump() for t in (await client.list_tools()).tools]
            assert caps == client.server_capabilities.model_dump(exclude_none=True)

    @pytest.mark.asyncio
    async def test_resources_method_not_found(self, mode):
        async with Client(_server(_registry())) as client:
            with pytest.raises(MCPError) as err:
                await client.list_resources()
            assert err.value.error.code == METHOD_NOT_FOUND
            with pytest.raises(MCPError) as err:
                await client.read_resource(VIEW_URI)
            assert err.value.error.code == METHOD_NOT_FOUND


class TestFlagOnUiClient:
    def test_extension_advertised(self, apps_on):
        caps = _server(_registry()).get_capabilities()
        assert caps.extensions == {EXTENSION_ID: {}}
        assert caps.resources is not None

    @pytest.mark.asyncio
    async def test_handshake_advertises_extension(self, apps_on):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            caps = client.server_capabilities
        assert caps.extensions == {EXTENSION_ID: {}}
        assert caps.resources is not None

    @pytest.mark.asyncio
    async def test_ui_meta_and_visibility(self, apps_on):
        tools = _registry()
        extra = {
            'DeleteIndexTool': _tool(
                AsyncMock(),
                bound=False,
                annotations=write_annotations('t', destructive=True, idempotent=False),
            ),
            'GenericOpenSearchApiTool': _tool(AsyncMock(), ui_app_callable=True),
            'WriteViewTool': _tool(
                AsyncMock(),
                ui_app_callable=True,
                annotations=write_annotations('t', destructive=False, idempotent=False),
            ),
            'StaticViewTool': _tool(AsyncMock()),
        }
        for name, info in extra.items():
            info['display_name'] = name
        tools.update(extra)
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            listed = {t.name: t for t in (await client.list_tools()).tools}
        assert listed['RowsTool'].meta == {
            'category': 'core_tools',
            'ui': {'resourceUri': VIEW_URI, 'visibility': ['model', 'app']},
        }
        model_only = ['model']
        assert listed['ListIndexTool'].meta['ui'] == {'visibility': model_only}
        assert listed['DeleteIndexTool'].meta['ui'] == {'visibility': model_only}
        assert listed['GenericOpenSearchApiTool'].meta['ui']['visibility'] == model_only
        assert listed['WriteViewTool'].meta['ui']['visibility'] == model_only
        assert listed['StaticViewTool'].meta['ui'] == {
            'resourceUri': VIEW_URI,
            'visibility': model_only,
        }

    @pytest.mark.asyncio
    async def test_presentation_args_only_on_presentation_kinds(self, apps_on, monkeypatch):
        from tools import ui_resources

        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            listed = {t.name: t for t in (await client.list_tools()).tools}
        rows = listed['RowsTool'].input_schema['properties']
        assert rows['intent']['type'] == 'string'
        assert rows['suggestions']['maxItems'] == 3
        assert 'intent' not in listed['ListIndexTool'].input_schema['properties']
        monkeypatch.setattr(ui_resources, 'PRESENTATION_KINDS', frozenset())
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            listed = {t.name: t for t in (await client.list_tools()).tools}
        assert 'intent' not in listed['RowsTool'].input_schema['properties']

    @pytest.mark.asyncio
    async def test_presentation_args_on_renamed_view_tool(self, apps_on):
        tools = _registry()
        tools['RowsTool']['display_name'] = 'FindRows'
        args = {'index': 'logs', 'intent': 'Find the 500s.', 'suggestions': ['Group by host']}
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            listed = {t.name: t for t in (await client.list_tools()).tools}
            result = await client.call_tool('FindRows', args)
        assert 'intent' in listed['FindRows'].input_schema['properties']
        assert vars(tools['RowsTool']['function'].call_args.args[0]) == {'index': 'logs'}
        sc = result.structured_content
        assert sc['tool'] == 'FindRows'
        assert sc['intent'] == 'Find the 500s.' and sc['suggestions'] == ['Group by host']
        assert result.content[0].text == 'rows'

    @pytest.mark.asyncio
    async def test_real_args_model_after_split(self, apps_on):
        tools = _registry()
        tools['RowsTool']['args_model'] = SearchIndexArgs
        args = {
            'index': 'logs',
            'query_dsl': {'query': {'match_all': {}}},
            'size': 5,
            'intent': 'Find the 500s.',
            'suggestions': ['Group by host'],
        }
        with patch('tools.tool_params.validate_args_for_mode', real_validate_args_for_mode):
            async with Client(_server(tools), extensions=UI_CLIENT) as client:
                result = await client.call_tool('RowsTool', args)
        parsed = tools['RowsTool']['function'].call_args.args[0]
        assert isinstance(parsed, SearchIndexArgs)
        assert parsed.model_dump(exclude_none=True) == {
            'opensearch_cluster_name': '',
            'index': 'logs',
            'query_dsl': {'query': {'match_all': {}}},
            'format': 'json',
            'size': 5,
        }
        assert not hasattr(parsed, 'intent') and not hasattr(parsed, 'suggestions')
        sc = result.structured_content
        assert sc['intent'] == 'Find the 500s.' and sc['suggestions'] == ['Group by host']

    @pytest.mark.asyncio
    async def test_list_and_read_resource(self, apps_on):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            resources = (await client.list_resources()).resources
            read = await client.read_resource(VIEW_URI)
        assert [str(r.uri) for r in resources] == [VIEW_URI]
        meta = {'ui': {'prefersBorder': True, 'permissions': {'clipboardWrite': {}}}}
        assert resources[0].mime_type == APP_MIME_TYPE
        assert resources[0].meta == meta
        content = read.contents[0]
        assert content.mime_type == APP_MIME_TYPE and content.meta == meta
        assert content.text.startswith('<!DOCTYPE html>')

    @pytest.mark.asyncio
    async def test_no_bound_tool_matches_flag_off(self, apps_on, monkeypatch):
        tools = _registry()
        del tools['RowsTool']
        server = _server(tools)
        assert server.extensions == {}
        assert len(server.middleware) == len(Server('x').middleware)
        async with Client(server, extensions=UI_CLIENT) as client:
            listed = [t.model_dump() for t in (await client.list_tools()).tools]
            caps = client.server_capabilities.model_dump(exclude_none=True)
            with pytest.raises(MCPError) as err:
                await client.list_resources()
            assert err.value.error.code == METHOD_NOT_FOUND
        assert 'resources' not in caps and 'extensions' not in caps
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            assert listed == [t.model_dump() for t in (await client.list_tools()).tools]
            assert caps == client.server_capabilities.model_dump(exclude_none=True)

    @pytest.mark.asyncio
    async def test_unknown_uri_errors(self, apps_on):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            with pytest.raises(MCPError, match='Resource not found'):
                await client.read_resource('ui://opensearch/unknown')

    @pytest.mark.asyncio
    async def test_call_tool_builds_payload_in_handler(self, apps_on):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {'index': 'logs'})
            plain = await client.call_tool('ListIndexTool', {})
        sc = result.structured_content
        assert sc['kind'] == 'test_rows' and sc['tool'] == 'RowsTool'
        assert sc['refreshable'] is True
        assert sc['rows'] == ROWS['rows']
        assert result.content[0].text == 'rows'
        assert 'view_data' not in str(_wire(result)['content'])
        assert plain.structured_content is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'extra',
        [
            {'intent': 5},
            {'intent': 'x' * 2001},
            {'intent': 'hidden\u202etext'},
            {'intent': 'bell\x07'},
            {'suggestions': 'one'},
            {'suggestions': ['a', 'b', 'c', 'd']},
            {'suggestions': ['']},
            {'suggestions': ['x' * 121]},
            {'suggestions': ['line\nbreak']},
            {'suggestions': ['zero\u200bwidth']},
        ],
    )
    async def test_invalid_presentation_args_rejected(self, apps_on, extra, caplog):
        tools = _registry()
        caplog.set_level(logging.INFO, logger='mcp_server_opensearch.tool_executor')
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {'index': 'logs', **extra})
        assert result.is_error
        assert tools['RowsTool']['function'].call_count == 0
        assert result.structured_content == {
            'kind': 'test_rows',
            'version': 1,
            'omitted': 'error',
            'tool': 'RowsTool',
            'refreshable': True,
        }
        events = [r for r in caplog.records if getattr(r, 'event_type', '') == 'tool_execution']
        assert [(e.status, e.error_type) for e in events] == [('error', 'ValidationError')]

    @pytest.mark.asyncio
    async def test_intent_allows_newlines_and_tabs(self, apps_on):
        async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {'intent': 'a\n\tb'})
        assert result.structured_content['intent'] == 'a\n\tb'

    @pytest.mark.asyncio
    async def test_soft_error_marker(self, apps_on):
        tools = _registry()
        tools['RowsTool']['function'].return_value = [
            {'type': 'text', 'text': 'boom', 'is_error': True}
        ]
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {})
        assert result.is_error
        assert result.structured_content['omitted'] == 'error'

    @pytest.mark.asyncio
    async def test_unsupported_format_marker(self, apps_on):
        tools = _registry()
        tools['RowsTool']['function'].return_value = [{'type': 'text', 'text': 'a|b'}]
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {})
        assert result.structured_content['omitted'] == 'unsupported_format'

    @pytest.mark.asyncio
    async def test_builder_failure_keeps_query_result(self, apps_on):
        with patch.dict(
            'tools.ui_resources.VIEW_BUILDERS', {'test_rows': Mock(side_effect=KeyError('x'))}
        ):
            async with Client(_server(_registry()), extensions=UI_CLIENT) as client:
                result = await client.call_tool('RowsTool', {'intent': 'why'})
        assert not result.is_error
        assert result.content[0].text == 'rows'
        assert result.structured_content['omitted'] == 'unsupported_format'
        assert result.structured_content['intent'] == 'why'

    @pytest.mark.asyncio
    async def test_oversized_rows_are_halved_until_they_fit(self, apps_on):
        tools = _registry()
        big = {'columns': ['a'], 'rows': [['x' * 300_000] for _ in range(8)]}
        tools['RowsTool']['function'].return_value = [
            {'type': 'text', 'text': 't', 'view_data': big}
        ]
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {})
        sc = result.structured_content
        assert len(sc['rows']) == 2
        assert sc['meta']['truncated'] is True and sc['meta']['row_count'] == 8

    @pytest.mark.asyncio
    async def test_too_large_marker(self, apps_on):
        tools = _registry()
        big = {'columns': ['k' * STRUCTURED_CONTENT_MAX_BYTES], 'rows': [[1]]}
        tools['RowsTool']['function'].return_value = [
            {'type': 'text', 'text': 't', 'view_data': big}
        ]
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            result = await client.call_tool('RowsTool', {'intent': 'n'})
        sc = result.structured_content
        assert sc['omitted'] == 'too_large' and sc['bytes'] > STRUCTURED_CONTENT_MAX_BYTES
        assert sc['intent'] == 'n' and sc['tool'] == 'RowsTool'
        assert 'rows' not in sc
        assert result.content[0].text == 't'


class TestFlagOnUnknownCapabilities:
    """Stateless streamable HTTP: capabilities unknown, so Apps behave as on."""

    @pytest.mark.asyncio
    async def test_tools_list_has_ui(self, apps_on):
        handlers = build_handlers(_registry())
        listed = {t.name: t for t in (await handlers['on_list_tools'](UNKNOWN, None)).tools}
        assert listed['RowsTool'].meta['ui']['resourceUri'] == VIEW_URI
        assert 'intent' in listed['RowsTool'].input_schema['properties']

    @pytest.mark.asyncio
    async def test_call_has_structured_content(self, apps_on):
        handlers = build_handlers(_registry())
        params = SimpleNamespace(name='RowsTool', arguments={'intent': 'why'})
        result = await handlers['on_call_tool'](UNKNOWN, params)
        assert result.structured_content['kind'] == 'test_rows'
        assert result.structured_content['intent'] == 'why'

    @pytest.mark.asyncio
    async def test_error_marker_from_handler_exception(self, apps_on):
        handlers = build_handlers(_registry(), require_http_request=True)
        params = SimpleNamespace(name='RowsTool', arguments={})
        result = await handlers['on_call_tool'](UNKNOWN, params)
        assert result.is_error
        assert result.content[0].text == 'OAuth tool calls require an authenticated HTTP request'
        assert result.structured_content == {
            'kind': 'test_rows',
            'version': 1,
            'omitted': 'error',
            'tool': 'RowsTool',
            'refreshable': True,
        }

    @pytest.mark.asyncio
    async def test_resources_listed(self, apps_on):
        handlers = build_handlers(_registry())
        listed = await handlers['on_list_resources'](UNKNOWN, None)
        assert [str(r.uri) for r in listed.resources] == [VIEW_URI]


BASE_INSTRUCTIONS = 'Base instructions.'
APPS_NOTE = (
    'This client shows interactive views for some tools. Prefer them when they fit the request:\n'
    '- Results of RowsTool also render as interactive views.\n'
    'When a tool takes an intent argument, set it to one sentence on why you are calling it; the '
    'view shows it to the user.\n'
    'The user can see the view, so summarize what matters instead of repeating its rows or fields.'
)


class TestAppsGuidance:
    """Instructions and descriptions steer the model to views only when Apps apply."""

    def _server(self, tools=None, instructions=BASE_INSTRUCTIONS):
        tools = tools or _registry()
        server = Server(
            'opensearch-mcp-server', instructions=instructions, **build_handlers(tools)
        )
        configure_apps(server, tools)
        return server

    async def _session(self, mode, ui, **kw):
        async with Client(
            self._server(**kw), extensions=UI_CLIENT if ui else None, mode=mode
        ) as client:
            tools = [t.model_dump() for t in (await client.list_tools()).tools]
            return client.protocol_version, client.instructions, tools

    def test_note_text(self, apps_on):
        assert apps_instructions(_registry()) == APPS_NOTE

    def test_no_note_without_view_tools(self, apps_on):
        assert apps_instructions({'ListIndexTool': _registry()['ListIndexTool']}) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize('mode,protocol', [('legacy', '2025-11-25'), ('auto', '2026-07-28')])
    async def test_flag_off_matches_upstream(self, apps_off, mode, protocol):
        version, instructions, tools = await self._session(mode, ui=True)
        assert version == protocol
        assert instructions == BASE_INSTRUCTIONS
        assert [t['description'] for t in tools] == ['d', 'd']

    @pytest.mark.asyncio
    @pytest.mark.parametrize('mode', ['legacy', 'auto'])
    async def test_known_non_ui_client_matches_flag_off(self, monkeypatch, mode):
        monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        on = await self._session(mode, ui=False)
        monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED')
        assert on == await self._session(mode, ui=False)
        assert on[1] == BASE_INSTRUCTIONS

    @pytest.mark.asyncio
    @pytest.mark.parametrize('mode,protocol', [('legacy', '2025-11-25'), ('auto', '2026-07-28')])
    async def test_ui_client_gets_note_and_view_descriptions(self, apps_on, mode, protocol):
        version, instructions, tools = await self._session(mode, ui=True)
        assert version == protocol
        assert instructions == f'{BASE_INSTRUCTIONS}\n\n{APPS_NOTE}'
        descriptions = {t['name']: t['description'] for t in tools}
        assert descriptions == {
            'RowsTool': 'd. The user also sees a table.',
            'ListIndexTool': 'd',
        }

    @pytest.mark.asyncio
    async def test_customized_description_sent_as_written(self, apps_on):
        tools = _registry()
        tools['RowsTool']['description_customized'] = True
        _, _, listed = await self._session('legacy', ui=True, tools=tools)
        assert [t['description'] for t in listed] == ['d', 'd']

    @pytest.mark.asyncio
    async def test_note_alone_without_base_instructions(self, apps_on):
        _, instructions, _ = await self._session('legacy', ui=True, instructions=None)
        assert instructions == APPS_NOTE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'method,params',
        [('initialize', {}), ('initialize', {'capabilities': None}), ('server/discover', {})],
    )
    async def test_unknown_capabilities_get_the_note(self, method, params):
        ctx = SimpleNamespace(
            method=method, params=params, session=SimpleNamespace(client_capabilities=None)
        )
        call_next = AsyncMock(return_value={'instructions': BASE_INSTRUCTIONS})
        result = await _gate_handshake(ctx, call_next, apps_note=APPS_NOTE)
        assert result['instructions'] == f'{BASE_INSTRUCTIONS}\n\n{APPS_NOTE}'

    @pytest.mark.asyncio
    async def test_unknown_capabilities_get_registry_descriptions(self, apps_on):
        listed = await build_handlers(_registry())['on_list_tools'](UNKNOWN, None)
        assert [t.description for t in listed.tools] == ['d', 'd']

    @pytest.mark.asyncio
    async def test_known_non_ui_handshake_keeps_instructions(self):
        ctx = SimpleNamespace(
            method='server/discover',
            params={},
            session=SimpleNamespace(client_capabilities=ClientCapabilities()),
        )
        call_next = AsyncMock(return_value={'instructions': BASE_INSTRUCTIONS, 'capabilities': {}})
        result = await _gate_handshake(ctx, call_next, apps_note=APPS_NOTE)
        assert result == {'instructions': BASE_INSTRUCTIONS, 'capabilities': {}}


class TestTransports:
    @pytest.mark.asyncio
    @patch('mcp_server_opensearch.streaming_server.get_tools')
    @patch('mcp_server_opensearch.streaming_server.generate_tools_from_openapi')
    async def test_streaming_server_apps(self, mock_generate, mock_get_tools, apps_on):
        from mcp_server_opensearch.streaming_server import create_mcp_server

        mock_get_tools.return_value = _registry()
        server = await create_mcp_server()
        assert server.get_capabilities().extensions == {EXTENSION_ID: {}}
        async with Client(server, extensions=UI_CLIENT) as client:
            assert len((await client.list_resources()).resources) == 1

    @pytest.mark.asyncio
    @patch('mcp_server_opensearch.streaming_server.get_tools')
    @patch('mcp_server_opensearch.streaming_server.generate_tools_from_openapi')
    async def test_streaming_server_flag_off(self, mock_generate, mock_get_tools, apps_off):
        from mcp_server_opensearch.streaming_server import create_mcp_server

        mock_get_tools.return_value = _registry()
        server = await create_mcp_server()
        assert server.get_capabilities().extensions is None
        assert server.get_capabilities().resources is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize('enabled', [True, False])
    async def test_stdio_server_apps(self, monkeypatch, enabled):
        from contextlib import asynccontextmanager

        if enabled:
            monkeypatch.setenv('OPENSEARCH_MCP_APPS_ENABLED', 'true')
        else:
            monkeypatch.delenv('OPENSEARCH_MCP_APPS_ENABLED', raising=False)
        built = {}

        def fake_server(*args, **kwargs):
            built['server'] = Server(*args, **kwargs)
            built['server'].run = AsyncMock()
            return built['server']

        @asynccontextmanager
        async def fake_stdio():
            yield AsyncMock(), AsyncMock()

        with (
            patch('mcp_server_opensearch.stdio_server.Server', side_effect=fake_server),
            patch('mcp_server_opensearch.stdio_server.stdio_server', fake_stdio),
            patch(
                'mcp_server_opensearch.stdio_server.get_tools', AsyncMock(return_value=_registry())
            ),
            patch('mcp_server_opensearch.stdio_server.generate_tools_from_openapi', AsyncMock()),
        ):
            from mcp_server_opensearch.stdio_server import serve

            await serve()
        caps = built['server'].get_capabilities()
        assert (caps.extensions == {EXTENSION_ID: {}}) is enabled
        assert (caps.resources is not None) is enabled


def _search_tool(view_data):
    function = AsyncMock(return_value=[{'type': 'text', 'text': 'hits', 'view_data': view_data}])
    info = _tool(function, ui_app_callable=True)
    info.update(ui_resource_uri='ui://opensearch/results', ui_kind='search_hits')
    info['display_name'] = 'SearchIndexTool'
    return {'SearchIndexTool': info}


class TestResultsView:
    SEARCH = {
        'took': 1,
        'hits': {
            'total': {'value': 1, 'relation': 'eq'},
            'hits': [{'_index': 'logs', '_id': '1', '_score': 1.0, '_source': {'a': 1}}],
        },
    }

    @pytest.mark.asyncio
    async def test_search_payload_through_the_handler(self, apps_on):
        tools = _search_tool(self.SEARCH)
        async with Client(_server(tools), extensions=UI_CLIENT) as client:
            listed = (await client.list_tools()).tools
            result = await client.call_tool('SearchIndexTool', {'index': 'logs', 'intent': 'why'})
        assert listed[0].meta['ui'] == {
            'resourceUri': 'ui://opensearch/results',
            'visibility': ['model', 'app'],
        }
        assert listed[0].description == (
            'd. The user also sees the results in an interactive view with a table, chart and '
            'paging.'
        )
        sc = result.structured_content
        assert sc['kind'] == 'search_hits' and sc['rows'] == [['logs', '1', 1.0, 1]]
        assert sc['meta']['index'] == 'logs' and sc['intent'] == 'why'

    @pytest.mark.asyncio
    async def test_aggregation_dominated_result_is_halved(self, apps_on):
        aggs = {'big': {'buckets': [{'key': 'k' * STRUCTURED_CONTENT_MAX_BYTES, 'doc_count': 1}]}}
        big = {'hits': {'hits': [{'_source': {'a': 1}}]}, 'aggregations': aggs}
        async with Client(_server(_search_tool(big)), extensions=UI_CLIENT) as client:
            result = await client.call_tool('SearchIndexTool', {'intent': 'n'})
        sc = result.structured_content
        assert 'omitted' not in sc and sc['rows'] == [[None, None, None, 1]]
        table = sc['meta']['aggregations'][0]
        assert table['rows'] == [] and table['truncated'] is True and table['row_count'] == 1
        assert 'truncated' not in sc['meta']

    def test_malformed_dashboards_url_fails_at_startup(self, apps_on, monkeypatch):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', 'dashboards.local')
        with pytest.raises(ValueError, match='OPENSEARCH_DASHBOARDS_URL'):
            build_handlers(_registry())

    def test_dashboards_url_not_checked_with_the_flag_off(self, apps_off, monkeypatch):
        monkeypatch.setenv('OPENSEARCH_DASHBOARDS_URL', 'dashboards.local')
        assert set(build_handlers(_registry())) == {'on_list_tools', 'on_call_tool'}

    def test_guidance_names_the_real_view_tools(self, apps_on):
        from tools.tools import TOOL_REGISTRY

        tools = {k: TOOL_REGISTRY[k] for k in ('ListIndexTool', 'SearchIndexTool', 'PPLQueryTool')}
        note = apps_instructions(tools)
        assert (
            '- Results of SearchIndexTool and PPLQueryTool also render as interactive views.'
            in (note)
        )
        assert 'When a tool takes an intent argument' in note
