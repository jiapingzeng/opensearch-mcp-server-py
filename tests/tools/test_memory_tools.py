# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import pytest
import sys
from unittest.mock import AsyncMock, Mock, patch


class TestMemoryToolsRegistry:
    """Tests for the MEMORY_TOOLS_REGISTRY and _is_memory_enabled."""

    def test_registry_empty_when_disabled(self):
        """Registry should be empty when MEMORY_TOOLS_ENABLED is not set."""
        with patch.dict(os.environ, {}, clear=True):
            # Force reimport
            if 'tools.memory_tools' in sys.modules:
                del sys.modules['tools.memory_tools']
            from tools.memory_tools import MEMORY_TOOLS_REGISTRY

            assert MEMORY_TOOLS_REGISTRY == {}

    def test_registry_empty_when_explicitly_disabled(self):
        """Registry should be empty when MEMORY_TOOLS_ENABLED=false."""
        env = {'MEMORY_TOOLS_ENABLED': 'false'}
        with patch.dict(os.environ, env, clear=True):
            if 'tools.memory_tools' in sys.modules:
                del sys.modules['tools.memory_tools']
            from tools.memory_tools import MEMORY_TOOLS_REGISTRY

            assert MEMORY_TOOLS_REGISTRY == {}

    def test_registry_populated_when_enabled(self):
        """Registry should contain all 3 tools when MEMORY_TOOLS_ENABLED=true."""
        env = {'MEMORY_TOOLS_ENABLED': 'true'}
        with patch.dict(os.environ, env, clear=True):
            if 'tools.memory_tools' in sys.modules:
                del sys.modules['tools.memory_tools']
            from tools.memory_tools import MEMORY_TOOLS_REGISTRY

            assert 'SaveMemoryTool' in MEMORY_TOOLS_REGISTRY
            assert 'SearchMemoryTool' in MEMORY_TOOLS_REGISTRY
            assert 'DeleteMemoryTool' in MEMORY_TOOLS_REGISTRY

    def test_registry_tool_structure(self):
        """Each tool in the registry should have required fields."""
        env = {'MEMORY_TOOLS_ENABLED': 'true'}
        with patch.dict(os.environ, env, clear=True):
            if 'tools.memory_tools' in sys.modules:
                del sys.modules['tools.memory_tools']
            from tools.memory_tools import MEMORY_TOOLS_REGISTRY

            required_keys = [
                'display_name',
                'description',
                'input_schema',
                'function',
                'args_model',
                'min_version',
                'http_methods',
            ]
            for tool_name, tool_def in MEMORY_TOOLS_REGISTRY.items():
                for key in required_keys:
                    assert key in tool_def, f'{tool_name} missing key: {key}'

    def test_save_and_delete_bypass_write_filter(self):
        """SaveMemoryTool and DeleteMemoryTool should bypass write filter."""
        env = {'MEMORY_TOOLS_ENABLED': 'true'}
        with patch.dict(os.environ, env, clear=True):
            if 'tools.memory_tools' in sys.modules:
                del sys.modules['tools.memory_tools']
            from tools.memory_tools import MEMORY_TOOLS_REGISTRY

            assert MEMORY_TOOLS_REGISTRY['SaveMemoryTool'].get('bypass_write_filter') is True
            assert MEMORY_TOOLS_REGISTRY['DeleteMemoryTool'].get('bypass_write_filter') is True

    def test_search_does_not_bypass_write_filter(self):
        """SearchMemoryTool should not have bypass_write_filter."""
        env = {'MEMORY_TOOLS_ENABLED': 'true'}
        with patch.dict(os.environ, env, clear=True):
            if 'tools.memory_tools' in sys.modules:
                del sys.modules['tools.memory_tools']
            from tools.memory_tools import MEMORY_TOOLS_REGISTRY

            assert MEMORY_TOOLS_REGISTRY['SearchMemoryTool'].get('bypass_write_filter') is None


class TestMemoryToolArgs:
    """Tests for argument model validation."""

    def setup_method(self):
        """Set up argument models for testing."""
        from tools.memory_tools import (
            DeleteMemoryArgs,
            SaveMemoryArgs,
            SearchMemoryArgs,
        )

        self.SaveMemoryArgs = SaveMemoryArgs
        self.SearchMemoryArgs = SearchMemoryArgs
        self.DeleteMemoryArgs = DeleteMemoryArgs

    def test_save_memory_args_required_fields(self):
        """SaveMemoryArgs requires memory field."""
        args = self.SaveMemoryArgs(
            memory='Test memory',
            opensearch_cluster_name='',
        )
        assert args.memory == 'Test memory'
        assert args.user_id is None
        assert args.agent_id is None
        assert args.session_id is None
        assert args.tags is None

    def test_save_memory_args_all_fields(self):
        """SaveMemoryArgs accepts all optional fields."""
        args = self.SaveMemoryArgs(
            memory='Test memory',
            user_id='user-1',
            agent_id='agent-1',
            session_id='session-1',
            tags='tag1,tag2',
            opensearch_cluster_name='',
        )
        assert args.user_id == 'user-1'
        assert args.agent_id == 'agent-1'
        assert args.session_id == 'session-1'
        assert args.tags == 'tag1,tag2'

    def test_save_memory_args_missing_memory_raises(self):
        """SaveMemoryArgs should fail without memory field."""
        with pytest.raises(ValueError):
            self.SaveMemoryArgs(opensearch_cluster_name='')

    def test_search_memory_args_defaults(self):
        """SearchMemoryArgs has correct defaults."""
        args = self.SearchMemoryArgs(
            query='test query',
            opensearch_cluster_name='',
        )
        assert args.query == 'test query'
        assert args.size == 10
        assert args.user_id is None
        assert args.tags is None

    def test_search_memory_args_custom_size(self):
        """SearchMemoryArgs accepts custom size."""
        args = self.SearchMemoryArgs(
            query='test',
            size=50,
            opensearch_cluster_name='',
        )
        assert args.size == 50

    def test_search_memory_args_missing_query_raises(self):
        """SearchMemoryArgs should fail without query field."""
        with pytest.raises(ValueError):
            self.SearchMemoryArgs(opensearch_cluster_name='')

    def test_delete_memory_args_required_fields(self):
        """DeleteMemoryArgs requires memory_id."""
        args = self.DeleteMemoryArgs(
            memory_id='abc123',
            opensearch_cluster_name='',
        )
        assert args.memory_id == 'abc123'

    def test_delete_memory_args_missing_id_raises(self):
        """DeleteMemoryArgs should fail without memory_id."""
        with pytest.raises(ValueError):
            self.DeleteMemoryArgs(opensearch_cluster_name='')


class TestSaveMemoryTool:
    """Tests for save_memory_tool function."""

    def setup_method(self):
        """Set up save_memory_tool for testing."""
        from tools.memory_tools import SaveMemoryArgs, save_memory_tool

        self._save_memory_tool = save_memory_tool
        self.SaveMemoryArgs = SaveMemoryArgs

    @pytest.mark.asyncio
    async def test_save_memory_success(self):
        """Test successful memory save."""
        mock_client = AsyncMock()
        mock_client.index.return_value = {'_id': 'test-id-123'}
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        args = self.SaveMemoryArgs(
            memory='User prefers dark mode',
            user_id='alice',
            tags='preference,ui',
            opensearch_cluster_name='',
        )

        with (
            patch('tools.memory_tools._ensure_memory_index', new_callable=AsyncMock),
            patch('opensearch.client.get_opensearch_client', return_value=mock_client),
        ):
            result = await self._save_memory_tool(args)

        assert len(result) == 1
        assert result[0]['type'] == 'text'
        assert 'test-id-123' in result[0]['text']
        assert 'User prefers dark mode' in result[0]['text']

        # Verify the document structure
        call_kwargs = mock_client.index.call_args
        doc = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        assert doc['memory_text'] == 'User prefers dark mode'
        assert doc['user_id'] == 'alice'
        assert doc['tags'] == ['preference', 'ui']
        assert 'created_at' in doc
        assert 'updated_at' in doc

    @pytest.mark.asyncio
    async def test_save_memory_minimal_fields(self):
        """Test save with only required fields — optional fields omitted from doc."""
        mock_client = AsyncMock()
        mock_client.index.return_value = {'_id': 'min-id'}
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        args = self.SaveMemoryArgs(
            memory='Simple fact',
            opensearch_cluster_name='',
        )

        with (
            patch('tools.memory_tools._ensure_memory_index', new_callable=AsyncMock),
            patch('opensearch.client.get_opensearch_client', return_value=mock_client),
        ):
            await self._save_memory_tool(args)

        call_kwargs = mock_client.index.call_args
        doc = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        assert 'user_id' not in doc
        assert 'agent_id' not in doc
        assert 'session_id' not in doc
        assert 'tags' not in doc

    @pytest.mark.asyncio
    async def test_save_memory_error_handling(self):
        """Test error handling when save fails."""
        args = self.SaveMemoryArgs(
            memory='Will fail',
            opensearch_cluster_name='',
        )

        with patch(
            'tools.memory_tools._ensure_memory_index',
            new_callable=AsyncMock,
            side_effect=Exception('Connection refused'),
        ):
            result = await self._save_memory_tool(args)

        assert len(result) == 1
        assert result[0]['type'] == 'text'
        assert 'Error' in result[0]['text']


class TestSearchMemoryTool:
    """Tests for search_memory_tool function."""

    def setup_method(self):
        """Set up search_memory_tool for testing."""
        from tools.memory_tools import SearchMemoryArgs, search_memory_tool

        self._search_memory_tool = search_memory_tool
        self.SearchMemoryArgs = SearchMemoryArgs

    def _make_mock_client(self, search_response=None, index_exists=True):
        """Create a mock OpenSearch client for search tests."""
        mock_client = AsyncMock()
        mock_client.indices.exists.return_value = index_exists
        mock_client.search.return_value = search_response or {'hits': {'hits': []}}
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    @pytest.mark.asyncio
    async def test_search_semantic_query(self):
        """Test semantic search wraps query in script_score."""
        mock_client = self._make_mock_client(
            {
                'hits': {
                    'hits': [
                        {
                            '_id': 'hit-1',
                            '_score': 5.0,
                            '_source': {
                                'memory_text': 'User likes dark mode',
                                'created_at': '2026-04-15T10:00:00+00:00',
                                'user_id': 'alice',
                            },
                        }
                    ]
                }
            }
        )

        args = self.SearchMemoryArgs(
            query='dark mode preference',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._search_memory_tool(args)

        assert len(result) == 1
        assert 'Found 1 matching memories' in result[0]['text']
        assert 'dark mode' in result[0]['text']

        # Verify script_score wrapping
        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        query = body['query']
        assert 'script_score' in query
        assert 'painless' in query['script_score']['script']['lang']
        assert 'decay' in query['script_score']['script']['source']

    @pytest.mark.asyncio
    async def test_search_list_all_no_script_score(self):
        """Test that * query uses match_all without script_score."""
        mock_client = self._make_mock_client(
            {
                'hits': {
                    'hits': [
                        {
                            '_id': 'hit-1',
                            '_score': 1.0,
                            '_source': {
                                'memory_text': 'Some memory',
                                'created_at': '2026-04-15T10:00:00+00:00',
                            },
                        }
                    ]
                }
            }
        )

        args = self.SearchMemoryArgs(
            query='*',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            await self._search_memory_tool(args)

        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        query = body['query']
        assert 'script_score' not in query
        assert 'match_all' in query
        # Should sort by created_at desc for list-all
        assert body['sort'] == [{'created_at': {'order': 'desc'}}]

    @pytest.mark.asyncio
    async def test_search_empty_query_treated_as_list_all(self):
        """Test that empty string query is treated as list-all."""
        mock_client = self._make_mock_client({'hits': {'hits': []}})

        args = self.SearchMemoryArgs(
            query='  ',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            await self._search_memory_tool(args)

        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        assert 'script_score' not in body['query']

    @pytest.mark.asyncio
    async def test_search_with_filters(self):
        """Test search with user_id, agent_id, and tags filters."""
        mock_client = self._make_mock_client({'hits': {'hits': []}})

        args = self.SearchMemoryArgs(
            query='project setup',
            user_id='alice',
            agent_id='kiro',
            tags='project,config',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            await self._search_memory_tool(args)

        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        # script_score wraps the bool query
        inner_query = body['query']['script_score']['query']
        assert 'bool' in inner_query
        filters = inner_query['bool']['filter']
        filter_fields = [list(f['term'].keys())[0] for f in filters]
        assert 'user_id' in filter_fields
        assert 'agent_id' in filter_fields
        assert 'tags' in filter_fields

    @pytest.mark.asyncio
    async def test_search_list_all_with_filters(self):
        """Test * query with filters uses bool + match_all without script_score."""
        mock_client = self._make_mock_client({'hits': {'hits': []}})

        args = self.SearchMemoryArgs(
            query='*',
            user_id='alice',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            await self._search_memory_tool(args)

        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        query = body['query']
        assert 'script_score' not in query
        assert 'bool' in query
        assert 'match_all' in query['bool']['must']

    @pytest.mark.asyncio
    async def test_search_size_capped_at_100(self):
        """Test that size is capped at 100."""
        mock_client = self._make_mock_client({'hits': {'hits': []}})

        args = self.SearchMemoryArgs(
            query='test',
            size=500,
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            await self._search_memory_tool(args)

        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        assert body['size'] == 100

    @pytest.mark.asyncio
    async def test_search_index_not_exists(self):
        """Test graceful handling when memory index doesn't exist."""
        mock_client = self._make_mock_client(index_exists=False)

        args = self.SearchMemoryArgs(
            query='anything',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._search_memory_tool(args)

        assert len(result) == 1
        assert 'not been created yet' in result[0]['text']
        mock_client.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_no_hits(self):
        """Test response when no memories match."""
        mock_client = self._make_mock_client({'hits': {'hits': []}})

        args = self.SearchMemoryArgs(
            query='nonexistent topic',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._search_memory_tool(args)

        assert result[0]['text'] == 'No matching memories found.'

    @pytest.mark.asyncio
    async def test_search_result_formatting(self):
        """Test that search results include all expected fields."""
        mock_client = self._make_mock_client(
            {
                'hits': {
                    'hits': [
                        {
                            '_id': 'mem-1',
                            '_score': 8.5,
                            '_source': {
                                'memory_text': 'Project uses pytest',
                                'created_at': '2026-04-15T10:00:00+00:00',
                                'user_id': 'alice',
                                'agent_id': 'kiro',
                                'session_id': 'sess-1',
                                'tags': ['project', 'testing'],
                            },
                        }
                    ]
                }
            }
        )

        args = self.SearchMemoryArgs(
            query='pytest',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._search_memory_tool(args)

        parsed = json.loads(result[0]['text'].split('\n', 1)[1])
        entry = parsed[0]
        assert entry['id'] == 'mem-1'
        assert entry['memory'] == 'Project uses pytest'
        assert entry['score'] == 8.5
        assert entry['user_id'] == 'alice'
        assert entry['agent_id'] == 'kiro'
        assert entry['session_id'] == 'sess-1'
        assert entry['tags'] == ['project', 'testing']

    @pytest.mark.asyncio
    async def test_search_error_handling(self):
        """Test error handling when search fails."""
        mock_client = AsyncMock()
        mock_client.indices.exists.side_effect = Exception('Cluster unavailable')
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        args = self.SearchMemoryArgs(
            query='test',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._search_memory_tool(args)

        assert 'Error' in result[0]['text']

    @pytest.mark.asyncio
    async def test_search_semantic_query_sort_by_score(self):
        """Test that semantic queries sort by _score desc."""
        mock_client = self._make_mock_client({'hits': {'hits': []}})

        args = self.SearchMemoryArgs(
            query='some topic',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            await self._search_memory_tool(args)

        call_kwargs = mock_client.search.call_args
        body = call_kwargs.kwargs.get('body') or call_kwargs[1].get('body')
        assert body['sort'] == [{'_score': {'order': 'desc'}}]


class TestDeleteMemoryTool:
    """Tests for delete_memory_tool function."""

    def setup_method(self):
        """Set up delete_memory_tool for testing."""
        from tools.memory_tools import DeleteMemoryArgs, delete_memory_tool

        self._delete_memory_tool = delete_memory_tool
        self.DeleteMemoryArgs = DeleteMemoryArgs

    @pytest.mark.asyncio
    async def test_delete_memory_success(self):
        """Test successful memory deletion."""
        mock_client = AsyncMock()
        mock_client.delete.return_value = {'result': 'deleted'}
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        args = self.DeleteMemoryArgs(
            memory_id='mem-to-delete',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._delete_memory_tool(args)

        assert len(result) == 1
        assert 'mem-to-delete' in result[0]['text']
        assert 'deleted' in result[0]['text']

    @pytest.mark.asyncio
    async def test_delete_memory_error_handling(self):
        """Test error handling when delete fails."""
        mock_client = AsyncMock()
        mock_client.delete.side_effect = Exception('Document not found')
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        args = self.DeleteMemoryArgs(
            memory_id='nonexistent',
            opensearch_cluster_name='',
        )

        with patch('opensearch.client.get_opensearch_client', return_value=mock_client):
            result = await self._delete_memory_tool(args)

        assert 'Error' in result[0]['text']


class TestHelperFunctions:
    """Tests for helper/utility functions."""

    def test_get_memory_index_name_default(self):
        """Test default index name."""
        with patch.dict(os.environ, {}, clear=True):
            from tools.memory_tools import _get_memory_index_name

            assert _get_memory_index_name() == 'agent-memory'

    def test_get_memory_index_name_custom(self):
        """Test custom index name from env."""
        with patch.dict(os.environ, {'MEMORY_INDEX_NAME': 'my-memories'}):
            from tools.memory_tools import _get_memory_index_name

            assert _get_memory_index_name() == 'my-memories'

    def test_is_serverless_aoss_url(self):
        """Test AOSS URL detection."""
        from tools.memory_tools import _is_serverless

        assert _is_serverless('https://abc123.us-east-1.aoss.amazonaws.com') is True
        assert _is_serverless('https://search-domain.us-east-1.es.amazonaws.com') is False
        assert _is_serverless('http://localhost:9200') is False
        assert _is_serverless(None) is False
        assert _is_serverless('') is False
        # A spoofed suffix host must not be misclassified as AOSS.
        assert _is_serverless('https://abc.aoss.amazonaws.com.attacker.example') is False

    def test_domain_classification_rejects_spoofed_suffix(self):
        """'...es.amazonaws.com.evil.com' must not parse as an AWS domain."""
        from tools.memory_tools import _get_domain_name_from_url

        with patch.dict(os.environ, {}, clear=True):
            spoof = 'https://search-x-abc123def456.us-east-1.es.amazonaws.com.attacker.example'
            assert _get_domain_name_from_url(spoof) is None

    def test_collection_classification_rejects_spoofed_suffix(self):
        """'...aoss.amazonaws.com.evil.com' must not parse as an AOSS host."""
        from tools.memory_tools import _get_collection_id_from_url

        with patch.dict(os.environ, {}, clear=True):
            spoof = 'https://abc123def.us-east-1.aoss.amazonaws.com.attacker.example'
            assert _get_collection_id_from_url(spoof) is None

    def test_control_plane_env_override_wins(self):
        """The operator env override is authoritative for the control-plane target."""
        from tools.memory_tools import (
            _get_collection_id_from_url,
            _get_domain_name_from_url,
        )

        with patch.dict(os.environ, {'AWS_OPENSEARCH_COLLECTION_ID': 'op-col'}):
            assert _get_collection_id_from_url('https://x.aoss.amazonaws.com') == 'op-col'
        with patch.dict(os.environ, {'AWS_OPENSEARCH_DOMAIN_NAME': 'op-domain'}):
            assert _get_domain_name_from_url('https://x.es.amazonaws.com') == 'op-domain'

    def test_is_memory_enabled(self):
        """Test memory enabled check."""
        from tools.memory_tools import _is_memory_enabled

        with patch.dict(os.environ, {'MEMORY_TOOLS_ENABLED': 'true'}):
            assert _is_memory_enabled() is True

        with patch.dict(os.environ, {'MEMORY_TOOLS_ENABLED': 'TRUE'}):
            assert _is_memory_enabled() is True

        with patch.dict(os.environ, {'MEMORY_TOOLS_ENABLED': 'false'}):
            assert _is_memory_enabled() is False

        with patch.dict(os.environ, {}, clear=True):
            assert _is_memory_enabled() is False

    def test_get_collection_id_from_url(self):
        """Test AOSS collection ID extraction."""
        from tools.memory_tools import _get_collection_id_from_url

        assert (
            _get_collection_id_from_url('https://abc123def.us-east-1.aoss.amazonaws.com')
            == 'abc123def'
        )
        assert _get_collection_id_from_url('http://localhost:9200') is None

    def test_get_collection_id_from_env_override(self):
        """Test collection ID from env override."""
        from tools.memory_tools import _get_collection_id_from_url

        with patch.dict(os.environ, {'AWS_OPENSEARCH_COLLECTION_ID': 'override-id'}):
            assert (
                _get_collection_id_from_url('https://abc.us-east-1.aoss.amazonaws.com')
                == 'override-id'
            )

    def test_get_domain_name_from_url(self):
        """Test domain name extraction from managed domain URL."""
        from tools.memory_tools import _get_domain_name_from_url

        url = 'https://search-my-domain-abc123def456.us-east-1.es.amazonaws.com'
        assert _get_domain_name_from_url(url) == 'my-domain'

    def test_get_domain_name_from_env_override(self):
        """Test domain name from env override."""
        from tools.memory_tools import _get_domain_name_from_url

        with patch.dict(os.environ, {'AWS_OPENSEARCH_DOMAIN_NAME': 'custom-domain'}):
            assert _get_domain_name_from_url('http://localhost:9200') == 'custom-domain'

    def test_get_caller_principal_arn_assumed_role(self):
        """Test STS assumed-role ARN conversion to IAM role ARN."""
        from tools.memory_tools import _get_caller_principal_arn

        mock_session = Mock()
        mock_sts = Mock()
        mock_session.client.return_value = mock_sts
        mock_sts.get_caller_identity.return_value = {
            'Arn': 'arn:aws:sts::123456789012:assumed-role/MyRole/session-name'
        }

        result = _get_caller_principal_arn(mock_session)
        assert result == 'arn:aws:iam::123456789012:role/MyRole'

    def test_get_caller_principal_arn_iam_user(self):
        """Test IAM user ARN is returned as-is."""
        from tools.memory_tools import _get_caller_principal_arn

        mock_session = Mock()
        mock_sts = Mock()
        mock_session.client.return_value = mock_sts
        mock_sts.get_caller_identity.return_value = {
            'Arn': 'arn:aws:iam::123456789012:user/my-user'
        }

        result = _get_caller_principal_arn(mock_session)
        assert result == 'arn:aws:iam::123456789012:user/my-user'


class TestWriteFilterBypass:
    """Tests for memory tools bypassing write filter."""

    def test_apply_write_filter_preserves_memory_tools(self):
        """Memory tools with bypass_write_filter should survive write filtering."""
        from tools.tool_filter import apply_write_filter

        registry = {
            'SaveMemoryTool': {
                'http_methods': 'GET, POST, PUT',
                'bypass_write_filter': True,
            },
            'DeleteMemoryTool': {
                'http_methods': 'GET, DELETE',
                'bypass_write_filter': True,
            },
            'SearchMemoryTool': {
                'http_methods': 'GET',
            },
            'SomeWriteTool': {
                'http_methods': 'POST',
            },
        }

        apply_write_filter(registry)

        assert 'SaveMemoryTool' in registry
        assert 'DeleteMemoryTool' in registry
        assert 'SearchMemoryTool' in registry
        assert 'SomeWriteTool' not in registry  # No GET, no bypass → removed


class TestEnsureMemoryIndexCreateIndex:
    """``_ensure_memory_index``'s boto3 ``create_index`` call, checked against botocore's model.

    Each test uses a real boto3 client (fake static keys) with ``botocore.stub.Stubber``:
    botocore validates the parameters against the installed service model before the stubbed
    reply is returned, and nothing is sent over the network.
    """

    REGION = 'eu-west-1'
    DOMAIN = 'agent-domain'
    COLLECTION_ID = 'k2x9memcoll'
    INDEX = 'agent-memory'

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        for name in (
            'OPENSEARCH_URL',
            'AWS_OPENSEARCH_SERVERLESS',
            'AWS_OPENSEARCH_COLLECTION_ID',
            'MEMORY_INDEX_NAME',
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('AWS_OPENSEARCH_DOMAIN_NAME', self.DOMAIN)

    def _stubbed(self, service):
        """A boto3 session whose ``client(service)`` is a stubbed real client.

        Returns the session, the activated stubber and the list of the parameters each
        ``create_index`` call was made with (recorded before botocore validates them).
        """
        import boto3
        from botocore.stub import Stubber

        session = boto3.Session(
            aws_access_key_id='testing',
            aws_secret_access_key='testing',
            region_name=self.REGION,
        )
        client = session.client(service, region_name=self.REGION)
        calls = []
        event_service = client.meta.service_model.service_id.hyphenize()
        client.meta.events.register(
            f'before-parameter-build.{event_service}.CreateIndex',
            lambda params, **kwargs: calls.append(dict(params)),
        )
        stubber = Stubber(client)
        stubber.activate()
        session.client = Mock(return_value=client)
        return session, stubber, calls

    async def _ensure(self, session):
        """Run ``_ensure_memory_index`` with the memory index missing and ``session``."""
        from tools.memory_tools import _ensure_memory_index
        from tools.tool_params import baseToolArgs

        os_client = AsyncMock()
        os_client.__aenter__ = AsyncMock(return_value=os_client)
        os_client.__aexit__ = AsyncMock(return_value=False)
        os_client.indices.exists = AsyncMock(return_value=False)
        args = baseToolArgs(opensearch_cluster_name='', aws_region=self.REGION)
        with (
            patch('opensearch.client.get_opensearch_client', return_value=os_client),
            patch('tools.memory_tools._get_boto3_session', return_value=session),
        ):
            return await _ensure_memory_index(args)

    def _domain_call(self):
        from tools.memory_tools import MEMORY_INDEX_SCHEMA

        return {
            'DomainName': self.DOMAIN,
            'IndexName': self.INDEX,
            'IndexSchema': MEMORY_INDEX_SCHEMA,
        }

    def test_stub_validates_parameters(self):
        """The stubbed client rejects the parameter names the API does not have."""
        from botocore.exceptions import ParamValidationError

        session, stubber, _ = self._stubbed('opensearch')
        stubber.add_response('create_index', {'Status': 'CREATED'})
        with pytest.raises(ParamValidationError):
            session.client('opensearch').create_index(
                domainName=self.DOMAIN, indexName=self.INDEX, indexSchema='{}'
            )

    async def test_managed_domain_create_index_validates_and_is_sent(self):
        """Managed domain: create_index passes botocore's validation and reaches the service.

        Before the fix, the call used domainName/indexName/indexSchema (a JSON string) and
        botocore raised ParamValidationError before sending it.
        """
        session, stubber, calls = self._stubbed('opensearch')
        stubber.add_response('create_index', {'Status': 'CREATED'})

        await self._ensure(session)

        # The reply is only returned once the call has passed validation.
        stubber.assert_no_pending_responses()
        assert calls == [self._domain_call()]

    @pytest.mark.parametrize(
        'code, message',
        [
            ('ResourceAlreadyExistsException', 'Index exists'),
            ('ValidationException', 'Index agent-memory already exists'),
        ],
        ids=['already_exists', 'already_exists_message'],
    )
    async def test_managed_domain_already_exists_is_swallowed(self, code, message):
        """Managed domain: an already-exists answer still counts as success."""
        session, stubber, calls = self._stubbed('opensearch')
        stubber.add_client_error('create_index', service_error_code=code, service_message=message)

        await self._ensure(session)

        stubber.assert_no_pending_responses()
        assert calls == [self._domain_call()]

    async def test_managed_domain_other_error_is_raised(self):
        """Managed domain: any other error from create_index is still raised."""
        from botocore.exceptions import ClientError

        session, stubber, calls = self._stubbed('opensearch')
        stubber.add_client_error(
            'create_index',
            service_error_code='ValidationException',
            service_message='Invalid index schema',
        )

        with pytest.raises(ClientError, match='Invalid index schema'):
            await self._ensure(session)

        assert calls == [self._domain_call()]

    async def test_serverless_create_index_is_unchanged(self, monkeypatch):
        """Serverless: create_index still sends id, indexName and the schema dict."""
        from tools.memory_tools import MEMORY_INDEX_SCHEMA

        monkeypatch.setenv('AWS_OPENSEARCH_SERVERLESS', 'true')
        monkeypatch.setenv('AWS_OPENSEARCH_COLLECTION_ID', self.COLLECTION_ID)
        session, stubber, calls = self._stubbed('opensearchserverless')
        stubber.add_response('create_index', {})

        with patch('tools.memory_tools._ensure_aoss_data_access_policy'):
            await self._ensure(session)

        stubber.assert_no_pending_responses()
        assert calls == [
            {
                'id': self.COLLECTION_ID,
                'indexName': self.INDEX,
                'indexSchema': MEMORY_INDEX_SCHEMA,
            }
        ]


class TestMemorySessionMissingProfile:
    """``_get_boto3_session``: a profile that was asked for but cannot be loaded fails.

    Before, the helper fell back to ``boto3.Session()``, so the memory index setup signed
    its AWS calls (data access policy, index creation) with the default credential chain
    instead of the profile asked for (per-call ``aws_profile``, ``--profile`` or
    ``AWS_PROFILE``).
    """

    MISSING = 'char-no-such-profile'

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        from mcp_server_opensearch.global_state import get_profile, set_profile

        for name in (
            'AWS_PROFILE',
            'OPENSEARCH_URL',
            'AWS_OPENSEARCH_SERVERLESS',
            'AWS_OPENSEARCH_COLLECTION_ID',
            'MEMORY_INDEX_NAME',
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('AWS_OPENSEARCH_DOMAIN_NAME', 'agent-domain')
        previous_profile = get_profile()
        set_profile('')
        yield
        set_profile(previous_profile)

    def _stub_sessions(self, error=None):
        """``boto3.Session`` stand-in: the default chain builds, a named profile raises."""
        from botocore.exceptions import ProfileNotFound

        default_session = Mock(name='default-chain-session', region_name='eu-west-1')

        def session(profile_name=None, **kwargs):
            if profile_name is None:
                return default_session
            if profile_name == 'char-a':
                return Mock(name='char-a-session', region_name='eu-west-1')
            raise error or ProfileNotFound(profile=profile_name)

        return Mock(side_effect=session), default_session

    @pytest.mark.parametrize('source', ['per_call', 'cli', 'aws_profile_env'])
    def test_missing_profile_raises_instead_of_default_chain(self, source, monkeypatch):
        from botocore.exceptions import ProfileNotFound
        from mcp_server_opensearch.global_state import set_profile
        from tools.memory_tools import _get_boto3_session

        override = None
        if source == 'per_call':
            override = self.MISSING
        elif source == 'cli':
            set_profile(self.MISSING)
        else:
            monkeypatch.setenv('AWS_PROFILE', self.MISSING)
        session_cls, _ = self._stub_sessions()

        with patch('boto3.Session', session_cls):
            with pytest.raises(ProfileNotFound) as excinfo:
                _get_boto3_session(override)

        # The error names the profile, and no bare session was built.
        assert str(excinfo.value) == f'The config profile ({self.MISSING}) could not be found'
        assert session_cls.call_args_list == [((), {'profile_name': self.MISSING})]

    def test_generic_session_error_names_profile(self):
        from opensearch.client import ProfileSessionError
        from tools.memory_tools import _get_boto3_session

        boto3_text = 'Unable to parse config file: /char/aws/config'
        session_cls, _ = self._stub_sessions(error=Exception(boto3_text))

        with patch('boto3.Session', session_cls):
            with pytest.raises(ProfileSessionError) as excinfo:
                _get_boto3_session(self.MISSING)

        assert str(excinfo.value) == (
            f"Failed to create boto3 session with profile '{self.MISSING}': {boto3_text}"
        )
        assert session_cls.call_args_list == [((), {'profile_name': self.MISSING})]

    def test_valid_profile_is_used(self):
        from tools.memory_tools import _get_boto3_session

        session_cls, _ = self._stub_sessions()

        with patch('boto3.Session', session_cls):
            session = _get_boto3_session('char-a')

        assert session._extract_mock_name() == 'char-a-session'

    def test_no_profile_keeps_default_chain(self):
        from tools.memory_tools import _get_boto3_session

        session_cls, default_session = self._stub_sessions()

        with patch('boto3.Session', session_cls):
            assert _get_boto3_session() is default_session

        assert session_cls.call_args_list == [((), {})]

    @pytest.mark.parametrize(
        'error, expected',
        [
            (None, f'The config profile ({MISSING}) could not be found'),
            (
                Exception('Unable to parse config file: /char/aws/config'),
                f"Failed to create boto3 session with profile '{MISSING}': "
                'Unable to parse config file: /char/aws/config',
            ),
        ],
        ids=['profile_not_found', 'generic_error'],
    )
    async def test_save_with_missing_per_call_profile_fails_without_aws_calls(
        self, error, expected
    ):
        """SaveMemoryTool: the error comes back through log_tool_error, nothing is sent."""
        from tools.memory_tools import SaveMemoryArgs, save_memory_tool
        from tools.tool_logging import log_tool_error

        os_client = AsyncMock()
        os_client.__aenter__ = AsyncMock(return_value=os_client)
        os_client.__aexit__ = AsyncMock(return_value=False)
        os_client.indices.exists = AsyncMock(return_value=False)
        session_cls, default_session = self._stub_sessions(error=error)
        args = SaveMemoryArgs(
            memory='User prefers vegetarian food',
            opensearch_cluster_name='',
            aws_profile=self.MISSING,
        )

        with (
            patch('opensearch.client.get_opensearch_client', return_value=os_client),
            patch('boto3.Session', session_cls),
            patch('tools.memory_tools.log_tool_error', wraps=log_tool_error) as logged,
        ):
            result = await save_memory_tool(args)

        assert result == [
            {'type': 'text', 'text': f'Error saving memory: {expected}', 'is_error': True}
        ]
        logged.assert_called_once()
        # No bare session, so no AWS client and no AWS call; the memory is not indexed.
        assert session_cls.call_args_list == [((), {'profile_name': self.MISSING})]
        default_session.client.assert_not_called()
        os_client.index.assert_not_called()


class TestAossPolicyDeletedBetweenReadAndUpdate:
    """``_ensure_aoss_data_access_policy`` when the policy goes away after it was read.

    Before the fix, ``update_access_policy`` answering ResourceNotFoundException was caught
    by the handler meant for the lookup, so a new policy was created for the caller alone and
    the principals read before were dropped without a word (13l). Now no policy is created:
    a warning names the policy and the save fails through ``log_tool_error``. A policy that
    is missing at the first read is still created for the caller, and a policy that does not
    list the caller is still updated.

    Each test uses real boto3 clients (fake static keys) with ``botocore.stub.Stubber``, so
    nothing is sent over the network.
    """

    REGION = 'eu-west-1'
    ACCOUNT = '123456789012'
    COLLECTION_ID = 'k2x9memcoll'
    COLLECTION_NAME = 'agent-memories'
    INDEX = 'agent-memory'
    POLICY = 'mcp-memory-access'
    POLICY_VERSION = 'MTU3NzgzNjgwMDAwMF8x'
    ROLE_ARN = f'arn:aws:iam::{ACCOUNT}:role/MemoryWriter'
    OTHER_ROLE_ARN = f'arn:aws:iam::{ACCOUNT}:role/SearchReader'

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        for name in ('OPENSEARCH_URL', 'AWS_OPENSEARCH_DOMAIN_NAME', 'MEMORY_INDEX_NAME'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('AWS_OPENSEARCH_SERVERLESS', 'true')
        monkeypatch.setenv('AWS_OPENSEARCH_COLLECTION_ID', self.COLLECTION_ID)

    def _stubbed(self):
        """A session whose sts and opensearchserverless clients are stubbed real clients.

        Returns the session, the aoss stubber and the aoss operations called, in order
        (recorded before botocore validates the parameters).
        """
        import boto3
        from botocore.stub import Stubber

        session = boto3.Session(
            aws_access_key_id='testing',
            aws_secret_access_key='testing',
            region_name=self.REGION,
        )
        sts = session.client('sts', region_name=self.REGION)
        aoss = session.client('opensearchserverless', region_name=self.REGION)
        operations = []
        aoss.meta.events.register(
            'before-parameter-build.opensearchserverless',
            lambda model, **kwargs: operations.append(model.name),
        )
        sts_stubber = Stubber(sts)
        sts_stubber.add_response(
            'get_caller_identity',
            {
                'UserId': 'AIDAFAKEID:unit',
                'Account': self.ACCOUNT,
                'Arn': f'arn:aws:sts::{self.ACCOUNT}:assumed-role/MemoryWriter/unit',
            },
        )
        sts_stubber.activate()
        aoss_stubber = Stubber(aoss)
        aoss_stubber.add_response(
            'batch_get_collection',
            {'collectionDetails': [{'id': self.COLLECTION_ID, 'name': self.COLLECTION_NAME}]},
        )
        aoss_stubber.activate()
        clients = {'sts': sts, 'opensearchserverless': aoss}
        session.client = Mock(side_effect=lambda service, **kwargs: clients[service])
        return session, aoss, aoss_stubber, operations

    def _policy(self, principals):
        return {
            'accessPolicyDetail': {
                'type': 'data',
                'name': self.POLICY,
                'policyVersion': self.POLICY_VERSION,
                'policy': [
                    {
                        'Rules': [
                            {
                                'Resource': [f'index/{self.COLLECTION_NAME}/*'],
                                'Permission': ['aoss:ReadDocument'],
                                'ResourceType': 'index',
                            }
                        ],
                        'Principal': principals,
                    }
                ],
            }
        }

    def _ensure_policy(self, session, aoss):
        from tools.memory_tools import _ensure_aoss_data_access_policy

        return _ensure_aoss_data_access_policy(
            session, aoss, self.COLLECTION_ID, self.REGION, self.INDEX
        )

    @pytest.mark.parametrize(
        'code, message',
        [
            ('ResourceNotFoundException', 'Policy not found'),
            ('ValidationException', 'ResourceNotFoundException: no data policy'),
        ],
        ids=['modeled', 'by_message'],
    )
    def test_policy_deleted_before_update_creates_no_policy(self, code, message, caplog):
        """13l race: the update answers not found; no caller-only policy, an error instead."""
        from tools.memory_tools import AccessPolicyDeletedError

        session, aoss, stubber, operations = self._stubbed()
        stubber.add_response('get_access_policy', self._policy([self.OTHER_ROLE_ARN]))
        stubber.add_client_error(
            'update_access_policy', service_error_code=code, service_message=message
        )

        with caplog.at_level('WARNING', logger='tools.memory_tools'):
            with pytest.raises(AccessPolicyDeletedError) as excinfo:
                self._ensure_policy(session, aoss)

        # No CreateAccessPolicy: the principals read before are not silently dropped.
        assert operations == ['BatchGetCollection', 'GetAccessPolicy', 'UpdateAccessPolicy']
        stubber.assert_no_pending_responses()
        assert f'"{self.POLICY}"' in str(excinfo.value)
        assert 'no new policy was created' in str(excinfo.value)
        warnings = [r for r in caplog.records if r.levelname == 'WARNING']
        assert len(warnings) == 1
        assert f'"{self.POLICY}"' in warnings[0].getMessage()

    async def test_save_fails_through_log_tool_error_when_policy_deleted(self):
        """13l race through SaveMemoryTool: is_error via log_tool_error, nothing created."""
        from tools.memory_tools import SaveMemoryArgs, save_memory_tool
        from tools.tool_logging import log_tool_error

        session, aoss, stubber, operations = self._stubbed()
        stubber.add_response('get_access_policy', self._policy([self.OTHER_ROLE_ARN]))
        stubber.add_client_error(
            'update_access_policy',
            service_error_code='ResourceNotFoundException',
            service_message='Policy not found',
        )
        os_client = AsyncMock()
        os_client.__aenter__ = AsyncMock(return_value=os_client)
        os_client.__aexit__ = AsyncMock(return_value=False)
        os_client.indices.exists = AsyncMock(return_value=False)
        args = SaveMemoryArgs(
            memory='User prefers vegetarian food',
            opensearch_cluster_name='',
            aws_region=self.REGION,
        )

        with (
            patch('opensearch.client.get_opensearch_client', return_value=os_client),
            patch('tools.memory_tools._get_boto3_session', return_value=session),
            patch('tools.memory_tools.log_tool_error', wraps=log_tool_error) as logged,
        ):
            result = await save_memory_tool(args)

        assert result == [
            {
                'type': 'text',
                'text': (
                    f'Error saving memory: AOSS data access policy "{self.POLICY}" was '
                    'deleted between its read and its update; no new policy was created. '
                    'Retry the call, or recreate the policy with the principals it needs.'
                ),
                'is_error': True,
            }
        ]
        logged.assert_called_once()
        # Neither a policy nor the index is created, and the memory is not indexed.
        assert operations == ['BatchGetCollection', 'GetAccessPolicy', 'UpdateAccessPolicy']
        os_client.index.assert_not_called()

    def test_policy_missing_at_first_read_is_created_for_caller(self):
        """Unchanged: no policy at the first read, so one is created for the caller."""
        session, aoss, stubber, operations = self._stubbed()
        stubber.add_client_error(
            'get_access_policy',
            service_error_code='ResourceNotFoundException',
            service_message='Policy not found',
        )
        stubber.add_response('create_access_policy', self._policy([self.ROLE_ARN]))

        self._ensure_policy(session, aoss)

        assert operations == ['BatchGetCollection', 'GetAccessPolicy', 'CreateAccessPolicy']
        stubber.assert_no_pending_responses()

    def test_policy_without_caller_is_updated(self):
        """Unchanged: the caller is added to the policy read, at its version; no create."""
        session, aoss, stubber, operations = self._stubbed()
        stubber.add_response('get_access_policy', self._policy([self.OTHER_ROLE_ARN]))
        expected_doc = self._policy([self.OTHER_ROLE_ARN, self.ROLE_ARN])
        stubber.add_response(
            'update_access_policy',
            expected_doc,
            {
                'type': 'data',
                'name': self.POLICY,
                'policyVersion': self.POLICY_VERSION,
                'policy': json.dumps(expected_doc['accessPolicyDetail']['policy']),
            },
        )

        self._ensure_policy(session, aoss)

        assert operations == ['BatchGetCollection', 'GetAccessPolicy', 'UpdateAccessPolicy']
        stubber.assert_no_pending_responses()

    def test_other_update_error_is_only_warned(self, caplog):
        """Unchanged: any other update error is a warning; no create, nothing raised."""
        session, aoss, stubber, operations = self._stubbed()
        stubber.add_response('get_access_policy', self._policy([self.OTHER_ROLE_ARN]))
        stubber.add_client_error(
            'update_access_policy',
            service_error_code='ConflictException',
            service_message='Policy version is stale',
        )

        with caplog.at_level('WARNING', logger='tools.memory_tools'):
            self._ensure_policy(session, aoss)

        assert operations == ['BatchGetCollection', 'GetAccessPolicy', 'UpdateAccessPolicy']
        assert [r.getMessage() for r in caplog.records if r.levelname == 'WARNING'] == [
            'Error checking AOSS data access policy: An error occurred (ConflictException) '
            'when calling the UpdateAccessPolicy operation: Policy version is stale'
        ]
