# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""MCP Apps (io.modelcontextprotocol/ui) views and structured result payloads."""

import copy
import json
import logging
import os
import re
import unicodedata
from functools import lru_cache
from importlib import resources
from typing import Any


logger = logging.getLogger(__name__)

APPS_ENABLED_ENV = 'OPENSEARCH_MCP_APPS_ENABLED'
STRUCTURED_CONTENT_VERSION = 1
STRUCTURED_CONTENT_MAX_BYTES = 1024 * 1024
STRUCTURED_CONTENT_MAX_ROWS = 500
STRUCTURED_CONTENT_MAX_COLUMNS = 100

OMITTED_TOO_LARGE = 'too_large'
OMITTED_UNSUPPORTED_FORMAT = 'unsupported_format'
OMITTED_ERROR = 'error'

# Never app-callable, even if a view were bound to them: they can reach any API path.
ALWAYS_MODEL_ONLY_TOOLS = frozenset({'GenericOpenSearchApiTool'})

# Kinds whose tools take the intent and suggestions presentation arguments.
PRESENTATION_KINDS: frozenset[str] = frozenset()
# Kinds whose tools take intent only.
INTENT_ONLY_KINDS: frozenset[str] = frozenset()
INTENT_MAX_CHARS = 2000
SUGGESTIONS_MAX_ITEMS = 3
SUGGESTION_MAX_CHARS = 120
PRESENTATION_PROPERTIES: dict[str, Any] = {
    'intent': {
        'type': 'string',
        'maxLength': INTENT_MAX_CHARS,
        'description': 'Optional. Why this query is being run, in one or two sentences. Shown '
        'above the result in hosts that render MCP Apps views. Does not change the query.',
    },
    'suggestions': {
        'type': 'array',
        'items': {'type': 'string', 'minLength': 1, 'maxLength': SUGGESTION_MAX_CHARS},
        'maxItems': SUGGESTIONS_MAX_ITEMS,
        'description': 'Optional. Up to 3 short next steps you plan to take after this '
        'query, shown as buttons in the results view; clicking one sends it as a user message.',
    },
}

# View URI -> name, title, description, scripts and clipboard. Static per build: hosts may
# prefetch and cache these, so no per-request data.
UI_RESOURCES: dict[str, dict[str, Any]] = {}

# View URI -> sentence appended to a bound tool's description for a client known to render views.
VIEW_NOTES: dict[str, str] = {}


def _append_sentence(description: str, sentence: str) -> str:
    stripped = description.rstrip()
    separator = ' ' if stripped.endswith(('.', '?', '!', ':')) else '. '
    return f'{stripped}{separator}{sentence}'


def view_description(tool_info: dict, known: bool) -> str:
    """Return the description listed when Apps apply; known is True when the client renders views.

    Descriptions customized through tool configuration are returned unchanged.
    """
    description = tool_info['description']
    if tool_info.get('description_customized') or not is_view_bound(tool_info):
        return description
    if known and tool_info.get('ui_resource_uri') in VIEW_NOTES:
        description = _append_sentence(description, VIEW_NOTES[tool_info['ui_resource_uri']])
    return description


def resource_meta(uri: str) -> dict:
    """Return the _meta for a UI resource list entry and its read content item."""
    ui: dict[str, Any] = {'prefersBorder': True}
    if UI_RESOURCES[uri].get('clipboard'):
        ui['permissions'] = {'clipboardWrite': {}}
    return {'ui': ui}


def apps_enabled() -> bool:
    """Return True when OPENSEARCH_MCP_APPS_ENABLED is set to true."""
    return os.getenv(APPS_ENABLED_ENV, '').strip().lower() == 'true'


@lru_cache(maxsize=None)
def load_ui_html(uri: str) -> str:
    """Assemble the packaged shell, shared CSS and the view's scripts into one HTML document."""
    spec = UI_RESOURCES[uri]
    ui = resources.files('tools.ui')
    shell = ui.joinpath('shell.html').read_text(encoding='utf-8')
    style = ui.joinpath('common.css').read_text(encoding='utf-8')
    script = '\n'.join(ui.joinpath(name).read_text(encoding='utf-8') for name in spec['scripts'])
    return (
        shell.replace('{{title}}', spec['title'])
        .replace('/*{{style}}*/', style)
        .replace('/*{{script}}*/', script)
    )


def bound_resource_uris(enabled_tools: dict) -> list[str]:
    """Return registered UI resource URIs bound to at least one enabled tool."""
    uris = []
    for tool_info in enabled_tools.values():
        uri = tool_info.get('ui_resource_uri')
        if uri in UI_RESOURCES and uri not in uris:
            uris.append(uri)
    return uris


def is_view_bound(tool_info: dict) -> bool:
    """Return True when the tool renders through a registered UI resource."""
    return tool_info.get('ui_resource_uri') in UI_RESOURCES and tool_info.get('ui_kind') in (
        VIEW_BUILDERS
    )


def is_app_callable(tool_key: str, tool_info: dict) -> bool:
    """Return True when a view calls this tool back (refresh, paging, re-run)."""
    read_only = getattr(tool_info.get('annotations'), 'read_only_hint', None) is True
    return (
        is_view_bound(tool_info)
        and read_only
        and tool_info.get('ui_app_callable') is True
        and tool_key not in ALWAYS_MODEL_ONLY_TOOLS
    )


def tool_ui_meta(tool_key: str, tool_info: dict) -> dict:
    """Return the _meta.ui entry for a tool in tools/list when Apps are active."""
    ui: dict[str, Any] = {}
    if is_view_bound(tool_info):
        ui['resourceUri'] = tool_info['ui_resource_uri']
    ui['visibility'] = ['model', 'app'] if is_app_callable(tool_key, tool_info) else ['model']
    return ui


def takes_presentation_args(tool_info: dict) -> bool:
    """Return True when the tool's view shows intent (and, for query views, suggestions)."""
    return is_view_bound(tool_info) and tool_info.get('ui_kind') in (
        PRESENTATION_KINDS | INTENT_ONLY_KINDS
    )


def takes_suggestions(tool_info: dict) -> bool:
    """Return True when the tool's view also shows suggestions."""
    return tool_info.get('ui_kind') in PRESENTATION_KINDS


def view_input_schema(input_schema: dict, suggestions: bool = True) -> dict:
    """Return the input schema with the optional view presentation arguments added."""
    schema = copy.deepcopy(input_schema)
    props = copy.deepcopy(PRESENTATION_PROPERTIES)
    if not suggestions:
        props.pop('suggestions')
    schema.setdefault('properties', {}).update(props)
    return schema


# The RGI subdivision flags (England, Scotland, Wales): black flag, tag letters, cancel tag.
_SUBDIVISION_FLAGS = re.compile(
    '|'.join(
        '\U0001f3f4' + ''.join(chr(0xE0000 + ord(c)) for c in code) + '\U000e007f'
        for code in ('gbeng', 'gbsct', 'gbwls')
    )
)
_ZWJ, _ZWNJ = '\u200d', '\u200c'
_VS15, _VS16 = '\ufe0e', '\ufe0f'
_KEYCAP_BASES, _KEYCAP = '0123456789#*', '\u20e3'
# Scripts with a virama whose Unicode name is two words; the rest are one word.
_TWO_WORD_VIRAMA_SCRIPTS = frozenset(
    {
        'DIVES AKURU',
        'GUNJALA GONDI',
        'MASARAM GONDI',
        'MEETEI MAYEK',
        'SYLOTI NAGRI',
        'TAI THAM',
        'ZANABAZAR SQUARE',
    }
)
# Default_Ignorable_Code_Point (Unicode 17, including unassigned code points) except ZWNJ, ZWJ,
# VS15 and VS16, which _has_control_chars allows only in context.
_INVISIBLE = re.compile(
    '[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b\u200e\u200f\u202a-\u202e'
    '\u2060-\u206f\u3164\ufe00-\ufe0d\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3'
    '\U0001d173-\U0001d17a\U000e0000-\U000e0fff]'
)
# Extended_Pictographic (Unicode 17, including reserved emoji ranges), the set JavaScript's
# \p{Extended_Pictographic} matches, so the server and the views agree on emoji.
_EXTENDED_PICTOGRAPHIC = re.compile(
    '[\u00a9\u00ae\u203c\u2049\u2122\u2139\u2194-\u2199\u21a9\u21aa\u231a\u231b\u2328\u23cf'
    '\u23e9-\u23f3\u23f8-\u23fa\u24c2\u25aa\u25ab\u25b6\u25c0\u25fb-\u25fe\u2600-\u2604\u260e'
    '\u2611\u2614\u2615\u2618\u261d\u2620\u2622\u2623\u2626\u262a\u262e\u262f\u2638-\u263a\u2640'
    '\u2642\u2648-\u2653\u265f\u2660\u2663\u2665\u2666\u2668\u267b\u267e\u267f\u2692-\u2697\u2699'
    '\u269b\u269c\u26a0\u26a1\u26a7\u26aa\u26ab\u26b0\u26b1\u26bd\u26be\u26c4\u26c5\u26c8'
    '\u26ce\u26cf\u26d1\u26d3\u26d4\u26e9\u26ea\u26f0-\u26f5\u26f7-\u26fa\u26fd\u2702\u2705'
    '\u2708-\u270d\u270f\u2712\u2714\u2716\u271d\u2721\u2728\u2733\u2734\u2744\u2747\u274c\u274e'
    '\u2753-\u2755\u2757\u2763\u2764\u2795-\u2797\u27a1\u27b0\u27bf\u2934\u2935\u2b05-\u2b07'
    '\u2b1b\u2b1c\u2b50\u2b55\u3030\u303d\u3297\u3299\U0001f004\U0001f02c-\U0001f02f'
    '\U0001f094-\U0001f09f\U0001f0af\U0001f0b0\U0001f0c0\U0001f0cf\U0001f0d0\U0001f0f6-\U0001f0ff'
    '\U0001f170\U0001f171\U0001f17e\U0001f17f\U0001f18e\U0001f191-\U0001f19a\U0001f1ae-\U0001f1e5'
    '\U0001f201-\U0001f20f\U0001f21a\U0001f22f\U0001f232-\U0001f23a\U0001f23c-\U0001f23f'
    '\U0001f249-\U0001f25f\U0001f266-\U0001f321\U0001f324-\U0001f393\U0001f396\U0001f397'
    '\U0001f399-\U0001f39b\U0001f39e-\U0001f3f0\U0001f3f3-\U0001f3f5\U0001f3f7-\U0001f3fa'
    '\U0001f400-\U0001f4fd\U0001f4ff-\U0001f53d\U0001f549-\U0001f54e\U0001f550-\U0001f567'
    '\U0001f56f\U0001f570\U0001f573-\U0001f57a\U0001f587\U0001f58a-\U0001f58d\U0001f590'
    '\U0001f595\U0001f596\U0001f5a4\U0001f5a5\U0001f5a8\U0001f5b1\U0001f5b2\U0001f5bc'
    '\U0001f5c2-\U0001f5c4\U0001f5d1-\U0001f5d3\U0001f5dc-\U0001f5de\U0001f5e1\U0001f5e3\U0001f5e8'
    '\U0001f5ef\U0001f5f3\U0001f5fa-\U0001f64f\U0001f680-\U0001f6c5\U0001f6cb-\U0001f6d2'
    '\U0001f6d5-\U0001f6e5\U0001f6e9\U0001f6eb-\U0001f6f0\U0001f6f3-\U0001f6ff'
    '\U0001f7da-\U0001f7ff\U0001f80c-\U0001f80f\U0001f848-\U0001f84f\U0001f85a-\U0001f85f'
    '\U0001f888-\U0001f88f\U0001f8ae\U0001f8af\U0001f8bc-\U0001f8bf\U0001f8c2-\U0001f8cf'
    '\U0001f8d9-\U0001f8ff\U0001f90c-\U0001f93a\U0001f93c-\U0001f945\U0001f947-\U0001f9ff'
    '\U0001fa58-\U0001fa5f\U0001fa6e-\U0001faff\U0001fc00-\U0001fffd]'
)


def _is_pictographic(ch: str) -> bool:
    return _EXTENDED_PICTOGRAPHIC.match(ch) is not None


def _is_emoji_joiner(text: str, i: int) -> bool:
    # A ZWJ joins two pictographs; the left one may carry VS16 or a skin-tone modifier.
    before = i - 1
    if before > 0 and (text[before] == _VS16 or '\U0001f3fb' <= text[before] <= '\U0001f3ff'):
        before -= 1
    return (
        before >= 0
        and i + 1 < len(text)
        and _is_pictographic(text[before])
        and _is_pictographic(text[i + 1])
    )


def _virama_script(ch: str) -> str:
    # The script a virama belongs to, read from the start of its Unicode name.
    words = unicodedata.name(ch).split()
    two = ' '.join(words[:2])
    return two if two in _TWO_WORD_VIRAMA_SCRIPTS else words[0]


def _is_virama_joiner(text: str, i: int) -> bool:
    # A ZWJ or ZWNJ right after a virama (combining class 9), before a letter of its script.
    if i == 0 or i + 1 >= len(text) or unicodedata.combining(text[i - 1]) != 9:
        return False
    letter = text[i + 1]
    return unicodedata.category(letter).startswith('L') and unicodedata.name(
        letter, ''
    ).startswith(_virama_script(text[i - 1]) + ' ')


def _is_keycap_selector(text: str, i: int) -> bool:
    return i > 0 and text[i - 1] in _KEYCAP_BASES and text[i + 1 : i + 2] == _KEYCAP


def _has_control_chars(text: str, allowed: str = '') -> bool:
    # Rejects control, format (bidi, zero-width, tags) and invisible characters. Allowed:
    # a ZWJ between pictographs, a ZWJ or ZWNJ in an Indic conjunct, VS15/VS16 right after
    # a pictograph, VS16 in a keycap, and the three subdivision flags.
    text = _SUBDIVISION_FLAGS.sub('\U0001f3f4', text)
    if _INVISIBLE.search(text):
        return True
    for i, ch in enumerate(text):
        if ch in allowed:
            continue
        if ch == _ZWJ:
            if not (_is_emoji_joiner(text, i) or _is_virama_joiner(text, i)):
                return True
        elif ch == _ZWNJ:
            if not _is_virama_joiner(text, i):
                return True
        elif ch in (_VS15, _VS16):
            if not (
                (i > 0 and _is_pictographic(text[i - 1]))
                or (ch == _VS16 and _is_keycap_selector(text, i))
            ):
                return True
        elif unicodedata.category(ch) in ('Cc', 'Cf'):
            return True
    return False


def split_presentation_args(
    arguments: dict, suggestions_allowed: bool = True
) -> tuple[dict, dict]:
    """Remove and validate intent/suggestions; return (tool arguments, presentation).

    Without `suggestions_allowed`, only intent is taken; a suggestions argument is left for the
    tool's own argument model, which ignores it.
    """
    args = dict(arguments)
    presentation: dict[str, Any] = {}
    intent = args.pop('intent', None)
    suggestions = args.pop('suggestions', None) if suggestions_allowed else None
    if intent is not None:
        if (
            not isinstance(intent, str)
            or len(intent) > INTENT_MAX_CHARS
            or _has_control_chars(intent, allowed='\n\t')
        ):
            raise ValueError(
                f"'intent' must be a string of at most {INTENT_MAX_CHARS} characters with no "
                'control characters, bidi controls or invisible characters; newlines, tabs and '
                'emoji are fine.'
            )
        if intent.strip():
            presentation['intent'] = intent
    if suggestions is not None:
        valid = (
            isinstance(suggestions, list)
            and len(suggestions) <= SUGGESTIONS_MAX_ITEMS
            and all(
                isinstance(s, str)
                and 0 < len(s.strip())
                and len(s) <= SUGGESTION_MAX_CHARS
                and not _has_control_chars(s)
                for s in suggestions
            )
        )
        if not valid:
            raise ValueError(
                f"'suggestions' must be a list of at most {SUGGESTIONS_MAX_ITEMS} non-empty "
                f'strings of at most {SUGGESTION_MAX_CHARS} characters each, with no control '
                'characters, bidi controls or invisible characters.'
            )
        if suggestions:
            presentation['suggestions'] = suggestions
    return args, presentation


def _structured(kind: str, cluster: str, columns: list, rows: list, meta: dict) -> dict:
    return {
        'kind': kind,
        'version': STRUCTURED_CONTENT_VERSION,
        'cluster': cluster or '',
        'columns': columns,
        'rows': rows,
        'meta': meta,
    }


def omitted_marker(kind: str, reason: str, size: int | None = None) -> dict:
    """Return the small payload that tells the view why the full result is not included."""
    marker: dict[str, Any] = {
        'kind': kind,
        'version': STRUCTURED_CONTENT_VERSION,
        'omitted': reason,
    }
    if size is not None:
        marker['bytes'] = size
    return marker


# Largest integer a JSON number keeps exactly in a JavaScript view (Number.MAX_SAFE_INTEGER).
MAX_SAFE_INTEGER = 2**53 - 1


def _exact_integers(value: Any, path: str, paths: list[str]) -> Any:
    """Return value with unsafe integers as decimal strings, adding each one's dotted path."""
    if isinstance(value, int) and not isinstance(value, bool):
        if abs(value) > MAX_SAFE_INTEGER:
            if path not in paths:
                paths.append(path)
            return str(value)
        return value
    if isinstance(value, dict):
        return {k: _exact_integers(v, f'{path}.{k}', paths) for k, v in value.items()}
    if isinstance(value, list):
        return [_exact_integers(v, path, paths) for v in value]
    return value


def _exact_rows(columns: list, rows: list) -> tuple[list, list[str]]:
    """Encode unsafe integers in rows; return the rows and the column paths that hold them."""
    paths: list[str] = []
    out = []
    for row in rows:
        if isinstance(row, list):
            tail = row[len(columns) :]
            row = [_exact_integers(v, str(c), paths) for c, v in zip(columns, row)] + tail
        out.append(row)
    return out, paths


# Builder kind -> builder(raw tool response, parsed tool args) returning a payload or None.
VIEW_BUILDERS: dict[str, Any] = {}


def _serialized_size(payload: Any) -> int:
    # UTF-8 bytes of compact JSON with raw non-ASCII: what stdio, SSE and pre-2026 HTTP send.
    return len(
        json.dumps(payload, default=str, ensure_ascii=False, separators=(',', ':')).encode(
            'utf-8', 'surrogatepass'
        )
    )


def _cap_table(columns: list, rows: list) -> tuple[list, list, bool]:
    truncated = False
    if len(rows) > STRUCTURED_CONTENT_MAX_ROWS:
        rows, truncated = rows[:STRUCTURED_CONTENT_MAX_ROWS], True
    if len(columns) > STRUCTURED_CONTENT_MAX_COLUMNS:
        columns = columns[:STRUCTURED_CONTENT_MAX_COLUMNS]
        rows = [row[:STRUCTURED_CONTENT_MAX_COLUMNS] for row in rows]
        truncated = True
    return columns, rows, truncated


def _too_large(payload: dict, size: int) -> dict:
    logger.info(f'Omitting structuredContent: {size} bytes exceeds cap')
    extra = {
        k: payload[k] for k in ('tool', 'refreshable', 'intent', 'suggestions') if k in payload
    }
    return {**omitted_marker(payload.get('kind', ''), OMITTED_TOO_LARGE, size), **extra}


def cap_structured_content(payload: dict) -> dict:
    """Apply the row, column and byte caps; halve the largest table to fit, else too_large."""
    has_rows = 'omitted' not in payload and isinstance(payload.get('rows'), list)
    if has_rows:
        payload = dict(payload)
        meta = dict(payload.get('meta') or {})
        original_rows, original_columns = len(payload['rows']), len(payload.get('columns') or [])
        columns, rows, truncated = _cap_table(payload.get('columns') or [], payload['rows'])
        if isinstance(meta.get('column_types'), list):
            meta['column_types'] = meta['column_types'][:STRUCTURED_CONTENT_MAX_COLUMNS]
        tables = []
        for table in meta.get('aggregations') or []:
            t_cols, t_rows, t_trunc = _cap_table(table['columns'], table['rows'])
            capped = {**table, 'columns': t_cols, 'rows': t_rows}
            if t_trunc:
                capped['truncated'] = True
            if len(t_rows) < len(table['rows']):
                capped['row_count'] = len(table['rows'])
            if len(t_cols) < len(table['columns']):
                capped['column_count'] = len(table['columns'])
            tables.append(capped)
        if tables:
            meta['aggregations'] = tables
        payload.update(columns=columns, rows=rows)
        size = _serialized_size({**payload, 'meta': meta})
        # Halve whichever table is largest, hits or an aggregation, until the payload fits.
        while size > STRUCTURED_CONTENT_MAX_BYTES:
            candidates = [t for t in [payload, *tables] if t['rows']]
            if not candidates:
                break
            target = max(candidates, key=lambda t: _serialized_size(t['rows']))
            if target is payload:
                truncated = True
            else:
                target.setdefault('row_count', len(target['rows']))
                target['truncated'] = True
            target['rows'] = target['rows'][: len(target['rows']) // 2]
            size = _serialized_size({**payload, 'meta': meta})
        if truncated:
            # Name only the dimensions that were cut, as aggregation tables do.
            meta['truncated'] = True
            if len(payload['rows']) < original_rows:
                meta['row_count'] = original_rows
            if len(payload['columns']) < original_columns:
                meta['column_count'] = original_columns
        if meta or 'meta' in payload:
            payload['meta'] = meta
    size = _serialized_size(payload)
    if size > STRUCTURED_CONTENT_MAX_BYTES:
        return _too_large(payload, size)
    return payload


def finalize_view_payload(
    structured: dict | None,
    kind: str,
    tool_name: str,
    presentation: dict,
    is_error: bool,
    refreshable: bool = False,
) -> dict:
    """Return the structuredContent for a view-bound tool call: payload or omitted marker."""
    if is_error:
        payload = omitted_marker(kind, OMITTED_ERROR)
    elif structured is None:
        payload = omitted_marker(kind, OMITTED_UNSUPPORTED_FORMAT)
    else:
        payload = dict(structured)
    payload['tool'] = tool_name
    if refreshable:
        payload['refreshable'] = True
    payload.update(presentation)
    return cap_structured_content(payload)


def view_structured_content(
    tool_key: str,
    tool_info: dict,
    tool_name: str,
    items: list,
    args: Any,
    presentation: dict,
    is_error: bool,
) -> dict:
    """Build the structuredContent for a view-bound tool from its raw response.

    A builder failure never fails the tool call: the view gets an unsupported_format marker.
    """
    kind = tool_info['ui_kind']
    refreshable = is_app_callable(tool_key, tool_info)
    structured = None
    if not is_error:
        try:
            first = items[0] if items else None
            raw = first.get('view_data') if isinstance(first, dict) else None
            structured = VIEW_BUILDERS[kind](raw, args) if raw is not None else None
        except Exception as e:
            logger.warning(f'Could not build the {kind} view payload: {type(e).__name__}: {e}')
            structured = None
    try:
        return finalize_view_payload(
            structured, kind, tool_name, presentation, is_error, refreshable
        )
    except Exception as e:
        logger.warning(f'Could not finalize the {kind} view payload: {type(e).__name__}: {e}')
        return {
            **omitted_marker(kind, OMITTED_UNSUPPORTED_FORMAT),
            'tool': tool_name,
            **presentation,
        }
