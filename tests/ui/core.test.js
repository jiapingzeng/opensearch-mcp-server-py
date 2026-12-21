// Copyright OpenSearch Contributors
// SPDX-License-Identifier: Apache-2.0

// Tests for the shared view runtime in src/tools/ui (common.js, table.js, charts.js, tree.js),
// through the test-only rows view in fixtures/. Run with `npm ci && npm test` in this directory,
// or through tests/ui/test_views_js.py under pytest.
'use strict';
const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const { VIEWS, TEST_VIEWS, read, assemble, flush, plain, load, openView, copied, headerNames, columnCells, ERRORS } = require('./helpers');

const INPUT = { opensearch_cluster_name: 'c1', index: 'logs', intent: 'Why.', suggestions: ['Next step'] };
function rowsResult(extra = {}) {
  return {
    content: [{ type: 'text', text: 'rows' }],
    structuredContent: {
      kind: 'test_rows', version: 1, cluster: 'c1', tool: 'RowsTool', refreshable: true,
      columns: ['_index', '_id', 'service'], rows: [['logs', 'd1', 'checkout'], ['logs', 'd2', 'search']],
      meta: {}, intent: 'Why.', suggestions: ['Next step'], ...extra,
    },
  };
}

describe('assembled views', () => {
  for (const view of [...Object.keys(VIEWS), ...Object.keys(TEST_VIEWS)]) {
    test(`${view} has exactly one </script>`, () => {
      assert.equal(assemble(view).split('</script>').length - 1, 1);
    });
  }
});

describe('pure functions', () => {
  const { window: w } = load('rows', { assembled: false });

  test('csvCell escapes formula prefixes in strings only', () => {
    assert.equal(w.csvCell('=SUM(A1)'), "'=SUM(A1)");
    assert.equal(w.csvCell('+1'), "'+1");
    assert.equal(w.csvCell('-1'), "'-1");
    assert.equal(w.csvCell('@cmd'), "'@cmd");
    assert.equal(w.csvCell('\tx'), "'\tx");
    assert.equal(w.csvCell('\rx'), "\"'\rx\"");
    assert.equal(w.csvCell(-1), '-1');
    assert.equal(w.csvCell('a,b'), '"a,b"');
    assert.equal(w.csvCell('say "hi"'), '"say ""hi"""');
    assert.equal(w.csvCell(' padded'), '" padded"');
    assert.equal(w.csvCell(null), '');
    assert.equal(w.csvCell({ a: 1 }), '"{""a"":1}"');
    assert.equal(w.toCsv(['a', '=b'], [0, 1], [['=1', 2]]), "a,'=b\r\n'=1,2\r\n");
  });

  test('full-width formula characters are neutralized', () => {
    for (const c of ['\uff1d', '\uff0b', '\uff0d', '\uff20']) assert.equal(w.csvCell(c + '1+1'), "'" + c + '1+1');
    assert.equal(w.csvCell('a\uff1d'), 'a\uff1d');
  });

  test('a digit string in a non-numeric column stays text', () => {
    assert.equal(w.formatCell('9007199254740993', 'string'), '9007199254740993');
    assert.equal(w.csvCell('-5', 'keyword'), "'-5");
    assert.equal(w.csvCell('-5', 'long'), '-5');
  });

  test('valueKey keeps types and full values apart', () => {
    assert.notEqual(w.valueKey(1), w.valueKey('1'));
    assert.notEqual(w.valueKey(null), w.valueKey('null'));
    assert.equal(w.valueKey(undefined), w.valueKey(null));
    const long = 'x'.repeat(200);
    assert.notEqual(w.valueKey(long + 'a'), w.valueKey(long + 'b'));
    assert.notEqual(w.valueKey({ a: 1 }), w.valueKey('{"a":1}'));
  });

  test('chipColumns picks low-cardinality scalar columns', () => {
    const rows = [[1, 'a', { o: 1 }, 'u1'], ['1', 'a', { o: 2 }, 'u2'], [1, 'b', { o: 3 }, 'u3'], [null, 'b', { o: 4 }, 'u4']];
    const groups = plain(w.chipColumns(['n', 's', 'obj', 'uniq'], rows));
    assert.deepEqual(groups.map((g) => g.name), ['n', 's']);
    const n = groups[0];
    assert.deepEqual(n.keys, ['number:1', 'string:1', 'null:']);
    assert.equal(n.counts['number:1'], 2);
    assert.equal(n.labels['null:'], '(null)');
    assert.deepEqual(plain(w.chipColumns(['n', 's'], rows, ['n'])).map((g) => g.name), ['s']);
    assert.deepEqual(plain(w.chipColumns(['a'], [['x'], ['y']])), []);
    const many = Array.from({ length: 20 }, (_, i) => [String(i % 9)]);
    assert.deepEqual(plain(w.chipColumns(['nine'], many)), []);
    const four = Array.from({ length: 6 }, () => ['a', 'b', 'c', 'd']);
    four[0] = ['z', 'y', 'x', 'w'];
    assert.equal(w.chipColumns(['p', 'q', 'r', 's'], four).length, 3);
  });

  const ppl = (columns, rows) => ({ kind: 'ppl_rows', columns, rows });
  test('timeSeriesSpec detects a time column plus numbers', () => {
    const rows = [[3, '2026-11-01 00:00:00'], [5, '2026-11-01 01:00:00']];
    assert.deepEqual(plain(w.timeSeriesSpec(ppl(['count()', 'span'], rows), ['bigint', 'timestamp'])), { time: 1, values: [0], category: -1 });
    const split = [[3, '2026-11-01 00:00:00', 'a'], [5, '2026-11-01 01:00:00', 'b']];
    assert.equal(w.timeSeriesSpec(ppl(['c', 't', 'svc'], split), ['bigint', 'timestamp', 'string']).category, 2);
    const nine = Array.from({ length: 9 }, (_, i) => [i, '2026-11-01 0' + i + ':00:00', 's' + i]);
    assert.deepEqual(plain(w.timeSeriesSpec(ppl(['c', 't', 'svc'], nine), ['bigint', 'timestamp', 'string'])), { time: 1, values: [0], category: 2 });
    assert.equal(w.timeSeriesSpec(ppl(['a', 'b', 't', 'svc'], [[1, 2, '2026-11-01 00:00:00', 'x'], [1, 2, '2026-11-01 01:00:00', 'y']]), ['bigint', 'bigint', 'timestamp', 'string']), null);
    assert.equal(w.timeSeriesSpec(ppl(['c', 't'], [[1, 'not a time'], [2, 'x']]), ['bigint', 'timestamp']), null);
    assert.equal(w.timeSeriesSpec({ ...ppl(['count()', 'span'], rows), kind: 'search_hits' }, ['bigint', 'timestamp']), null);
    assert.equal(w.timeSeriesSpec(ppl(['count()', 'span'], rows.slice(0, 1)), ['bigint', 'timestamp']), null);
  });

  test('barSpec needs exactly one numeric and one label column', () => {
    const rows = [[3, 'checkout'], [2, 'search']];
    assert.deepEqual(plain(w.barSpec(ppl(['count()', 'service'], rows), ['bigint', 'string'])), { value: 0, label: 1 });
    assert.deepEqual(plain(w.barSpec(ppl(['service', 'count()'], rows.map((r) => [r[1], r[0]])), ['string', 'bigint'])), { value: 1, label: 0 });
    assert.equal(w.barSpec(ppl(['a', 'b'], [[1, 2]]), ['bigint', 'bigint']), null);
    assert.equal(w.barSpec(ppl(['a', 'b', 'c'], [[1, 'x', 2]]), ['bigint', 'string', 'bigint']), null);
    assert.equal(w.barSpec(ppl(['a', 'b'], [['3', 'x']]), ['bigint', 'string']), null);
    assert.equal(w.barSpec(ppl(['count()', 'service'], []), ['bigint', 'string']), null);
    assert.deepEqual(plain(w.columnTypes(['a', 'b', 'c'], [[1, 'x', null]], ['LONG'])), ['long', 'string', 'string']);
  });

  test('explicitSort finds a sort, top or rare after the last stats', () => {
    assert.equal(w.explicitSort('source=x | sort a | stats count() by b'), false);
    assert.equal(w.explicitSort('source=x | stats count() by b | sort - `count()`'), true);
    assert.equal(w.explicitSort('source=x | sort a | head 5'), true);
    assert.equal(w.explicitSort('source=x | top 3 service'), true);
    assert.equal(w.explicitSort('source=x | rare service'), true);
    assert.equal(w.explicitSort('source=x | rare service | stats count() by service'), false);
  });

  test('truncateUtf8 cuts on character boundaries within the byte budget', () => {
    const accented = w.truncateUtf8('\u00e9'.repeat(1000), 1024);
    assert.ok(Buffer.byteLength(accented) <= 1024 && accented.endsWith('\u2026'));
    assert.equal(w.utf8Length(accented), Buffer.byteLength(accented));
    const emoji = w.truncateUtf8('\u{1F600}'.repeat(400), 1024);
    assert.ok(Buffer.byteLength(emoji) <= 1024 && !/[\ud800-\udbff]\u2026$/.test(emoji));
    assert.equal(w.truncateUtf8('short', 1024), 'short');
  });
});

describe('ui/initialize exchange', () => {
  test('sends ui/initialize first, then initialized and size after the reply', async () => {
    const v = load('rows');
    await flush();
    assert.equal(v.sent.length, 1);
    const init = v.sent[0];
    assert.equal(init.method, 'ui/initialize');
    assert.deepEqual(init.params, {
      appInfo: { name: 'opensearch-test-rows', version: '3' },
      appCapabilities: { availableDisplayModes: ['inline', 'fullscreen'] },
      protocolVersion: '2026-01-26',
    });
    await v.reply('ui/initialize', { protocolVersion: '2026-01-26', hostCapabilities: {}, hostContext: { theme: 'dark', displayMode: 'inline' } });
    assert.deepEqual(v.sent.slice(1).map((m) => m.method), ['ui/notifications/initialized', 'ui/notifications/size-changed']);
    assert.equal(v.doc.documentElement.dataset.theme, 'dark');
  });

  test('a failed handshake is shown in the view', async () => {
    const v = load('rows');
    v.deliver({ id: v.request('ui/initialize').id, error: { code: -32603, message: 'nope' } });
    await flush();
    assert.match(v.doc.getElementById('app').textContent, /Host handshake failed: nope/);
    assert.equal(v.sent.length, 1);
  });

  test('answers ping and rejects unknown host requests', async () => {
    const v = await openView('rows', {});
    v.deliver({ id: 'p1', method: 'ping' });
    v.deliver({ id: 'u1', method: 'ui/unknown' });
    assert.deepEqual(v.sent.slice(-2), [
      { jsonrpc: '2.0', id: 'p1', result: {} },
      { jsonrpc: '2.0', id: 'u1', error: { code: -32601, message: 'Method not found' } },
    ]);
  });

  test('data-theme follows the host theme and is removed when the host sends none', async () => {
    const v = load('rows');
    await v.reply('ui/initialize', { protocolVersion: '2026-01-26', hostCapabilities: {}, hostContext: {} });
    const root = v.doc.documentElement;
    assert.equal('theme' in root.dataset, false);
    v.deliver({ method: 'ui/notifications/host-context-changed', params: { theme: 'dark' } });
    assert.equal(root.dataset.theme, 'dark');
    assert.equal(root.style.colorScheme, 'dark');
    v.deliver({ method: 'ui/notifications/host-context-changed', params: { theme: 'sepia' } });
    assert.equal('theme' in root.dataset, false);
    assert.equal(root.style.colorScheme, '');
  });

  test('fullscreen appears only when the host offers it and toggles the display mode', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult());
    const btn = v.doc.querySelector('button.fullscreen');
    assert.equal(btn.hidden, true);
    v.deliver({ method: 'ui/notifications/host-context-changed', params: { availableDisplayModes: ['inline', 'fullscreen'] } });
    assert.equal(btn.hidden, false);
    assert.equal(btn.getAttribute('aria-label'), 'Fullscreen');
    btn.click();
    assert.deepEqual(v.request('ui/request-display-mode').params, { mode: 'fullscreen' });
    await v.reply('ui/request-display-mode', { mode: 'fullscreen' });
    assert.equal(btn.getAttribute('aria-label'), 'Exit fullscreen');
    assert.equal(v.doc.documentElement.dataset.displayMode, 'fullscreen');
  });
});

describe('payload envelope', () => {
  test('unknown versions, omitted markers, cancellation and other kinds get notices', async () => {
    let v = await openView('rows', {}, INPUT, { content: [], structuredContent: { ...rowsResult().structuredContent, version: 2 } });
    assert.match(v.doc.getElementById('app').textContent, /view format version 2, which this view does not support/);
    v = await openView('rows', {}, INPUT, { content: [{ type: 'text', text: 'x' }], structuredContent: { kind: 'test_rows', version: 1, omitted: 'too_large', bytes: 2097152, tool: 'RowsTool' } });
    assert.match(v.doc.getElementById('app').textContent, /too large to show here \(2\.0 MiB\); the view limit is 1 MiB/);
    v = await openView('rows', {}, INPUT, { content: [{ type: 'text', text: 'x' }], structuredContent: { kind: 'test_rows', version: 1, omitted: 'unsupported_format', tool: 'RowsTool' } });
    assert.match(v.doc.getElementById('app').textContent, /no view for its format or shape/);
    v = await openView('rows', {}, INPUT, { content: [{ type: 'text', text: 'x' }], structuredContent: { kind: 'other', version: 1 } });
    assert.match(v.doc.getElementById('app').textContent, /No view for this result; see the text result\./);
    v = await openView('rows', {}, INPUT, { content: [{ type: 'text', text: 'x' }] });
    assert.match(v.doc.getElementById('app').textContent, /No view for this result/);
    v.deliver({ method: 'ui/notifications/tool-cancelled', params: {} });
    assert.equal(v.doc.getElementById('app').textContent, 'Tool call cancelled.');
  });
});

describe('view-initiated tool calls', () => {
  test('refresh copies every argument, including the cluster name', async () => {
    const v = await openView('rows', { serverTools: {} }, INPUT, rowsResult());
    v.doc.querySelector('button.refresh').click();
    assert.deepEqual(v.request('tools/call').params, { name: 'RowsTool', arguments: INPUT });
    assert.equal(v.doc.querySelector('.call-status').textContent, 'Refreshing\u2026');
    await v.reply('tools/call', rowsResult({ rows: [['logs', 'd9', 'x']] }));
    assert.deepEqual(columnCells(v.doc, 1), ['d9']);
    assert.match(v.doc.querySelector('.refreshed').textContent, /^refreshed \d\d:\d\d:\d\d UTC$/);
  });

  test('no callbacks without serverTools, the original arguments, or a refreshable payload', async () => {
    let v = await openView('rows', {}, INPUT, rowsResult());
    assert.equal(v.doc.querySelector('button.refresh'), null);
    v = await openView('rows', { serverTools: {} }, null, rowsResult());
    assert.equal(v.doc.querySelector('button.refresh'), null);
    v = await openView('rows', { serverTools: {} }, INPUT, rowsResult({ refreshable: false }));
    assert.equal(v.doc.querySelector('button.refresh'), null);
  });
});

describe('failed in-view calls', () => {
  test('banner shows the extracted message with the full text collapsed; the old result is marked stale', async () => {
    const v = await openView('rows', { serverTools: {} }, INPUT, rowsResult());
    v.doc.querySelector('button.refresh').click();
    await v.reply('tools/call', { isError: true, content: [{ type: 'text', text: ERRORS.ppl_404 }] });
    const banner = v.doc.querySelector('.banner');
    assert.equal(banner.querySelector('.error-summary').textContent, 'OpenSearch returned 404: no such index [no-such-index]');
    assert.equal(banner.querySelector('details.error-details').open, false);
    assert.equal(banner.querySelector('details.error-details pre').textContent, ERRORS.ppl_404);
    const app = v.doc.getElementById('app');
    assert.ok(app.classList.contains('stale'));
    assert.equal(v.doc.querySelector('.stale-label').textContent, 'Showing previous result for: logs');
    assert.deepEqual(columnCells(v.doc, 1), ['d1', 'd2']);
    v.doc.querySelector('button.refresh').click();
    await v.reply('tools/call', rowsResult());
    assert.ok(!app.classList.contains('stale'));
    assert.equal(v.doc.querySelector('.stale-label'), null);
  });

  test('a host that cannot call the tool is reported in the banner', async () => {
    const v = await openView('rows', { serverTools: {} }, INPUT, rowsResult());
    v.doc.querySelector('button.refresh').click();
    v.deliver({ id: v.request('tools/call').id, error: { code: -32603, message: 'denied' } });
    await flush();
    assert.equal(v.doc.querySelector('.banner .error-summary').textContent, 'The host could not call RowsTool (denied).');
  });

  test('a tool error result shows the extracted message', async () => {
    const v = await openView('rows', {}, INPUT, {
      isError: true, content: [{ type: 'text', text: ERRORS.search_404 }],
      structuredContent: { kind: 'test_rows', version: 1, omitted: 'error', tool: 'RowsTool' },
    });
    assert.equal(v.doc.querySelector('.notice.error .error-summary').textContent, 'OpenSearch returned 404: no such index [missing-index]');
  });
});

describe('host capability gating', () => {
  test('pills need message with text; intent shows without it', async () => {
    const none = await openView('rows', {}, INPUT, rowsResult());
    assert.equal(none.doc.querySelectorAll('button.pill').length, 0);
    assert.equal(none.doc.querySelector('.intent').textContent, 'Why.');
    for (const [caps, count] of [[{ message: {} }, 0], [{ message: { image: {} } }, 0], [{ message: { text: {} } }, 1]]) {
      const v = await openView('rows', caps, INPUT, rowsResult());
      assert.equal(v.doc.querySelectorAll('button.pill').length, count, JSON.stringify(caps));
    }
    const all = await openView('rows', { message: { text: {} } }, INPUT, rowsResult());
    assert.deepEqual([...all.doc.querySelectorAll('button.pill')].map((b) => b.textContent), ['Next step']);
    all.doc.querySelector('button.pill').click();
    const msg = all.request('ui/message').params;
    assert.equal(msg.role, 'user');
    assert.ok(msg.content[0].text.startsWith('[Follow-up from an OpenSearch view.') && msg.content[0].text.endsWith('Next step'));
    await all.reply('ui/message', {});
    assert.match(all.doc.querySelector('.pills').textContent, /Sent\.$/);
  });

  test('model context needs updateModelContext with text', async () => {
    for (const [caps, shown] of [[{}, false], [{ updateModelContext: { image: {} } }, false], [{ updateModelContext: { text: {} } }, true]]) {
      const v = await openView('rows', caps, INPUT, rowsResult());
      assert.equal(!!v.doc.querySelector('button.add-context'), shown, JSON.stringify(caps));
    }
  });

  test('Download CSV needs downloadFile and sends an embedded text/csv resource', async () => {
    const result = rowsResult({ columns: ['name', 'heap'], rows: [['n1', 10], ['=cmd', 20]] });
    const none = await openView('rows', {}, {}, result);
    assert.equal(none.doc.querySelector('button.download-csv'), null);
    const v = await openView('rows', { downloadFile: {} }, {}, result);
    v.doc.querySelector('button.download-csv').click();
    assert.deepEqual(v.request('ui/download-file').params, {
      contents: [{ type: 'resource', resource: { uri: 'file:///opensearch-RowsTool.csv', mimeType: 'text/csv', text: "name,heap\r\nn1,10\r\n'=cmd,20\r\n" } }],
    });
    await v.reply('ui/download-file', {});
    assert.equal(v.doc.querySelector('.export-status').textContent, 'Sent CSV of 2 rows to the host to download.');
    v.doc.querySelector('button.download-csv').click();
    await v.reply('ui/download-file', { isError: true });
    assert.equal(v.doc.querySelector('.export-status').textContent, 'Host did not download the file.');
  });
});

describe('model context size caps', () => {
  test('cells cut to 1 KB, rows dropped to fit 32 KB, byte count shown', async () => {
    const rows = Array.from({ length: 30 }, (_, i) => ['y'.repeat(2000), 'd' + i, 'x'.repeat(2000)]);
    const v = await openView('rows', { updateModelContext: { text: {} } }, INPUT, rowsResult({ rows }));
    v.doc.querySelector('th.select input').click();
    v.doc.querySelector('button.add-context').click();
    const text = v.request('ui/update-model-context').params.content[0].text;
    const bytes = Buffer.byteLength(text);
    assert.ok(bytes <= 32768, String(bytes));
    const [prefix, json] = text.split('\n');
    assert.ok(prefix.startsWith('[Added by the user from an OpenSearch view.'));
    const payload = JSON.parse(json);
    const sentRows = payload.rows.length;
    assert.ok(sentRows > 0 && sentRows < 20, String(sentRows));
    for (const r of payload.rows) {
      for (const cell of [r[0], r[2]]) assert.ok(Buffer.byteLength(cell) <= 1024 && cell.endsWith('\u2026'));
    }
    assert.deepEqual(payload.rows.map((r) => r[1]), rows.slice(0, sentRows).map((r) => r[1]));
    assert.equal(payload.note, `first ${sentRows} of 30 selected rows; ${30 - sentRows} dropped to stay within 20 rows and 32 KB; ${2 * sentRows} cells over 1 KB truncated`);
    await v.reply('ui/update-model-context', {});
    assert.equal(v.doc.querySelector('.context-status').textContent,
      `Added ${sentRows} of 30 selected rows (${bytes.toLocaleString('en-US')} bytes) to the model context.`);
    v.doc.querySelector('button.clear-context').click();
    assert.deepEqual(v.request('ui/update-model-context').params, { content: [] });
  });

  test('small selections go through unchanged without a note', async () => {
    const v = await openView('rows', { updateModelContext: { text: {} } }, INPUT, rowsResult());
    v.doc.querySelector('tbody td.select input').click();
    v.doc.querySelector('button.add-context').click();
    const payload = JSON.parse(v.request('ui/update-model-context').params.content[0].text.split('\n')[1]);
    assert.deepEqual(payload, { tool: 'RowsTool', cluster: 'c1', columns: ['_index', '_id', 'service'], rows: [['logs', 'd1', 'checkout']] });
  });

  test('selected rows are counted inline with a shortcut to add them to the context', async () => {
    const v = await openView('rows', { updateModelContext: { text: {} } }, INPUT, rowsResult());
    const sel = v.doc.querySelector('.selection');
    assert.equal(sel.hidden, true);
    v.doc.querySelector('tbody td.select input').click();
    assert.equal(sel.hidden, false);
    assert.equal(sel.querySelector('.n').textContent, '1 selected');
    sel.querySelector('button.add-context-inline').click();
    await flush();
    assert.equal(v.request('ui/update-model-context').method, 'ui/update-model-context');
    v.doc.querySelector('tbody td.select input').click();
    assert.equal(sel.hidden, true);
  });
});

describe('error messages', () => {
  const { window: w } = load('rows', { assembled: false });

  test('errorSummary extracts status and reason from OpenSearch error JSON', () => {
    assert.equal(w.errorSummary(ERRORS.ppl_404), 'OpenSearch returned 404: no such index [no-such-index]');
    assert.equal(w.errorSummary(ERRORS.ppl_400), "OpenSearch returned 400: Invalid Query: [wher] is not a valid term at this part of the query: 'source=logs-demo | wher' <-- HERE. Expecting one of 59 possible tokens. Some examples: EOF, 'WHERE', 'FIELDS', 'TABLE', 'RENAME', ...");
    assert.equal(w.errorSummary(ERRORS.search_404), 'OpenSearch returned 404: no such index [missing-index]');
    assert.match(w.errorSummary(ERRORS.search_400), /^OpenSearch returned 400: failed to parse date field \[garbage\]/);
  });

  test('errorSummary handles other shapes and returns null without an OpenSearch error', () => {
    assert.equal(w.errorSummary("Error: NotFoundError(404, 'index_not_found_exception', 'no such index [x]', x, index_or_alias)"), 'OpenSearch returned 404: no such index [x]');
    assert.equal(w.errorSummary("Error: RequestError(400, 'search_phase_execution_exception', {'error': {'root_cause': [{'reason': 'bad \\'thing\\''}]}})"), "OpenSearch returned 400: bad 'thing'");
    assert.equal(w.errorSummary('Error: {"error": "plain message", "status": 503}'), 'OpenSearch returned 503: plain message');
    assert.equal(w.errorSummary('Error: connection refused'), null);
    assert.equal(w.errorSummary('The host could not call PPLQueryTool (no response after 60 s).'), null);
    assert.ok(w.errorSummary('x RequestError(400, \'' + 'a'.repeat(5000) + '\')').length < 400);
  });
});

describe('hostile error text', () => {
  const { window: w } = load('rows', { assembled: false });
  const timed = (fn) => { const t = Date.now(); const r = fn(); return { r, ms: Date.now() - t }; };

  test('parsing is bounded for brace floods', () => {
    for (const text of [
      'x RequestError(400, \'' + '{'.repeat(200000) + '\')',
      '{'.repeat(200000),
      '{a'.repeat(100000) + '}'.repeat(100000),
      '{"'.repeat(100000),
      "'reason': '" + '\\'.repeat(100000),
    ]) {
      const { ms } = timed(() => w.errorSummary(text));
      assert.ok(ms < 500, `${text.slice(0, 20)}: ${ms} ms`);
    }
  });

  test('JSON is found after a few stray braces but not after many', () => {
    const body = '{"error": {"reason": "boom"}, "status": 400}';
    assert.equal(w.errorSummary('x {y} {z} ' + body), 'OpenSearch returned 400: boom');
    assert.equal(w.firstJsonObject('{ '.repeat(25) + body), null);
    assert.equal(w.parseOpenSearchError('x'.repeat(70000) + body), null);
  });
});

describe('truncation notice', () => {
  const cols = (n) => Array.from({ length: n }, (_, i) => 'c' + i);
  async function notice(rows, columns, meta) {
    const v = await openView('rows', {}, INPUT, rowsResult({ columns, rows, meta: { truncated: true, ...meta } }));
    return v.doc.querySelector('.notice.truncated').textContent;
  }
  const five = Array.from({ length: 5 }, (_, i) => cols(5).map((c) => c + i));

  test('names only the dimensions that were cut', async () => {
    assert.equal(await notice(five, cols(5), { row_count: 10 }), 'Showing 5 of 10 rows; the text result has everything.');
    assert.equal(await notice(five, cols(5), { row_count: 10, column_count: 5 }), 'Showing 5 of 10 rows; the text result has everything.');
    assert.equal(await notice(five, cols(5), { column_count: 120 }), 'Showing 5 of 120 columns; the text result has everything.');
    assert.equal(await notice(five, cols(5), { row_count: 1500, column_count: 120 }), 'Showing 5 of 1,500 rows and 5 of 120 columns; the text result has everything.');
    assert.equal(await notice(five, cols(5), {}), 'This result was shortened to fit the view; the text result has everything.');
  });

  test('zero rows: singular and plural', async () => {
    assert.equal(await notice([], ['a'], { row_count: 1 }), 'The only row is too large for the 1 MiB view limit; see the text result, or narrow the query.');
    assert.equal(await notice([], ['a'], { row_count: 3 }), 'None of the 3 rows fit in the 1 MiB view limit; see the text result, or narrow the query.');
  });
});

describe('time buckets', () => {
  const { window: w } = load('rows', { assembled: false });
  const H = 3600000;

  test('spanInterval reads fixed units from span() and ignores calendar units', () => {
    assert.equal(w.spanInterval('source=x | stats count() by span(@timestamp, 1h)'), H);
    assert.equal(w.spanInterval('stats count() by span(t, 5m), service'), 5 * 60000);
    assert.equal(w.spanInterval('stats count() by span(t,15 minute)'), 15 * 60000);
    assert.equal(w.spanInterval('stats count() by span(t, 1d)'), 24 * H);
    assert.equal(w.spanInterval('stats count() by span(t, 1M)'), null);
    assert.equal(w.spanInterval('stats count() by span(t, 1y)'), null);
    assert.equal(w.spanInterval('stats count() by span(bytes, 10)'), null);
    assert.equal(w.spanInterval('source=x | head 5'), null);
  });

  test('inferInterval needs a fixed-unit span and checks the grid', () => {
    const q = 'stats count() by span(t, 1h)';
    assert.deepEqual(plain(w.inferInterval([0, H, 3 * H], q)), { ms: H, regular: true });
    assert.deepEqual(plain(w.inferInterval([0, 2 * H, 3 * H], q)), { ms: H, regular: true });
    assert.deepEqual(plain(w.inferInterval([0, H, 2.5 * H], q)), { ms: H, regular: false });
    assert.equal(w.inferInterval([0], q), null);
    // Raw rows (no span) are not buckets, whatever their spacing.
    assert.equal(w.inferInterval([0, H, 3 * H], ''), null);
    assert.equal(w.inferInterval([0, H, 3 * H], 'source=logs | fields @timestamp, latency'), null);
    assert.equal(w.inferInterval([0, H, 3 * H], 'stats count() by span(t, 1M)'), null);
  });

  test('countLikeColumns covers count(), dc() and their aliases', () => {
    assert.deepEqual(plain(w.countLikeColumns(['count()', 'dc(user)', 'avg(b)', 'n', 'span'], 'stats count() as n by span(t, 1h)')), [true, true, false, true, false]);
  });

  test('fillBuckets fills a shared grid with 0 for count-like series only', () => {
    const a = { name: 'a', column: 0, points: { 0: 1, [H]: 2, [3 * H]: 5 } };
    const b = { name: 'b', column: 0, points: { 0: 4, [H]: 1 } };
    const grid = w.fillBuckets([a, b], [0, H, 3 * H], { ms: H, regular: true }, () => true);
    assert.deepEqual(plain(grid), [0, H, 2 * H, 3 * H]);
    assert.deepEqual(plain(a.points), { 0: 1, [H]: 2, [2 * H]: 0, [3 * H]: 5 });
    assert.deepEqual(plain(b.points), { 0: 4, [H]: 1, [2 * H]: 0, [3 * H]: 0 });
    const c = { points: { 0: 1, [3 * H]: 2 } };
    assert.deepEqual(plain(w.fillBuckets([c], [0, 3 * H], { ms: H, regular: true }, () => false)), [0, 3 * H]);
    assert.deepEqual(plain(c.points), { 0: 1, [3 * H]: 2 });
    assert.deepEqual(plain(w.fillBuckets([c], [0, 3 * H], { ms: H, regular: false }, () => true)), [0, 3 * H]);
  });

  test('fillBuckets stops at FILL_MAX_BUCKETS', () => {
    const s = { points: { 0: 1, [w.FILL_MAX_BUCKETS * 1000]: 2 } };
    const ts = [0, w.FILL_MAX_BUCKETS * 1000];
    assert.deepEqual(plain(w.fillBuckets([s], ts, { ms: 1000, regular: true }, () => true)), ts);
    assert.equal(s.filled, undefined);
    const ok = { points: { 0: 1, [(w.FILL_MAX_BUCKETS - 1) * 1000]: 2 } };
    assert.equal(w.fillBuckets([ok], [0, (w.FILL_MAX_BUCKETS - 1) * 1000], { ms: 1000, regular: true }, () => true).length, w.FILL_MAX_BUCKETS);
  });

  test('segments break lines at gaps over 1.5x the interval', () => {
    const points = { 0: 1, [H]: 1, [3 * H]: 1, [4 * H]: 1, [6 * H]: 1 };
    const ts = [0, H, 3 * H, 4 * H, 6 * H];
    assert.deepEqual(plain(w.segments(points, ts, { ms: H })), [[0, H], [3 * H, 4 * H], [6 * H]]);
    assert.deepEqual(plain(w.segments(points, ts, null)), [ts]);
  });

  test('niceTicks and timeTicks', () => {
    assert.deepEqual(plain(w.niceTicks(5, 4, true)), [0, 2, 4, 6]);
    assert.deepEqual(plain(w.niceTicks(1500, 4)), [0, 500, 1000, 1500]);
    assert.deepEqual(plain(w.niceTicks(0.37, 4)), [0, 0.1, 0.2, 0.3, 0.4]);
    assert.deepEqual(plain(w.niceTicks(0, 4, true)), [0, 1]);
    const t0 = Date.parse('2026-11-01T00:00:00Z');
    assert.equal(w.timeTicks(t0, t0 + 11 * H, 22).ticks.length, 12);
    const few = w.timeTicks(t0, t0 + 11 * H, 4);
    assert.ok(few.ticks.length <= 4 && few.step === 3 * H, JSON.stringify(plain(few)));
  });

  test('niceTicks covers a negative minimum', () => {
    assert.deepEqual(plain(w.niceTicks(3, 4, false, -12.5)), [-15, -10, -5, 0, 5]);
    assert.deepEqual(plain(w.niceTicks(0, 4, true, -3)), [-3, -2, -1, 0]);
  });

  test('niceTicks terminates for subnormal and extreme maxima', () => {
    for (const max of [5e-324, 1e-320, 1e-310, Number.MIN_VALUE * 7, 1e308, Number.MAX_VALUE, Infinity, NaN]) {
      const t = plain(w.niceTicks(max, 4, false));
      assert.ok(t.length >= 2 && t.length < 20 && t.every(Number.isFinite), `${max}: ${JSON.stringify(t)}`);
    }
    assert.deepEqual(plain(w.niceTicks(5e-324, 4, false)), [0, 5e-324]);
  });

  test('y-axis ticks for small values are distinct and non-zero above the base', () => {
    const labels = plain(w.niceTicks(0.0004, 4, false)).map(w.formatNumber);
    assert.deepEqual(labels, ['0', '0.0001', '0.0002', '0.0003', '0.0004']);
  });
});

describe('formatting and plurals', () => {
  const { window: w } = load('rows', { assembled: false });

  test('byte sizes use 3 significant digits', () => {
    assert.equal(w.formatBytes(512), '512 B');
    assert.equal(w.formatBytes(7680), '7.50 KiB');
    assert.equal(w.formatBytes(141 * 1024 + 300), '141 KiB');
    assert.equal(w.formatBytes(1.2 * 2 ** 40), '1.20 TiB');
    assert.equal(w.formatBytes(99.97 * 1024), '100 KiB');
    assert.equal(w.formatBytes(1048575), '1.00 MiB');
    assert.equal(w.formatBytes(-2048), '-2.00 KiB');
  });

  test('percentages, counts and plurals', () => {
    assert.equal(w.formatPercent(64.28571428571429), '64.3%');
    assert.equal(w.formatPercent(100), '100%');
    assert.equal(w.formatNumber(1234567), '1,234,567');
    assert.equal(w.plural(1, 'row'), '1 row');
    assert.equal(w.plural(0, 'row'), '0 rows');
    assert.equal(w.plural(1500, 'matching field'), '1,500 matching fields');
  });

  test('formatNumber never rounds non-zero to 0 and never prints -0', () => {
    assert.equal(w.formatNumber(0.0004), '0.0004');
    assert.equal(w.formatNumber(-0.0001), '-0.0001');
    assert.equal(w.formatNumber(0.00012345), '0.000123');
    assert.equal(w.formatNumber(1e-7), '1e-7');
    assert.equal(w.formatNumber(-1.234e-9), '-1.23e-9');
    assert.equal(w.formatNumber(5e-324), '5e-324');
    assert.equal(w.formatNumber(-0), '0');
    assert.equal(w.formatNumber(0.5), '0.5');
    assert.equal(w.formatNumber(123.45678), '123.457');
    assert.equal(w.formatNumber(-0.99999), '-1');
    assert.equal(w.formatCell(0.0004, 'double'), '0.0004');
    assert.equal(w.formatPercent(0.01), '<0.1%');
    assert.equal(w.formatPercent(-0), '0%');
    assert.equal(w.formatPercent(12.34), '12.3%');
  });

  test('export status names one row in the singular', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult());
    Object.defineProperty(v.window.navigator, 'clipboard', { value: { writeText: () => Promise.resolve() }, configurable: true });
    v.doc.querySelector('tbody td.select input').click();
    v.doc.querySelector('button.copy-csv').click();
    await flush();
    assert.equal(v.doc.querySelector('.export-status').textContent, 'Copied CSV of 1 row.');
    v.doc.querySelector('tbody td.select input').click();
    v.doc.querySelector('button.copy-json').click();
    await flush();
    assert.equal(v.doc.querySelector('.export-status').textContent, 'Copied JSON of 2 rows.');
  });

  test('a blocked clipboard falls back to a selected text box', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult());
    Object.defineProperty(v.window.navigator, 'clipboard', { value: { writeText: () => Promise.reject(new Error('blocked')) }, configurable: true });
    v.doc.querySelector('button.copy-csv').click();
    await flush();
    const area = v.doc.querySelector('.copy-fallback textarea');
    // A textarea normalizes CRLF to LF.
    assert.equal(area.value, '_index,_id,service\nlogs,d1,checkout\nlogs,d2,search\n');
    assert.equal(area.getAttribute('aria-label'), 'Text to copy: CSV of 2 rows');
  });

  test('numeric cells get thousands separators and at most 3 decimals; long cells keep the full value in the title', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult({
      columns: ['_index', 'n', 'blob'], rows: [['logs', 1234567, 'x'.repeat(300)], ['logs', 52.650000000000006, 'y']],
    }));
    const cells = [...v.doc.querySelectorAll('tbody tr.row')][0].querySelectorAll('td:not(.select)');
    assert.equal(cells[1].textContent, '1,234,567');
    const second = [...v.doc.querySelectorAll('tbody tr.row')][1].querySelectorAll('td:not(.select)');
    assert.equal(second[1].textContent, '52.65');
    assert.equal(second[1].title, '52.650000000000006');
    assert.equal(cells[2].title, 'x'.repeat(300));
    assert.ok(cells[2].querySelector('span.cell'));
    cells[2].click();
    assert.match(v.doc.querySelector('tr.detail pre').textContent, new RegExp('x{300}'));
  });

  test('table cells show small decimals', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['_index', 'n'], rows: [['logs', 0.0004], ['logs', -0.0001], ['logs', 1e-7]] }));
    assert.deepEqual(columnCells(v.doc, 1), ['0.0004', '-0.0001', '1e-7']);
  });
});

describe('filters and stats', () => {
  const rows = [
    ['logs', 'd1', 'checkout', 200], ['logs', 'd2', 'checkout', 500], ['logs', 'd3', 'search', 200],
    ['logs', 'd4', 'search', 200], ['logs', 'd5', 'payments', 503], ['logs', 'd6', 'checkout', 200],
  ];
  const result = () => rowsResult({ columns: ['_index', '_id', 'service', 'status'], rows });

  test('header counts filtered rows; stats leave out their own column filter and name the others', async () => {
    const v = await openView('rows', {}, INPUT, result());
    assert.equal(v.doc.querySelector('.rows-stat').textContent, 'rows: 6');
    [...v.doc.querySelectorAll('button.chip')].find((b) => b.textContent === 'checkout (3)').click();
    assert.equal(v.doc.querySelector('.rows-stat').textContent, '3 of 6 rows match the filters');
    const select = v.doc.querySelector('select.stats-column');
    select.value = 'service'; select.dispatchEvent(new v.window.Event('change'));
    assert.equal(v.doc.querySelector('.stats-scope').textContent, 'service over 6 rows; its own filter (service = checkout) is not applied (computed in the view, not by OpenSearch)');
    assert.deepEqual([...v.doc.querySelectorAll('table.top-values tr')].map((t) => t.textContent), ['checkout3', 'search2', 'payments1']);
    select.value = 'status'; select.dispatchEvent(new v.window.Event('change'));
    assert.equal(v.doc.querySelector('.stats-scope').textContent, 'status over 3 rows matching service = checkout (computed in the view, not by OpenSearch)');
    [...v.doc.querySelectorAll('button.chip')].find((b) => b.textContent === 'checkout (3)').click();
    assert.equal(v.doc.querySelector('.rows-stat').textContent, 'rows: 6');
  });

  test('a refresh keeps filters whose column and value still exist', async () => {
    const v = await openView('rows', { serverTools: {} }, INPUT, result());
    [...v.doc.querySelectorAll('button.chip')].find((b) => b.textContent === 'checkout (3)').click();
    v.doc.querySelector('button.refresh').click();
    await v.reply('tools/call', result());
    assert.equal(v.doc.querySelector('.rows-stat').textContent, '3 of 6 rows match the filters');
    v.doc.querySelector('button.refresh').click();
    await v.reply('tools/call', rowsResult({ columns: ['_index', '_id', 'service', 'status'], rows: rows.filter((r) => r[2] !== 'checkout') }));
    assert.equal(v.doc.querySelector('.rows-stat').textContent, 'rows: 3');
  });

  test('chips and top values label an empty string', async () => {
    const empty = [['logs', 'd1', ''], ['logs', 'd2', '9'], ['logs', 'd3', '9']];
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['_index', '_id', 'zip'], rows: empty }));
    assert.deepEqual([...v.doc.querySelectorAll('button.chip')].map((b) => b.textContent), ['(empty) (1)', '9 (2)']);
    const select = v.doc.querySelector('select.stats-column');
    select.value = 'zip'; select.dispatchEvent(new v.window.Event('change'));
    assert.deepEqual([...v.doc.querySelectorAll('table.top-values tr')].map((t) => t.firstChild.textContent), ['9', '(empty)']);
  });
});

describe('nested objects', () => {
  const { window: w } = load('rows', { assembled: false });

  test('flattenColumns flattens one level and keeps arrays and deeper objects as values', () => {
    const rows = [['d1', { id: 'u1', geo: { c: 'US' } }, [1, 2]], ['d2', { id: 'u2' }, null], ['d3', null, []]];
    const flat = plain(w.flattenColumns(['_id', 'user', 'tags'], rows, null, 100));
    assert.deepEqual(flat.columns, ['_id', 'user.id', 'user.geo', 'tags']);
    assert.deepEqual(flat.rows, [['d1', 'u1', { c: 'US' }, [1, 2]], ['d2', 'u2', null, null], ['d3', null, null, []]]);
    assert.equal(w.flattenColumns(['a', 'b'], [[{ x: 1 }, 'plain'], ['s', 2]], null, 100), null);
    assert.equal(w.flattenColumns(['user', 'user.id'], [[{ id: 1 }, 2]], null, 100), null);
    assert.equal(w.flattenColumns(['user'], [[{ a: 1, b: 2, c: 3 }]], null, 2), null);
    assert.equal(w.flattenColumns(['a'], [[1], [2]], null, 100), null);
    assert.deepEqual(plain(w.flattenColumns(['s', 'o'], [['x', { k: 1 }]], ['keyword', 'struct'], 100).types), ['keyword', null]);
  });
});

describe('keys that shadow Object.prototype', () => {
  const { window: w } = load('rows', { assembled: false });
  const hostile = '{"constructor":"c1","toString":"t1","valueOf":"v","hasOwnProperty":5,"__proto__":{"x":1},"id":"u1"}';

  test('flattenColumns keeps every key', () => {
    const flat = plain(w.flattenColumns(['_id', 'user'], [['d1', JSON.parse(hostile)]], null, 100));
    assert.deepEqual(flat.columns, ['_id', 'user.constructor', 'user.toString', 'user.valueOf', 'user.hasOwnProperty', 'user.__proto__', 'user.id']);
    assert.deepEqual(flat.rows, [['d1', 'c1', 't1', 'v', 5, { x: 1 }, 'u1']]);
  });

  test('countLikeColumns, units and dict lookups ignore inherited names', () => {
    assert.deepEqual(plain(w.countLikeColumns(['constructor', 'toString', 'x'], '')), [false, false, false]);
    assert.equal(w.spanInterval('stats count() by span(t, 1 constructor)'), null);
    const d = w.dict();
    assert.equal('constructor' in d, false);
    assert.equal(d.toString, undefined);
  });

  test('columns named constructor and __proto__ show, filter, sort and export', async () => {
    const rows = [['logs', 'a', 'x'], ['logs', 'a', 'y'], ['logs', 'b', 'z']];
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['_index', 'constructor', '__proto__'], rows }));
    assert.deepEqual(headerNames(v.doc), ['_index', 'constructor', '__proto__']);
    [...v.doc.querySelectorAll('button.chip')].find((b) => b.textContent === 'a (2)').click();
    assert.equal(v.doc.querySelector('.rows-stat').textContent, '2 of 3 rows match the filters');
    const select = v.doc.querySelector('select.stats-column');
    select.value = 'constructor'; select.dispatchEvent(new v.window.Event('change'));
    assert.match(v.doc.querySelector('.stats-scope').textContent, /its own filter \(constructor = a\) is not applied/);
    const json = JSON.parse(await copied(v, 'button.copy-json'));
    assert.deepEqual(Object.keys(json[0]), ['_index', 'constructor', '__proto__']);
    assert.equal(json[0].__proto__, 'x');  // own property, parsed back by JSON.parse
    v.doc.querySelector('tbody tr.row td:not(.select)').click();
    assert.match(v.doc.querySelector('tr.detail pre').textContent, /"__proto__": "x"/);
  });

  test('a health column with a value named like a prototype member gets no status colour', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['index', 'health'], rows: [['a', 'constructor'], ['b', 'green']] }));
    const cells = [...v.doc.querySelectorAll('tbody tr.row')].map((tr) => tr.querySelectorAll('td:not(.select)')[1].className);
    assert.doesNotMatch(cells[0], /status-text-constructor/);
    assert.match(cells[1], /status-text-green/);
  });
});

describe('exports', () => {
  test('table cells are cut to 40 characters; title and CSV keep the whole value', async () => {
    const long = 'x'.repeat(39) + 'yz';
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['_index', 's'], rows: [['logs', long]] }));
    const td = v.doc.querySelector('tbody tr.row').querySelectorAll('td:not(.select)')[1];
    assert.equal(td.textContent, 'x'.repeat(39) + '\u2026');
    assert.equal(td.title, long);
    assert.equal(await copied(v, 'button.copy-csv'), `_index,s\r\nlogs,${long}\r\n`);
  });

  test('CSV carries raw values, not display formatting', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['_index', 'n', 'f'], rows: [['logs', 1234567, 0.0004], ['logs', -0, 52.650000000000006]] }));
    assert.equal(columnCells(v.doc, 1)[0], '1,234,567');
    assert.equal(await copied(v, 'button.copy-csv'), '_index,n,f\r\nlogs,1234567,0.0004\r\nlogs,0,52.650000000000006\r\n');
  });
});

describe('integers beyond 2^53', () => {
  const big = ['9007199254740993', '9223372036854775807', '-9223372036854775808'];
  const rows = [['logs', big[0], 'a'], ['logs', 5, 'b'], ['logs', big[1], 'c'], ['logs', big[2], 'd'], ['logs', null, 'e']];
  const result = () => rowsResult({ columns: ['_index', 'big', 'k'], rows, meta: { integer_strings: ['big'] } });

  test('shown exactly with separators, right-aligned, raw value in the title', async () => {
    const v = await openView('rows', {}, INPUT, result());
    assert.deepEqual(columnCells(v.doc, 1), ['9,007,199,254,740,993', '5', '9,223,372,036,854,775,807', '-9,223,372,036,854,775,808', '']);
    const td = v.doc.querySelectorAll('tbody tr.row')[0].querySelectorAll('td:not(.select)')[1];
    assert.ok(td.classList.contains('num'));
    assert.equal(td.title, big[0]);
  });

  test('sort numerically with BigInt, nulls last', async () => {
    const v = await openView('rows', {}, INPUT, result());
    v.doc.querySelectorAll('thead th:not(.select)')[1].querySelector('button').click();
    assert.deepEqual(columnCells(v.doc, 2), ['d', 'b', 'a', 'c', 'e']);
    v.doc.querySelectorAll('thead th:not(.select)')[1].querySelector('button').click();
    assert.deepEqual(columnCells(v.doc, 2), ['c', 'a', 'b', 'd', 'e']);
  });

  test('CSV, JSON export, row detail and stats keep every digit', async () => {
    const v = await openView('rows', {}, INPUT, result());
    assert.equal(await copied(v, 'button.copy-csv'), `_index,big,k\r\nlogs,${big[0]},a\r\nlogs,5,b\r\nlogs,${big[1]},c\r\nlogs,${big[2]},d\r\nlogs,,e\r\n`);
    const json = await copied(v, 'button.copy-json');
    assert.match(json, new RegExp(`"big": ${big[0]},`));
    assert.match(json, new RegExp(`"big": ${big[2]},`));
    assert.match(json, /"big": null,/);
    assert.deepEqual(JSON.parse(json).map((r) => r.k), ['a', 'b', 'c', 'd', 'e']);
    v.doc.querySelector('tbody tr.row td:not(.select)').click();
    assert.match(v.doc.querySelector('tr.detail pre').textContent, new RegExp(`"big": ${big[0]},`));
    const select = v.doc.querySelector('select.stats-column');
    select.value = 'big'; select.dispatchEvent(new v.window.Event('change'));
    const stat = (k) => [...v.doc.querySelectorAll('.panel.stats tr')].find((tr) => tr.firstChild.textContent === k).lastChild.textContent;
    assert.equal(stat('min'), '-9,223,372,036,854,775,808');
    assert.equal(stat('max'), '9,223,372,036,854,775,807');
  });

  test('declared numeric types without integer_strings', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['name', 'docs'], rows: [['n1', big[0]], ['n2', 3]], meta: { column_types: ['string', 'number'], integer_strings: ['docs'] } }));
    assert.deepEqual(columnCells(v.doc, 1), ['9,007,199,254,740,993', '3']);
  });
});

describe('accessibility', () => {
  const rows = [['logs', 'd1', 'b'], ['logs', 'd2', 'a'], ['logs', 'd3', 'c']];
  const view = () => openView('rows', { updateModelContext: { text: {} }, serverTools: {}, downloadFile: {} }, INPUT, rowsResult({ columns: ['_index', '_id', 'service'], rows }));

  test('sortable headers are buttons with aria-sort', async () => {
    const v = await view();
    const ths = [...v.doc.querySelectorAll('thead th:not(.select)')];
    assert.ok(ths.every((th) => th.querySelector('button.sort') && th.getAttribute('aria-sort') === 'none'));
    const btn = ths[2].querySelector('button.sort');
    assert.equal(btn.tabIndex, 0);
    btn.click();
    assert.equal(v.doc.querySelectorAll('thead th:not(.select)')[2].getAttribute('aria-sort'), 'ascending');
    assert.deepEqual(columnCells(v.doc, 2), ['a', 'b', 'c']);
    v.doc.querySelectorAll('thead th:not(.select)')[2].querySelector('button.sort').click();
    assert.equal(v.doc.querySelectorAll('thead th:not(.select)')[2].getAttribute('aria-sort'), 'descending');
    assert.equal(v.doc.querySelectorAll('thead th:not(.select)')[0].getAttribute('aria-sort'), 'none');
  });

  test('row details open from a labelled toggle button with aria-expanded', async () => {
    const v = await view();
    const toggle = v.doc.querySelector('tbody tr.row button.row-toggle');
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(toggle.getAttribute('aria-label'), 'Details for row d1');
    toggle.click();
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.match(v.doc.querySelector('tr.detail pre').textContent, /"_id": "d1"/);
    v.doc.querySelectorAll('thead th:not(.select)')[2].querySelector('button').click();
    assert.equal(v.doc.querySelectorAll('tr.detail').length, 1, 'detail follows its row across a sort');
    assert.equal(v.doc.querySelector('tr.detail').previousSibling.querySelector('button.row-toggle'), toggle);
    toggle.click();
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(v.doc.querySelector('tr.detail'), null);
  });

  test('every form control has an accessible name', async () => {
    const v = await view();
    const unnamed = [...v.doc.querySelectorAll('input, select, textarea, button')].filter((c) =>
      !(c.getAttribute('aria-label') || '').trim() && !c.closest('label') && !c.textContent.trim());
    assert.deepEqual(unnamed.map((c) => c.outerHTML), []);
  });

  test('sorting moves the existing row elements instead of rebuilding them', async () => {
    const v = await view();
    const before = new Set(v.doc.querySelectorAll('tbody tr.row'));
    v.doc.querySelectorAll('thead th:not(.select)')[2].querySelector('button').click();
    const after = [...v.doc.querySelectorAll('tbody tr.row')];
    assert.ok(after.every((tr) => before.has(tr)));
    v.doc.querySelector('th.select input').click();
    assert.ok([...v.doc.querySelectorAll('tbody td.select input')].every((b) => b.checked));
  });

  test('choosing a menu item returns focus to the menu button; focus leaving the menu closes it', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult());
    Object.defineProperty(v.window.navigator, 'clipboard', { value: { writeText: () => Promise.resolve() }, configurable: true });
    const menu = v.doc.querySelector('details.more-actions');
    const summary = menu.querySelector('summary');
    menu.open = true;
    const item = menu.querySelector('button.copy-csv');
    item.focus();
    item.click();
    assert.equal(menu.open, false);
    assert.equal(v.doc.activeElement, summary);
    menu.open = true;
    item.focus();
    const outside = v.doc.querySelector('th button.sort');
    item.dispatchEvent(new v.window.FocusEvent('focusout', { bubbles: true, relatedTarget: outside }));
    assert.equal(menu.open, false);
    menu.open = true;
    item.dispatchEvent(new v.window.FocusEvent('focusout', { bubbles: true, relatedTarget: menu.querySelector('button.copy-json') }));
    assert.equal(menu.open, true);
  });

  test('icons are filled OUI paths and the overflow menu icon has no stroke width', async () => {
    const v = await openView('rows', {}, INPUT, rowsResult());
    const paths = [...v.doc.querySelectorAll('svg.icon path')];
    assert.ok(paths.length > 0);
    assert.ok(paths.every((p) => !p.hasAttribute('stroke-width')));
  });
});

describe('trees', () => {
  const nodes = [{ id: 'user', children: [{ id: 'user.id' }, { id: 'user.name' }] }, { id: 'ts' }];
  const opts = (expanded) => ({
    id: (n) => n.id, children: (n) => n.children, expanded,
    render: (n, line) => line.appendChild(line.ownerDocument.createTextNode(n.id)),
  });

  test('leaves are not tab stops and branches toggle with aria-expanded', () => {
    const { window: w } = load('rows', { assembled: false });
    const expanded = w.dict();
    const tree = w.buildTree(nodes, opts(expanded));
    const toggles = [...tree.querySelectorAll('.node .toggle')];
    assert.equal(toggles.filter((t) => t.tagName === 'BUTTON').length, 1);
    const leaves = toggles.filter((t) => t.classList.contains('leaf'));
    assert.equal(leaves.length, 3);
    assert.ok(leaves.every((t) => t.tagName === 'SPAN' && t.getAttribute('aria-hidden') === 'true'));
    const branch = toggles.find((t) => t.tagName === 'BUTTON');
    assert.equal(branch.getAttribute('aria-expanded'), 'false');
    assert.equal(tree.querySelector('ul.tree:not(.root)').hidden, true);
    branch.click();
    assert.equal(branch.getAttribute('aria-expanded'), 'true');
    assert.equal(expanded.user, true);
  });

  test('expansion survives a rebuild, setAllExpanded opens every branch and ids named like prototype members are safe', () => {
    const { window: w } = load('rows', { assembled: false });
    const expanded = w.dict();
    w.setAllExpanded(nodes, opts(expanded), true);
    assert.equal(w.buildTree(nodes, opts(expanded)).querySelector('ul.tree:not(.root)').hidden, false);
    const hostile = [{ id: 'toString', children: [{ id: 'x' }] }];
    assert.equal(w.buildTree(hostile, opts(w.dict())).querySelector('ul.tree:not(.root)').hidden, true);
    assert.equal(w.buildTree(nodes, { ...opts(w.dict()), defaultDepth: 1 }).querySelector('ul.tree:not(.root)').hidden, false);
  });

  test('highlighted marks every match as text, never markup', () => {
    const { window: w } = load('rows', { assembled: false });
    const span = w.highlighted('a<b>A', 'a', 'name');
    assert.equal(span.innerHTML, '<mark>a</mark>&lt;b&gt;<mark>A</mark>');
    assert.equal(w.highlighted('x', '', 'n').textContent, 'x');
  });
});

describe('bidi and invisible characters', () => {
  const { window: w } = load('rows', { assembled: false });
  test('cells show controls as visible markers; raw values stay raw', async () => {
    assert.equal(w.cellText('\u202eevil.exe\u202c'), '\u27e6U+202E\u27e7evil.exe\u27e6U+202C\u27e7');
    assert.equal(w.cellText('a\u200bb\u2066c\ufeff'), 'a\u27e6U+200B\u27e7b\u27e6U+2066\u27e7c\u27e6U+FEFF\u27e7');
    assert.equal(w.cellText('\u{1F468}\u200d\u{1F469}'), '\u{1F468}\u200d\u{1F469}');
    assert.equal(w.cellText('\u0645\u0631\u062d\u0628\u0627'), '\u0645\u0631\u062d\u0628\u0627');
    const v = await openView('rows', {}, INPUT, rowsResult({ columns: ['_index', 'f'], rows: [['logs', '\u202eevil.exe\u202c'], ['logs', 'x']] }));
    const td = v.doc.querySelectorAll('tbody tr.row')[0].querySelectorAll('td:not(.select)')[1];
    assert.equal(td.title, '\u202eevil.exe\u202c');
    assert.match(read('common.css'), /td > \.cell \{[^}]*unicode-bidi: plaintext/);
    assert.equal(await copied(v, 'button.copy-csv'), '_index,f\r\nlogs,\u202eevil.exe\u202c\r\nlogs,x\r\n');
  });
  const mark = (cp) => '\u27e6U+' + cp.toString(16).toUpperCase().padStart(4, '0') + '\u27e7';
  test('tags, selector supplement, fillers and stray joiners are marked', () => {
    const tags = [...'hi'].map((c) => String.fromCodePoint(0xE0000 + c.charCodeAt(0))).join('');
    assert.equal(w.cellText('ok' + tags + '\u{E007F}'), 'ok' + mark(0xE0068) + mark(0xE0069) + mark(0xE007F));
    assert.equal(w.cellText('x\u{E0100}\u{E01EF}'), 'x' + mark(0xE0100) + mark(0xE01EF));
    assert.equal(w.cellText('a\u200cb\u034fc\u3164d\uffa0e'), 'a' + mark(0x200C) + 'b' + mark(0x34F) + 'c' + mark(0x3164) + 'd' + mark(0xFFA0) + 'e');
    assert.equal(w.cellText('de\u200dlete'), 'de' + mark(0x200D) + 'lete');
    assert.equal(w.cellText('\u{1F468}\u200d'), '\u{1F468}' + mark(0x200D));
    assert.equal(w.cellText('\u200d\u{1F468}'), mark(0x200D) + '\u{1F468}');
    assert.equal(w.cellText('a\u200db'), 'a' + mark(0x200D) + 'b');
    assert.equal(w.cellText('\u0915\u094d\u200dx'), '\u0915\u094d' + mark(0x200D) + 'x');
    assert.equal(w.cellText('\u0915\u094d\u200cx'), '\u0915\u094d' + mark(0x200C) + 'x');
    assert.equal(w.cellText('\u0915\u094d\u200d\u0995'), '\u0915\u094d' + mark(0x200D) + '\u0995');
    assert.equal(w.cellText('\u0915\u094d\u200d'), '\u0915\u094d' + mark(0x200D));
    assert.equal(w.cellText('\u0915\u200d\u094d\u0937'), '\u0915' + mark(0x200D) + '\u094d\u0937');
  });
  test('every default-ignorable character except VS15 and VS16 is marked', () => {
    const ignorable = /^\p{Default_Ignorable_Code_Point}$/u;
    const missed = [];
    for (let cp = 0; cp <= 0x10FFFF; cp++) {
      if (cp >= 0xD800 && cp <= 0xDFFF) continue;
      const c = String.fromCodePoint(cp);
      if (ignorable.test(c) && cp !== 0xFE0E && cp !== 0xFE0F && w.cellText('a' + c + 'b') !== 'a' + mark(cp) + 'b') missed.push(cp.toString(16));
    }
    assert.deepEqual(missed, []);
    assert.equal(w.cellText('a\u17b4\u180b\ufe00\ufff0\u{e0fff}b'), 'a' + mark(0x17B4) + mark(0x180B) + mark(0xFE00) + mark(0xFFF0) + mark(0xE0FFF) + 'b');
  });
  test('keycaps and joiners in Indic conjuncts stay', () => {
    for (const s of ['1\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3', '\u0915\u094d\u200d\u0937', '\u0915\u094d\u200c\u0937', '\u0d28\u0d4d\u200d\u0d31', '\u{11013}\u{11046}\u200d\u{11030}']) {
      assert.equal(w.cellText(s), s);
    }
  });
  test('joiners inside emoji sequences stay', () => {
    for (const s of ['\u{1F469}\u{1F3FB}\u200d\u2764\ufe0f\u200d\u{1F468}\u{1F3FC}', '\u{1F3F3}\ufe0f\u200d\u{1F308}', '\u{1F9D1}\u{1F3FE}\u200d\u2695\ufe0f']) {
      assert.equal(w.cellText(s), s);
    }
  });
  test('intent and suggestions are shown as text', async () => {
    const v = await openView('rows', { message: { text: {} } }, INPUT, rowsResult({ intent: '<img src=x onerror=alert(1)>', suggestions: ['<b>bold</b>'] }));
    assert.equal(v.doc.querySelectorAll('img, b').length, 0);
    assert.equal(v.doc.querySelector('.intent').textContent, '<img src=x onerror=alert(1)>');
    assert.equal(v.doc.querySelector('button.pill').textContent, '<b>bold</b>');
  });
});

describe('cutting long cells', () => {
  const { window: w } = load('rows', { assembled: false });
  const cut = (s) => w.formatCell(s, 'keyword');
  test('an emoji at the cut stays whole', () => {
    const s = cut('a'.repeat(38) + '\u{1F600}\u{1F600}');
    assert.equal(s, 'a'.repeat(38) + '\u2026');
    assert.doesNotMatch(s, /[\ud800-\udbff](?![\udc00-\udfff])/);
  });
  test('a marker at the cut is dropped whole', () => {
    assert.equal(cut('a'.repeat(35) + '\u202ebbbbbbbb'), 'a'.repeat(35) + '\u2026');
    assert.equal(cut('a'.repeat(30) + '\u202ebbbbbbbb'), 'a'.repeat(30) + '\u27e6U+202E\u27e7' + 'b\u2026');
  });
  test('a combining mark stays with its letter, and family emoji stay whole', () => {
    assert.equal(cut('a'.repeat(38) + 'e\u0301xyz'), 'a'.repeat(38) + '\u2026');
    assert.equal(cut('a'.repeat(33) + '\u{1F468}\u200d\u{1F469}\u200d\u{1F467}xyz'), 'a'.repeat(33) + '\u2026');
  });
  test('one grapheme longer than the cut falls back to code points', () => {
    const s = cut('a' + '\u0301'.repeat(60));
    assert.equal(s.length, 40);
    assert.ok(s.endsWith('\u2026'));
  });
  test('without Intl.Segmenter surrogate pairs and markers are still kept whole', () => {
    const v = load('rows', { assembled: false });
    v.window.eval('graphemes = null;');
    assert.equal(v.window.formatCell('a'.repeat(38) + '\u{1F600}\u{1F600}', 'keyword'), 'a'.repeat(38) + '\u2026');
    assert.equal(v.window.formatCell('a'.repeat(35) + '\u202ebbbbbbbb', 'keyword'), 'a'.repeat(35) + '\u2026');
    assert.equal(v.window.clip('a'.repeat(37) + '\u{1F600}b', 39), 'a'.repeat(37) + '\u2026');
  });
});

describe('design tokens', () => {
  test('every token has a plain fallback: no light-dark(), dark values keyed on data-theme and the system preference', () => {
    const css = read('common.css');
    assert.doesNotMatch(css, /light-dark\(/);
    const tokens = (block) => new Set([...block.matchAll(/(--_[\w-]+)\s*:/g)].map((m) => m[1]));
    const light = tokens(css.slice(css.indexOf(':root {'), css.indexOf(':root[data-theme="dark"]')));
    const dark = css.slice(css.indexOf(':root[data-theme="dark"] {'), css.indexOf('@media (prefers-color-scheme: dark)'));
    const system = css.slice(css.indexOf(':root:not([data-theme]) {'), css.indexOf('html, body'));
    assert.deepEqual([...tokens(dark)].sort(), [...tokens(system)].sort());
    for (const t of tokens(dark)) assert.ok(light.has(t), t + ' has no light value');
    for (const m of css.matchAll(/--os-[\w-]+:\s*var\(--[\w-]+,\s*([^;]+);/g)) assert.doesNotMatch(m[1], /light-dark/);
  });

  test('every light series colour reaches 3:1 on the light background', () => {
    const css = read('common.css');
    const light = css.slice(css.indexOf(':root {'), css.indexOf(':root[data-theme="dark"]'));
    const value = (name) => new RegExp('--_' + name + ':\\s*(#[0-9A-Fa-f]{6});').exec(light)[1];
    const lum = (hex) => {
      const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
        .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const ratio = (a, b) => { const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };
    const bg = value('bg');
    const names = [...light.matchAll(/--_(cat-[\w]+):/g)].map((m) => m[1]);
    assert.equal(names.length, 11);
    for (const n of names) assert.ok(ratio(value(n), bg) >= 3, `${n} ${value(n)} is ${ratio(value(n), bg).toFixed(2)}:1 on ${bg}`);
    const dark = css.slice(css.indexOf(':root[data-theme="dark"] {'), css.indexOf('@media (prefers-color-scheme: dark)'));
    assert.match(dark, /--_cat-0: #54B399;/, 'the dark set keeps the OUI vis palette');
  });

  test('host style variables override the defaults', async () => {
    const v = load('rows');
    await v.reply('ui/initialize', { protocolVersion: '2026-01-26', hostCapabilities: {}, hostContext: { styles: { variables: { '--color-background-primary': '#123456' } } } });
    assert.equal(v.doc.documentElement.style.getPropertyValue('--color-background-primary'), '#123456');
    assert.match(read('common.css'), /--os-bg: var\(--color-background-primary, var\(--_bg\)\);/);
  });
});
