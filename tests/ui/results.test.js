// Copyright OpenSearch Contributors
// SPDX-License-Identifier: Apache-2.0

// Tests for the results view (src/tools/ui/results.js): SearchIndexTool hits and PPLQueryTool rows.
'use strict';
const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const { read, flush, plain, load, openView, copied, headerNames, columnCells, ERRORS } = require('./helpers');

const SEARCH_INPUT = {
  opensearch_cluster_name: 'c1', index: 'logs', size: 2,
  query_dsl: { query: { match_all: {} } }, intent: 'Why.', suggestions: ['Next step'],
};
function searchResult(extra = {}) {
  return {
    content: [{ type: 'text', text: 'hits' }],
    structuredContent: {
      kind: 'search_hits', version: 1, cluster: 'c1', tool: 'SearchIndexTool', refreshable: true,
      columns: ['_index', '_id', 'service'], rows: [['logs', 'd1', 'checkout'], ['logs', 'd2', 'search']],
      meta: { index: 'logs', total: 6, total_relation: 'eq', from: 0, dashboards_url: 'http://127.0.0.1:5601/app/x' },
      intent: 'Why.', suggestions: ['Next step'], ...extra,
    },
  };
}
function pplResult(query, columns, rows, types, extra = {}) {
  return {
    content: [{ type: 'text', text: 'rows' }],
    structuredContent: {
      kind: 'ppl_rows', version: 1, cluster: '', tool: 'PPLQueryTool', refreshable: true,
      columns, rows, meta: { query, column_types: types }, ...extra,
    },
  };
}

describe('pure functions', () => {
  test('withFrom sets from on a copy, keeping the input shape', () => {
    const { window: w } = load('results', { assembled: false });
    const dsl = { query: { match_all: {} }, size: 2 };
    assert.deepEqual(plain(w.withFrom(dsl, 4)), { query: { match_all: {} }, size: 2, from: 4 });
    assert.equal(dsl.from, undefined);
    assert.equal(w.withFrom('{"size":2}', 6), '{"size":2,"from":6}');
    assert.equal(w.withFrom('not json', 2), null);
    assert.equal(w.withFrom([1], 2), null);
    assert.equal(w.withFrom(null, 2), null);
  });

  test('dslSummary names the main clause, size, sort and aggregations', () => {
    const { window: w } = load('results', { assembled: false });
    assert.equal(w.dslSummary({ query: { match: { msg: { query: 'timeout' } } }, size: 5, aggs: { by: {} } }), 'match msg = "timeout" \u00b7 size 5 \u00b7 aggregations: by');
    assert.equal(w.dslSummary({ query: { bool: { must: [{}, {}], filter: {} } } }), 'bool: must 2, filter 1');
    assert.equal(w.dslSummary('{"query":{"match_all":{}}}'), 'match_all');
    assert.equal(w.dslSummary('not json'), 'not json');
  });
});

describe('ui/initialize exchange', () => {
  test('names the results view in ui/initialize', async () => {
    const v = load('results');
    await flush();
    assert.equal(v.request('ui/initialize').params.appInfo.name, 'opensearch-results');
  });
});

describe('view-initiated tool calls', () => {
  test('paging copies every argument and changes only query_dsl.from', async () => {
    const v = await openView('results', { serverTools: {}, message: {} }, SEARCH_INPUT, searchResult());
    v.doc.querySelector('button.page-next').click();
    const call = v.request('tools/call');
    assert.deepEqual(call.params, {
      name: 'SearchIndexTool',
      arguments: { ...SEARCH_INPUT, query_dsl: { query: { match_all: {} }, from: 2 } },
    });
  });

  test('PPL re-run sends the new query and drops the assistant intent and suggestions', async () => {
    const input = { opensearch_cluster_name: '', query: 'source=logs | head 5', size: 0, intent: 'Why.', suggestions: ['Next'] };
    const result = pplResult(input.query, ['service'], [['a']], ['string'], { intent: 'Why.' });
    const v = await openView('results', { serverTools: {} }, input, result);
    v.doc.querySelector('details.ppl-editor textarea').value = 'source=logs | where status >= 500';
    v.doc.querySelector('button.ppl-run').click();
    assert.deepEqual(v.request('tools/call').params, {
      name: 'PPLQueryTool',
      arguments: { opensearch_cluster_name: '', query: 'source=logs | where status >= 500', size: 0 },
    });
    await v.reply('tools/call', { ...result, structuredContent: { ...result.structuredContent, intent: undefined } });
    v.doc.querySelector('button.refresh').click();
    assert.deepEqual(v.request('tools/call').params.arguments, { opensearch_cluster_name: '', query: 'source=logs | where status >= 500', size: 0 });
  });

  test('no callbacks without serverTools', async () => {
    const v = await openView('results', {}, SEARCH_INPUT, searchResult());
    assert.equal(v.doc.querySelector('button.page-next'), null);
    assert.equal(v.doc.querySelector('button.refresh'), null);
    assert.equal(v.doc.querySelector('details.ppl-editor'), null);
  });
});

describe('host capability gating', () => {
  test('pills need message, the deep link needs openLinks', async () => {
    const none = await openView('results', {}, SEARCH_INPUT, searchResult());
    assert.equal(none.doc.querySelectorAll('button.pill').length, 0);
    assert.equal(none.doc.querySelector('button.deep-link'), null);
    assert.equal(none.doc.querySelector('.intent').textContent, 'Why.');
    const all = await openView('results', { message: { text: {} }, openLinks: {} }, SEARCH_INPUT, searchResult());
    assert.deepEqual([...all.doc.querySelectorAll('button.pill')].map((b) => b.textContent), ['Next step']);
    all.doc.querySelector('button.deep-link').click();
    assert.deepEqual(all.request('ui/open-link').params, { url: 'http://127.0.0.1:5601/app/x' });
  });

  test('the deep link accepts only http(s) URLs', async () => {
    const meta = { index: 'logs', total: 6, from: 0, dashboards_url: 'javascript:alert(1)' };
    const v = await openView('results', { openLinks: {} }, SEARCH_INPUT, searchResult({ meta }));
    assert.equal(v.doc.querySelector('button.deep-link'), null);
  });

  test('model context sends the displayed columns of the selected rows', async () => {
    const v = await openView('results', { updateModelContext: { text: {} } }, SEARCH_INPUT, searchResult());
    v.doc.querySelector('tbody td.select input').click();
    v.doc.querySelector('button.add-context').click();
    const payload = JSON.parse(v.request('ui/update-model-context').params.content[0].text.split('\n')[1]);
    assert.deepEqual(payload, { tool: 'SearchIndexTool', cluster: 'c1', columns: ['_index', '_id', 'service'], rows: [['logs', 'd1', 'checkout']] });
  });
});

describe('aggregation headers', () => {
  test('name the dimension that was cut', async () => {
    const aggregations = [
      { name: 'whole', columns: ['k'], rows: [['a']] },
      { name: 'rows', columns: ['k'], rows: [['a']], truncated: true, row_count: 9 },
      { name: 'cols', columns: ['k'], rows: [['a'], ['b']], truncated: true, column_count: 4 },
      { name: 'both', columns: ['k'], rows: [['a']], truncated: true, row_count: 9, column_count: 4 },
      { name: 'bare', columns: ['k'], rows: [['a']], truncated: true },
    ];
    const base = searchResult();
    const result = { ...base, structuredContent: { ...base.structuredContent, meta: { ...base.structuredContent.meta, aggregations } } };
    const v = await openView('results', {}, SEARCH_INPUT, result);
    assert.deepEqual([...v.doc.querySelectorAll('h3')].map((h) => h.textContent), [
      'Aggregation: whole',
      'Aggregation: rows (showing 1 of 9 rows)',
      'Aggregation: cols (showing 1 of 4 columns)',
      'Aggregation: both (showing 1 of 9 rows and 1 of 4 columns)',
      'Aggregation: bare (truncated)',
    ]);
  });

  test('prefixed sub-aggregation columns and bucket keys are shown', async () => {
    const aggregations = [
      { name: 'm', columns: ['value', 'keys'], rows: [[3, ['a', 'b']]] },
      { name: 'by_host', columns: ['key', 'doc_count', 'agg:meta', 'agg:price_as_string'], rows: [['h1', 5, 1, '9.0']] },
    ];
    const base = searchResult();
    const result = { ...base, structuredContent: { ...base.structuredContent, meta: { ...base.structuredContent.meta, aggregations } } };
    const v = await openView('results', {}, SEARCH_INPUT, result);
    const tables = [...v.doc.querySelectorAll('h3 + *')];
    const cells = (t) => [...t.querySelectorAll('tbody tr.row td:not(.select)')].map((td) => td.textContent);
    const heads = (t) => [...t.querySelectorAll('thead th')].map((th) => th.textContent).join(' ');
    assert.deepEqual(cells(tables[0]), ['3', '["a","b"]']);
    assert.match(heads(tables[1]), /agg:meta.*agg:price_as_string/);
    assert.deepEqual(cells(tables[1]), ['h1', '5', '1', '9.0']);
  });

  test('server notes for aggregations without a table are shown', async () => {
    const base = searchResult();
    const meta = { ...base.structuredContent.meta, aggregation_notes: ['aggregation m (matrix_stats) is not shown; see the text result'] };
    const v = await openView('results', {}, SEARCH_INPUT, { ...base, structuredContent: { ...base.structuredContent, meta } });
    assert.equal(v.doc.querySelector('.agg-note').textContent, 'Aggregation m (matrix_stats) is not shown; see the text result.');
  });
});

describe('failed in-view calls', () => {
  test('a failed PPL re-run keeps the chart, dimmed, with the error in a banner', async () => {
    const input = { opensearch_cluster_name: '', query: 'source=logs | stats count() by service', size: 0 };
    const ok = pplResult(input.query, ['count()', 'service'], [[3, 'checkout'], [2, 'search']], ['bigint', 'string']);
    const v = await openView('results', { serverTools: {} }, input, ok);
    v.doc.querySelector('details.ppl-editor textarea').value = 'source=no-such-index | head 1';
    v.doc.querySelector('button.ppl-run').click();
    await v.reply('tools/call', { isError: true, content: [{ type: 'text', text: ERRORS.ppl_404 }] });
    assert.equal(v.doc.querySelector('.banner .error-summary').textContent, 'OpenSearch returned 404: no such index [no-such-index]');
    assert.ok(v.doc.getElementById('app').classList.contains('stale'));
    assert.equal(v.doc.querySelector('.stale-label').textContent, 'Showing previous result for: source=logs | stats count() by service');
    assert.equal(v.doc.querySelectorAll('svg.chart rect.bar').length, 2);
  });
});

describe('time series', () => {
  const span = (h) => `2026-11-01 ${String(h).padStart(2, '0')}:00:00`;
  test('count series split by category share the x domain, with empty buckets drawn at 0', async () => {
    const q = 'source=ts | stats count() by span(@timestamp, 1h), service';
    const rows = [[1, span(0), 'a'], [2, span(1), 'a'], [3, span(3), 'a'], [2, span(0), 'b'], [1, span(1), 'b']];
    const v = await openView('results', {}, {}, pplResult(q, ['count()', 'span(@timestamp,1h)', 'service'], rows, ['bigint', 'timestamp', 'string']));
    const paths = [...v.doc.querySelectorAll('.time-series path.line')].map((p) => p.getAttribute('d'));
    assert.equal(paths.length, 2);
    const ends = paths.map((d) => d.trim().split(/[ML]/).filter(Boolean).pop().split(' ')[0]);
    assert.equal(ends[0], ends[1]);
    assert.ok(paths.every((d) => (d.match(/M/g) || []).length === 1));
    assert.equal(v.doc.querySelector('.chart-note').textContent, '3 empty buckets shown as 0 (PPL omits empty buckets).');
    assert.deepEqual([...v.doc.querySelectorAll('.y-tick')].map((t) => t.textContent), ['0', '1', '2', '3']);
    assert.equal(v.doc.querySelector('.y-label').textContent, 'count()');
  });

  test('more than 7 count series draw the 6 largest plus Other, which sums the rest', async () => {
    const q = 'source=ts | stats count() by span(@timestamp, 1h), service';
    const rows = [];
    for (let s = 0; s < 10; s++) for (const h of [0, 1]) rows.push([s + 1, span(h), 'svc' + s]);
    const v = await openView('results', {}, {}, pplResult(q, ['count()', 'span(@timestamp,1h)', 'service'], rows, ['bigint', 'timestamp', 'string']));
    const legend = [...v.doc.querySelectorAll('.legend > .legend-item')].map((s) => s.textContent);
    assert.deepEqual(legend, ['svc9', 'svc8', 'svc7', 'svc6', 'svc5', 'svc4', 'Other (4 series)']);
    assert.equal(v.doc.querySelectorAll('.time-series path.line').length, 7);
    assert.equal(v.doc.querySelector('.series-note').textContent, 'The 6 largest of 10 series are drawn; the rest are summed as Other.');
  });

  test('more than 7 non-count series draw the 7 largest and say the rest are in the table', async () => {
    const q = 'source=ts | stats avg(b) by span(@timestamp, 1h), service';
    const rows = [];
    for (let s = 0; s < 9; s++) for (const h of [0, 1]) rows.push([s + 0.5, span(h), 'svc' + s]);
    const v = await openView('results', {}, {}, pplResult(q, ['avg(b)', 'span', 'service'], rows, ['double', 'timestamp', 'string']));
    assert.equal(v.doc.querySelectorAll('.time-series path.line').length, 7);
    assert.equal(v.doc.querySelector('.series-note').textContent, 'The 7 largest of 9 series are drawn; see the table for the rest.');
  });

  test('distinct-count series are not summed into Other', async () => {
    const q = 'source=ts | stats dc(user) by span(@timestamp, 1h), service';
    const rows = [];
    for (let s = 0; s < 9; s++) for (const h of [0, 1]) rows.push([s + 1, span(h), 'svc' + s]);
    const v = await openView('results', {}, {}, pplResult(q, ['dc(user)', 'span', 'service'], rows, ['bigint', 'timestamp', 'string']));
    assert.equal(v.doc.querySelector('.series-note').textContent, 'The 7 largest of 9 series are drawn; see the table for the rest.');
    assert.ok(![...v.doc.querySelectorAll('.legend-item')].some((b) => /Other/.test(b.textContent)));
  });

  test('non-count series break at missing buckets instead of bridging them', async () => {
    const q = 'source=ts | stats avg(bytes) by span(@timestamp, 1h)';
    const rows = [[10.5, span(0)], [11, span(1)], [12, span(4)], [9, span(5)]];
    const v = await openView('results', {}, {}, pplResult(q, ['avg(bytes)', 'span'], rows, ['double', 'timestamp']));
    const d = v.doc.querySelector('.time-series path.line').getAttribute('d');
    assert.equal((d.match(/M/g) || []).length, 2);
    assert.equal(v.doc.querySelector('.chart-note').textContent, 'Gaps mark missing buckets.');
  });

  const at = (s) => `2026-11-01 00:00:${String(s).padStart(2, '0')}`;
  test('raw rows without span() draw one continuous line with no fill and no note', async () => {
    const q = 'source=logs | fields @timestamp, latency';
    const rows = [0, 1, 3, 4, 9, 10, 17, 30, 31, 45].map((s, i) => [at(s), i + 0.5]);
    const v = await openView('results', {}, {}, pplResult(q, ['@timestamp', 'latency'], rows, ['timestamp', 'double']));
    const d = v.doc.querySelector('.time-series path.line').getAttribute('d');
    assert.equal((d.match(/M/g) || []).length, 1);
    assert.equal(v.doc.querySelector('.chart-note').textContent, '');
  });

  test('a count column without span() is not filled', async () => {
    const q = 'source=logs | stats count() by @timestamp';
    const rows = [[1, at(0)], [2, at(1)], [3, at(5)]];
    const v = await openView('results', {}, {}, pplResult(q, ['count()', '@timestamp'], rows, ['bigint', 'timestamp']));
    assert.equal(v.doc.querySelector('.chart-note').textContent, '');
    const d = v.doc.querySelector('.time-series path.line').getAttribute('d');
    assert.equal((d.match(/[ML]/g) || []).length, 3);
  });

  test('the y axis extends below 0 and no point drops into the x labels', async () => {
    const q = 'source=ts | stats avg(delta) by span(@timestamp, 1h)';
    const rows = [[-5, '2026-11-01 00:00:00'], [3, '2026-11-01 01:00:00'], [-12.5, '2026-11-01 02:00:00']];
    const v = await openView('results', {}, {}, pplResult(q, ['avg(delta)', 'span'], rows, ['double', 'timestamp']));
    const ticks = [...v.doc.querySelectorAll('.y-tick')].map((t) => Number(t.textContent));
    assert.ok(ticks[0] <= -12.5 && ticks[ticks.length - 1] >= 3, JSON.stringify(ticks));
    const ys = v.doc.querySelector('path.line').getAttribute('d').match(/-?\d+(\.\d+)? (-?\d+(\.\d+)?)/g).map((p) => Number(p.split(' ')[1]));
    assert.ok(ys.every((y) => y >= 12 && y <= 280 - 54), JSON.stringify(ys));
  });

  test('a split with too many values is not charted and says why', async () => {
    const q = 'source=ts | stats count() by span(@timestamp, 1h), host';
    const rows = [];
    for (let s = 0; s < 51; s++) rows.push([1, '2026-11-01 00:00:00', 'h' + s], [2, '2026-11-01 01:00:00', 'h' + s]);
    const v = await openView('results', {}, {}, pplResult(q, ['count()', 'span', 'host'], rows, ['bigint', 'timestamp', 'string']));
    assert.equal(v.doc.querySelector('.chart-card'), null);
    assert.match(v.doc.querySelector('.notice.chart-skipped').textContent, /^Not charted: host has 51 distinct values, more than the 50/);
  });

  test('a single series is drawn in the accent; several use the palette', async () => {
    const q = 'source=ts | stats count() by span(@timestamp, 1h)';
    const one = await openView('results', {}, {}, pplResult(q, ['count()', 'span'], [[1, '2026-11-01 00:00:00'], [3, '2026-11-01 01:00:00']], ['bigint', 'timestamp']));
    const line = one.doc.querySelector('svg.chart path.line');
    assert.ok(line.classList.contains('series-accent'));
    assert.ok(one.doc.querySelector('svg.chart path.area').classList.contains('series-accent'));
    assert.ok(one.doc.querySelector('.legend .swatch').classList.contains('series-accent'));
    assert.equal(one.doc.querySelectorAll('svg.chart [class*="series-0"]').length, 0);
    const two = await openView('results', {}, {}, pplResult(q + ', host', ['count()', 'span', 'host'],
      [[1, '2026-11-01 00:00:00', 'a'], [2, '2026-11-01 01:00:00', 'a'], [3, '2026-11-01 00:00:00', 'b'], [4, '2026-11-01 01:00:00', 'b']], ['bigint', 'timestamp', 'string']));
    assert.deepEqual([...two.doc.querySelectorAll('svg.chart path.line')].map((p) => p.getAttribute('class')), ['line series-0', 'line series-1']);
    const css = read('common.css');
    assert.match(css, /\.series-accent \{ stroke: var\(--os-accent-fill\); fill: var\(--os-accent-fill\); color: var\(--os-accent-fill\); \}/);
    assert.match(css, /svg\.chart \.bar \{ fill: var\(--os-accent-fill\);/);
  });

  test('a replaced chart stops observing resizes', async () => {
    const input = { opensearch_cluster_name: '', query: 'source=logs | stats count() by service', size: 0 };
    const ok = pplResult(input.query, ['count()', 'service'], [[3, 'checkout'], [2, 'search']], ['bigint', 'string']);
    const v = await openView('results', { serverTools: {} }, input, ok);
    const first = v.window.observers.filter((o) => o.nodes.some((n) => n.classList && n.classList.contains('chart-wrap')));
    assert.equal(first.length, 1);
    v.doc.querySelector('button.refresh').click();
    await v.reply('tools/call', ok);
    first[0].cb([]);
    assert.equal(first[0].disconnected, true);
    const live = v.window.observers.filter((o) => !o.disconnected && o.nodes.some((n) => n.classList && n.classList.contains('chart-wrap')));
    live.forEach((o) => o.cb([]));
    assert.equal(live.length, 1);
    assert.equal(live[0].disconnected, false);
  });
});

describe('bar charts', () => {
  const barRows = [[50, 'checkout'], [30, 'search'], [20, 'payments']];
  const bars = (q, columns, extra) => pplResult(q, columns, barRows, ['bigint', 'string'], extra);
  const pcts = (v) => [...v.doc.querySelectorAll('.bar-chart text.bar-pct')].map((t) => t.textContent);
  const labels = (v) => [...v.doc.querySelectorAll('.bar-chart text.bar-label')].map((t) => t.textContent);

  test('bar shares appear for count and sum over every group, with one decimal and a labelled column', async () => {
    const v = await openView('results', {}, {}, bars('source=x | stats count() by service', ['count()', 'service']));
    assert.deepEqual(pcts(v), ['50.0%', '30.0%', '20.0%']);
    assert.equal(v.doc.querySelector('.bar-chart text.share-head').textContent, '% of total');
    const sum = await openView('results', {}, {}, bars('source=x | stats sum(bytes) as total by service', ['total', 'service']));
    assert.equal(pcts(sum).length, 3);
  });

  test('distinct counts and averages get no share', async () => {
    for (const [q, col] of [['source=x | stats dc(user) by service', 'dc(user)'], ['source=x | stats distinct_count(user) as users by service', 'users'],
      ['source=x | stats avg(latency) by service', 'avg(latency)']]) {
      const v = await openView('results', {}, {}, bars(q, [col, 'service']));
      assert.deepEqual(pcts(v), [], q);
      assert.equal(v.doc.querySelector('.bar-chart text.share-head'), null, q);
    }
  });

  test('no share when only some groups are returned or the result is truncated', async () => {
    for (const q of ['source=x | stats count() by service | sort - `count()` | head 2', 'source=x | top 3 service',
      'source=x | stats count() by service | where `count()` > 10']) {
      const v = await openView('results', {}, {}, bars(q, ['count()', 'service']));
      assert.deepEqual(pcts(v), [], q);
    }
    const cut = await openView('results', {}, {}, bars('source=x | stats count() by service', ['count()', 'service'],
      { meta: { query: 'source=x | stats count() by service', column_types: ['bigint', 'string'], truncated: true, row_count: 9 } }));
    assert.deepEqual(pcts(cut), []);
  });

  test('bars are ranked by value unless the query sorts them', async () => {
    const rows = [[20, 'payments'], [50, 'checkout'], [null, 'unknown'], [30, 'search']];
    const ranked = await openView('results', {}, {}, pplResult('source=x | stats count() by service', ['count()', 'service'], rows, ['bigint', 'string']));
    assert.deepEqual(labels(ranked), ['checkout', 'search', 'payments', 'unknown']);
    const sorted = await openView('results', {}, {}, pplResult('source=x | stats count() by service | sort service', ['count()', 'service'], rows, ['bigint', 'string']));
    assert.deepEqual(labels(sorted), ['payments', 'checkout', 'unknown', 'search']);
  });

  test('rare and top bars keep the order the query returns', async () => {
    const rare = await openView('results', {}, {}, pplResult('source=x | rare service', ['service', 'count'],
      [['search', 1], ['payments', 4], ['checkout', 9]], ['string', 'bigint']));
    assert.deepEqual(labels(rare), ['search', 'payments', 'checkout']);
    const top = await openView('results', {}, {}, pplResult('source=x | top 3 service', ['service', 'count'],
      [['checkout', 9], ['payments', 4], ['search', 1]], ['string', 'bigint']));
    assert.deepEqual(labels(top), ['checkout', 'payments', 'search']);
  });

  test('PPL titles describe the result, not the source', async () => {
    const v = await openView('results', {}, {}, bars('source=web-logs | stats count() by service', ['count()', 'service']));
    assert.equal(v.doc.querySelector('header .title').textContent, 'count() by service');
    const rows = await openView('results', {}, {}, pplResult('source=web-logs | fields a', ['a'], [['x'], ['y']], ['string']));
    assert.equal(rows.doc.querySelector('header .title').textContent, 'Rows from web-logs');
  });

  test('the selected Chart/Table segment keeps the raised tab, not the inverse pressed style', async () => {
    const v = await openView('results', {}, {}, bars('source=x | stats count() by service', ['count()', 'service']));
    const pressed = v.doc.querySelector('.seg button[aria-pressed="true"]');
    assert.ok(pressed);
    const css = read('common.css');
    const generic = /(button\[aria-pressed="true"\]:not\(\.chip\)[^{]*)\{([^}]*)\}/.exec(css);
    assert.match(generic[2], /--os-bg-inverse/);
    assert.equal(pressed.matches(generic[1].trim()), false);
    const other = v.doc.createElement('button');
    other.setAttribute('aria-pressed', 'true');
    v.doc.body.appendChild(other);
    assert.equal(other.matches(generic[1].trim()), true);
    assert.match(css, /\.seg button\[aria-pressed="true"\] \{ background: var\(--os-bg\);/);
  });

  test('Chart and Table switch views and keep the choice across a refresh', async () => {
    const input = { opensearch_cluster_name: '', query: 'source=x | stats count() by service', size: 0 };
    const ok = bars(input.query, ['count()', 'service']);
    const v = await openView('results', { serverTools: {} }, input, ok);
    const [chart, table] = v.doc.querySelectorAll('.seg button');
    table.click();
    assert.equal(v.doc.querySelector('.chart-card').hidden, true);
    assert.equal(v.doc.querySelector('.table-wrap').hidden, false);
    v.doc.querySelector('button.refresh').click();
    await v.reply('tools/call', ok);
    assert.equal(v.doc.querySelector('.chart-card').hidden, true);
    assert.equal(chart.isConnected, false);
  });
});

describe('nested objects', () => {
  test('the view shows dotted columns and Copy JSON follows them', async () => {
    const v = await openView('results', {}, SEARCH_INPUT, searchResult({
      columns: ['_index', '_id', 'user'], rows: [['logs', 'd1', { id: 'u-1', geo: { country: 'US' } }], ['logs', 'd2', { id: 'u-2' }]],
    }));
    assert.deepEqual(headerNames(v.doc), ['_index', '_id', 'user.id', 'user.geo']);
    assert.deepEqual(JSON.parse(await copied(v, 'button.copy-json'))[0], { _index: 'logs', _id: 'd1', 'user.id': 'u-1', 'user.geo': { country: 'US' } });
  });

  test('dotted columns from nested objects escape formulas in headers and values', async () => {
    const v = await openView('results', {}, SEARCH_INPUT, searchResult({
      columns: ['_index', '@user'], rows: [['logs', { id: '=cmd|calc', name: '\uff1dSUM(A1)' }], ['logs', { id: 'ok', name: '-1' }]],
    }));
    assert.deepEqual(headerNames(v.doc), ['_index', '@user.id', '@user.name']);
    assert.equal(await copied(v, 'button.copy-csv'), "_index,'@user.id,'@user.name\r\nlogs,'=cmd|calc,'\uff1dSUM(A1)\r\nlogs,ok,'-1\r\n");
  });
});

describe('integers beyond 2^53', () => {
  const big = ['9007199254740993', '9223372036854775807'];
  test('PPL bigint columns and flattened nested fields', async () => {
    const ppl = await openView('results', {}, {}, pplResult('source=x', ['id', 'n'], [[big[0], 1], ['12', 2]], ['bigint', 'int'], {}));
    assert.deepEqual(columnCells(ppl.doc, 0), ['9,007,199,254,740,993', '12']);
    const nested = await openView('results', {}, SEARCH_INPUT, searchResult({
      columns: ['_index', 'user'], rows: [['logs', { id: big[1] }], ['logs', { id: 7 }]],
      meta: { index: 'logs', total: 2, from: 0, integer_strings: ['user.id'] },
    }));
    assert.deepEqual(columnCells(nested.doc, 1), ['9,223,372,036,854,775,807', '7']);
  });
});

describe('paging labels', () => {
  const page = async (meta, rows) => {
    const v = await openView('results', { serverTools: {} }, SEARCH_INPUT, searchResult({ rows, meta: { index: 'logs', total_relation: 'eq', ...meta } }));
    return v.doc.querySelector('.page-label').textContent;
  };
  test('empty index and past-the-end pages', async () => {
    assert.equal(await page({ total: 0, from: 0 }, []), 'No hits');
    assert.equal(await page({ total: 20, from: 20 }, []), 'No hits after hit 20 of 20');
    assert.equal(await page({ total: 6, from: 0 }, [['logs', 'd1', 'x']]), 'hit 1 of 6');
  });

  test('next is disabled on the last page and previous on the first', async () => {
    const v = await openView('results', { serverTools: {} }, SEARCH_INPUT, searchResult({ meta: { index: 'logs', total: 2, total_relation: 'eq', from: 0 } }));
    assert.equal(v.doc.querySelector('button.page-prev').disabled, true);
    assert.equal(v.doc.querySelector('button.page-next').disabled, true);
  });
});

describe('accessibility', () => {
  test('every form control has an accessible name, including the PPL editor', async () => {
    const views = [
      await openView('results', { updateModelContext: { text: {} }, serverTools: {}, openLinks: {} }, SEARCH_INPUT, searchResult()),
      await openView('results', { serverTools: {} }, { query: 'source=x' }, pplResult('source=x', ['a'], [['x']], ['string'])),
    ];
    for (const v of views) {
      const unnamed = [...v.doc.querySelectorAll('input, select, textarea, button')].filter((c) =>
        !(c.getAttribute('aria-label') || '').trim() && !c.closest('label') && !c.textContent.trim());
      assert.deepEqual(unnamed.map((c) => c.outerHTML), []);
    }
  });

  test('the query is shown as text with its commands set off', async () => {
    const v = await openView('results', {}, {}, pplResult('source=x | where a = "<b>"', ['a'], [['x']], ['string']));
    const pre = v.doc.querySelector('pre.query');
    assert.equal(pre.textContent, 'source=x | where a = "<b>"');
    assert.deepEqual([...pre.querySelectorAll('.kw')].map((k) => k.textContent), ['source', 'where']);
    assert.equal(pre.querySelectorAll('b').length, 0);
  });
});
