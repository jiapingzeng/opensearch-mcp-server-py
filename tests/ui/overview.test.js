// Copyright OpenSearch Contributors
// SPDX-License-Identifier: Apache-2.0

// Tests for the cluster overview view (src/tools/ui/overview.js and health_card.js).
'use strict';
const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const { flush, load, openView } = require('./helpers');

const OV_CAPS = { serverTools: {}, message: { text: {} } };
function table(columns, rows, types, extra = {}) {
  return { status: 'ok', columns, rows, meta: { source: 'x', column_types: types }, ...extra };
}
function overviewResult(over = {}) {
  const sections = {
    health: { status: 'ok', data: { cluster_name: 'demo', status: 'yellow', number_of_nodes: 2, unassigned_shards: 1, active_shards_percent_as_number: 75 } },
    nodes: table(['name', 'ip', 'heap.percent'], [['n1', '10.0.0.1', 40], ['n2', '10.0.0.2', 72]], ['string', 'string', 'number']),
    indices: table(['health', 'index', 'docs.count', 'store.size'], [['yellow', 'logs', 6, 7000], ['green', 'orders', 20, 5000]], ['string', 'string', 'number', 'bytes'],
      { summary: { count: 2, by_health: { green: 1, yellow: 1 }, docs: 26, store_bytes: 12000, largest: [['logs', 7000], ['orders', 5000]] } }),
    shards: table(['index', 'shard', 'prirep', 'state', 'docs', 'store', 'node', 'unassigned.reason', 'unassigned.for'],
      [['logs', '0', 'r', 'UNASSIGNED', null, null, null, 'INDEX_CREATED', '1m'], ['logs', '0', 'p', 'STARTED', 6, 7000, 'n2', null, null], ['orders', '0', 'p', 'STARTED', 20, 5000, 'n1', null, null]],
      ['string', 'string', 'string', 'string', 'number', 'bytes', 'string', 'string', 'string'],
      { summary: { total: 3, by_state: { STARTED: 2, UNASSIGNED: 1 }, unassigned: 1, unassigned_by_reason: { INDEX_CREATED: 1 }, per_node: { n1: { primaries: 1, replicas: 0 }, n2: { primaries: 1, replicas: 0 } } },
        explanations: [{ index: 'logs', shard: 0, primary: false, can_allocate: 'no', explanation: 'cannot allocate', nodes: [{ node: 'n2', decision: 'no', reasons: ['a copy of this shard is already allocated to this node'] }] }] }),
    allocation: table(['shards', 'disk.percent', 'node'], [[1, 90, 'n1'], [1, 20, 'n2'], [1, null, 'UNASSIGNED']], ['number', 'number', 'string']),
    ...(over.sections || {}),
  };
  return {
    content: [{ type: 'text', text: 'summary' }],
    structuredContent: {
      kind: 'cluster_overview', version: 1, cluster: over.cluster === undefined ? 'c1' : over.cluster, tool: 'ClusterOverviewTool', refreshable: true,
      requested: over.requested || ['health', 'nodes', 'indices', 'shards', 'allocation'], sections,
      intent: 'Why yellow?', ...(over.extra || {}),
    },
  };
}
const OV_INPUT = { opensearch_cluster_name: 'c1', intent: 'Why yellow?' };
const sectionText = (v, name) => v.doc.querySelector('.section-' + name).textContent;
const lastCall = (v) => v.request('tools/call');

describe('cluster overview', () => {
  test('renders every section with summary counts, explanations and a disk warning', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    assert.deepEqual([...v.doc.querySelectorAll('section.section h2')].map((h) => h.textContent), ['Health', 'Nodes', 'Indices', 'Shards', 'Disk allocation']);
    assert.match(v.doc.querySelector('header').textContent, /Cluster overview: demo/);
    assert.match(v.doc.querySelector('header').textContent, /cluster: c1/);
    assert.equal(v.doc.querySelector('.section-health .status-badge').textContent, 'yellow');
    assert.match(sectionText(v, 'indices'), /2 indices1 green1 yellow26 documents11\.7 KiB total/);
    assert.match(sectionText(v, 'shards'), /Unassigned shards \(1\)/);
    assert.match(sectionText(v, 'shards'), /Reasons: INDEX_CREATED 1/);
    assert.match(v.doc.querySelector('.explanation').textContent, /logs\[0\] replica: can allocate no.*n2 \(no\): a copy/);
    assert.match(sectionText(v, 'allocation'), /1 node at or above 85% disk use .*: n1\./);
    assert.equal(v.doc.querySelector('.intent').textContent, 'Why yellow?');
  });

  test('a failed section shows its error in place while the others render', async () => {
    const err = 'Error getting nodes: TransportError(500, \'{"error":{"reason":"node stats failed"},"status":500}\')';
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: { nodes: { status: 'error', error: err }, allocation: { status: 'disabled', tool: 'GetAllocationTool' } } }));
    assert.equal(v.doc.querySelector('.section-nodes .error-summary').textContent, 'OpenSearch returned 500: node stats failed');
    assert.equal(v.doc.querySelectorAll('.section-nodes table').length, 0);
    assert.match(sectionText(v, 'allocation'), /needs GetAllocationTool, which is not enabled/);
    assert.ok(v.doc.querySelector('.section-indices table'));
    assert.ok(v.doc.querySelector('.section-shards table'));
  });

  test('a section that throws while rendering is contained', async () => {
    const bad = { status: 'ok', columns: null, rows: [], meta: {} };
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: { nodes: bad } }));
    assert.match(sectionText(v, 'nodes'), /could not be shown .*the other sections are unaffected/);
    assert.ok(v.doc.querySelector('.section-indices table'));
  });

  test('refreshing one section sends only that section and replaces only it', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    const indicesNode = v.doc.querySelector('.section-indices');
    v.doc.querySelector('.section-nodes button.section-refresh').click();
    await flush();
    const call = lastCall(v);
    assert.deepEqual(call.params, { name: 'ClusterOverviewTool', arguments: { opensearch_cluster_name: 'c1', intent: 'Why yellow?', sections: ['nodes'] } });
    assert.equal(v.doc.querySelector('.section-nodes .section-status').textContent, 'Refreshing\u2026');
    const fresh = overviewResult({ requested: ['nodes'], sections: { nodes: table(['name', 'heap.percent'], [['n9', 5]], ['string', 'number']) } });
    v.deliver({ id: call.id, result: fresh });
    await flush();
    assert.match(sectionText(v, 'nodes'), /n9/);
    assert.match(v.doc.querySelector('.section-nodes .section-status').textContent, /^refreshed \d\d:\d\d:\d\d UTC$/);
    assert.equal(v.doc.querySelector('.section-indices'), indicesNode);
  });

  test('a failed section refresh keeps the old data, dimmed, with the error', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    v.doc.querySelector('.section-shards button.section-refresh').click();
    await flush();
    v.deliver({ id: lastCall(v).id, result: { isError: true, content: [{ type: 'text', text: 'boom' }] } });
    await flush();
    assert.equal(v.doc.querySelector('.section-shards .section-error .error-summary').textContent, 'boom');
    assert.ok(v.doc.querySelector('.section-shards .section-body.stale table'));
    assert.match(sectionText(v, 'shards'), /Showing the previous result/);
  });

  test('Refresh all re-calls the tool with the original arguments', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    v.doc.querySelector('button.refresh-all').click();
    await flush();
    assert.deepEqual(lastCall(v).params, { name: 'ClusterOverviewTool', arguments: OV_INPUT });
    assert.equal(v.doc.querySelectorAll('header button.refresh').length, 1);
  });

  test('clicking a node filters shards and disk use; clearing restores them', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    const nodeButton = [...v.doc.querySelectorAll('.section-nodes button.row-action')].find((b) => b.textContent === 'n1');
    assert.equal(nodeButton.getAttribute('aria-label'), 'Filter by node n1');
    nodeButton.click();
    assert.match(v.doc.querySelector('.filter-bar').textContent, /node: n1/);
    assert.equal(v.doc.querySelectorAll('.section-nodes tbody tr.row').length, 1);
    assert.equal(v.doc.querySelectorAll('.section-allocation tbody tr.row').length, 1);
    assert.match(sectionText(v, 'shards'), /On n1: 1 primary, 0 replicas\./);
    assert.match(sectionText(v, 'shards'), /Shards matching the filter \(1\)/);
    v.doc.querySelector('.filter-bar button.clear-filters').click();
    assert.ok(v.doc.querySelector('.filter-bar').hidden);
    assert.equal(v.doc.querySelectorAll('.section-allocation tbody tr.row').length, 3);
    assert.equal([...v.doc.querySelectorAll('.section-allocation button.row-action')].map((b) => b.textContent).join(), 'n1,n2');
  });

  test('clicking an unassigned shard filters by its index', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    v.doc.querySelector('.section-shards button.row-action').click();
    assert.match(v.doc.querySelector('.filter-bar').textContent, /index: logs/);
    assert.deepEqual([...v.doc.querySelectorAll('.section-indices tbody tr.row')].map((r) => r.textContent.includes('logs')), [true]);
  });

  test('a section refresh that resolves after Refresh all does not overwrite the newer data', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    v.doc.querySelector('.section-nodes button.section-refresh').click(); await flush();
    const slow = lastCall(v);
    v.doc.querySelector('button.refresh-all').click(); await flush();
    const all = lastCall(v);
    assert.notEqual(all.id, slow.id);
    v.deliver({ id: all.id, result: overviewResult({ sections: { nodes: table(['name'], [['n7']], ['string']) } }) });
    await flush();
    v.deliver({ id: slow.id, result: overviewResult({ requested: ['nodes'], sections: { nodes: table(['name'], [['n9']], ['string']) } }) });
    await flush();
    assert.match(sectionText(v, 'nodes'), /n7/);
    assert.doesNotMatch(sectionText(v, 'nodes'), /n9/);
    assert.ok(!v.doc.querySelector('.section-nodes button.section-refresh').disabled);
  });

  test('without serverTools there are no refresh buttons and a degraded notice', async () => {
    const v = await openView('overview', {}, OV_INPUT, overviewResult());
    assert.equal(v.doc.querySelectorAll('button.section-refresh, button.refresh-all, button.refresh').length, 0);
    assert.match(v.doc.querySelector('.notice.degraded').textContent, /Ask the assistant to run ClusterOverviewTool again/);
    assert.ok(v.doc.querySelector('.section-nodes table'));
  });

  test('a host-context change keeps filters and the rendered DOM', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    [...v.doc.querySelectorAll('.section-nodes button.row-action')][1].click();
    const node = v.doc.querySelector('.section-shards');
    v.deliver({ method: 'ui/notifications/host-context-changed', params: { theme: 'light' } });
    await flush();
    assert.equal(v.doc.documentElement.dataset.theme, 'light');
    assert.equal(v.doc.querySelector('.section-shards'), node);
    assert.match(v.doc.querySelector('.filter-bar').textContent, /node: n2/);
  });

  test('truncated sections say so; unknown versions and omitted markers are handled', async () => {
    const idx = overviewResult().structuredContent.sections.indices;
    let v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: { indices: { ...idx, meta: { ...idx.meta, truncated: true, row_count: 900 } } } }));
    assert.match(sectionText(v, 'indices'), /Showing 2 of 900 rows; the text tools \(ListIndexTool\) return everything\./);
    v = await openView('overview', OV_CAPS, OV_INPUT, { content: [], structuredContent: { ...overviewResult().structuredContent, version: 2 } });
    assert.match(v.doc.getElementById('app').textContent, /view format version 2/);
    v = await openView('overview', OV_CAPS, OV_INPUT, { content: [{ type: 'text', text: 'x' }], structuredContent: { kind: 'cluster_overview', version: 1, omitted: 'too_large', bytes: 2097152, tool: 'ClusterOverviewTool' } });
    assert.match(v.doc.getElementById('app').textContent, /too large to show here \(2\.0 MiB\)/);
  });

  test('hostile names render as text with hidden characters marked', async () => {
    const nodes = table(['name'], [['<img src=x onerror=alert(1)>\u202e']], ['string']);
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: { nodes } }));
    assert.equal(v.doc.querySelectorAll('img').length, 0);
    assert.equal(v.doc.querySelector('.section-nodes button.row-action').textContent, '<img src=x onerror=alert(1)>\u27e6U+202E\u27e7');
  });
});

describe('design pass: overview', () => {
  test('filtering leaves the health section and its focus alone; an indices refresh updates only its tiles', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    const health = v.doc.querySelector('.section-health');
    const refresh = health.querySelector('button.section-refresh');
    refresh.focus();
    v.doc.querySelector('.section-nodes button.row-action').click();
    assert.equal(v.doc.querySelector('.section-health'), health);
    assert.equal(v.doc.activeElement, refresh);
    assert.equal(v.doc.querySelector('.kpi-indices .kpi-value').textContent, '2');
    v.doc.querySelector('.section-indices button.section-refresh').click();
    await flush();
    const fresh = overviewResult({ requested: ['indices'], sections: { indices: table(['health', 'index', 'docs.count', 'store.size'], [['green', 'a', 1, 10], ['green', 'b', 1, 10], ['green', 'c', 1, 10]],
      ['string', 'string', 'number', 'bytes'], { summary: { count: 3, by_health: { green: 3 }, docs: 3, store_bytes: 30, largest: [] } }) } });
    v.deliver({ id: lastCall(v).id, result: fresh });
    await flush();
    assert.equal(v.doc.querySelector('.section-health'), health);
    assert.equal(v.doc.querySelector('.section-health .section-refresh'), refresh);
    assert.equal(v.doc.querySelector('.kpi-indices .kpi-value').textContent, '3');
  });

  test('no header status badge; zero secondary counters hidden; disk bars mark only the high watermark', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: {
      health: { status: 'ok', data: { cluster_name: 'demo', status: 'yellow', number_of_nodes: 2, unassigned_shards: 0, relocating_shards: 0, number_of_pending_tasks: 3, active_shards_percent_as_number: 75 } } } }));
    assert.equal(v.doc.querySelector('header .status-badge'), null);
    assert.ok(v.doc.querySelector('.section-health .metric.number_of_pending_tasks'));
    assert.equal(v.doc.querySelector('.section-health .metric.relocating_shards'), null);
    assert.equal(v.doc.querySelector('.section-health .metric.unassigned_shards .value').textContent, '0', 'primary tiles show zero');
    const marks = [...v.doc.querySelectorAll('.section-allocation .usage-mark')];
    assert.ok(marks.length > 0 && marks.every((m) => m.style.left === '90%'));
    assert.match(marks[0].title, /High disk watermark, 90%/);
  });

  test('nodes show name, roles, heap, cpu and disk by default', async () => {
    const cols = ['name', 'ip', 'node.role', 'cluster_manager', 'heap.percent', 'ram.percent', 'cpu', 'load_1m', 'load_5m', 'load_15m', 'disk.used_percent'];
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: { nodes: table(cols, [['n1', '10.0.0.1', 'dimr', '*', 40, 70, 5, 0.1, 0.1, 0.1, 20]], cols.map((c, i) => (i < 4 ? 'string' : 'number'))) } }));
    assert.deepEqual([...v.doc.querySelectorAll('.section-nodes th button.sort')].map((b) => b.textContent), ['name', 'node.role', 'heap.percent', 'cpu', 'disk.used_percent']);
  });

  test('the no-unassigned-shards note is in the success colour', async () => {
    const shards = table(['index', 'shard', 'prirep', 'state', 'node'], [['logs', '0', 'p', 'STARTED', 'n1']], ['string', 'string', 'string', 'string', 'string'],
      { summary: { total: 1, by_state: { STARTED: 1 }, unassigned: 0 } });
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult({ sections: { shards } }));
    const note = [...v.doc.querySelectorAll('.section-shards div')].find((d) => d.textContent === 'No unassigned shards.');
    // jsdom cascades but leaves var() unresolved; resolve it against :root, where hosts send no success colour.
    const root = v.window.getComputedStyle(v.doc.documentElement);
    const resolve = (value) => value.replace(/var\((--[\w-]+)(?:,\s*((?:[^()]|\((?:[^()]|\([^()]*\))*\))*))?\)/g,
      (_, name, fallback) => resolve(root.getPropertyValue(name).trim() || fallback || ''));
    assert.equal(resolve(v.window.getComputedStyle(note).color), '#6DCCB1', 'dark-theme success colour');
  });
});

describe('overview without other views', () => {
  test('index names are plain cells and the view sends no messages', async () => {
    const v = await openView('overview', OV_CAPS, OV_INPUT, overviewResult());
    assert.equal(v.doc.querySelectorAll('.section-indices button.row-action').length, 0);
    assert.match(v.doc.querySelector('.section-indices .largest-indices').textContent, /logs/);
    v.doc.querySelector('.section-nodes button.row-action').click();
    await flush();
    assert.equal(v.request('ui/message'), undefined);
  });
});

describe('formatting', () => {
  const { window: w } = load('overview', { assembled: false });

  test('formatPercent keeps one decimal and never rounds non-zero to 0', () => {
    assert.equal(w.formatPercent(64.28571428571429), '64.3%');
    assert.equal(w.formatPercent(100), '100%');
    assert.equal(w.formatPercent(12.34), '12.3%');
    assert.equal(w.formatPercent(0.01), '<0.1%');
    assert.equal(w.formatPercent(-0), '0%');
  });
});
