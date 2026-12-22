// Copyright OpenSearch Contributors
// SPDX-License-Identifier: Apache-2.0

// Tests for the chart helpers in src/tools/ui/charts.js, loaded through the results view.
'use strict';
const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const { read, plain, load } = require('./helpers');

describe('chart specs', () => {
  const { window: w } = load('results', { assembled: false });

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
  });

  test('explicitSort finds a sort, top or rare after the last stats', () => {
    assert.equal(w.explicitSort('source=x | sort a | stats count() by b'), false);
    assert.equal(w.explicitSort('source=x | stats count() by b | sort - `count()`'), true);
    assert.equal(w.explicitSort('source=x | sort a | head 5'), true);
    assert.equal(w.explicitSort('source=x | top 3 service'), true);
    assert.equal(w.explicitSort('source=x | rare service'), true);
    assert.equal(w.explicitSort('source=x | rare service | stats count() by service'), false);
  });
});

describe('time buckets', () => {
  const { window: w } = load('results', { assembled: false });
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

describe('keys that shadow Object.prototype', () => {
  const { window: w } = load('results', { assembled: false });

  test('countLikeColumns and span units ignore inherited names', () => {
    assert.deepEqual(plain(w.countLikeColumns(['constructor', 'toString', 'x'], '')), [false, false, false]);
    assert.equal(w.spanInterval('stats count() by span(t, 1 constructor)'), null);
  });
});

describe('series colours', () => {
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
    assert.equal(names.length, 8);
    for (const n of names) assert.ok(ratio(value(n), bg) >= 3, `${n} ${value(n)} is ${ratio(value(n), bg).toFixed(2)}:1 on ${bg}`);
    const dark = css.slice(css.indexOf(':root[data-theme="dark"] {'), css.indexOf('@media (prefers-color-scheme: dark)'));
    assert.match(dark, /--_cat-0: #54B399;/, 'the dark set keeps the OUI vis palette');
  });
});
