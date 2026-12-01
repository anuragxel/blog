/* Fixed unit-circle references isolate hard versus soft selection.
 * The first figure illustrates an attention lookup with a separate query.
 * Self-attention is the special case where queries also come from the context.
 * Colors identify sources; output bands show coefficients, not class labels.
 * The query projection includes a fixed scale.
 */
(() => {
  'use strict';
  const ns = 'http://www.w3.org/2000/svg';
  const colors = ['#2c5fd1', '#b25a16', '#238164', '#8455b0', '#c04458'];
  const angles = [0, 30, 90, 160, 120].map((a) => (a * Math.PI) / 180);
  const references = angles.map((a, id) => ({
    id,
    name: String.fromCharCode(65 + id),
    color: colors[id],
    x: Math.cos(a),
    y: Math.sin(a),
  }));
  const queries = [10, 120].map((a) => ({
    x: Math.cos((a * Math.PI) / 180),
    y: Math.sin((a * Math.PI) / 180),
  }));
  function svg(name, attrs = {}, text) {
    const e = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function mathHTML(tex) {
    return window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
  }
  function mathLabel(parent, x, y, width, tex, size = 13) {
    const box = svg('foreignObject', { x, y, width, height: 30 });
    const label = document.createElement('div');
    label.className = 'kv-math';
    label.style.fontSize = `${size}px`;
    label.innerHTML = mathHTML(tex);
    box.append(label);
    parent.append(box);
    return label;
  }
  function weights(kind, query, points) {
    if (kind === 'classic') {
      const nearest = [...points]
        .sort(
          (a, b) =>
            (a.x - query.x) ** 2 +
              (a.y - query.y) ** 2 -
              ((b.x - query.x) ** 2 + (b.y - query.y) ** 2) || a.id - b.id,
        )
        .slice(0, 2);
      return points.map((p) => (nearest.includes(p) ? 0.5 : 0));
    }
    const q = { x: query.x / 0.22, y: query.y / 0.22 };
    const scores = points.map((p) => (q.x * p.x + q.y * p.y) / Math.sqrt(2));
    const max = Math.max(...scores),
      exp = scores.map((s) => Math.exp(s - max));
    const total = exp.reduce((a, b) => a + b, 0);
    return exp.map((x) => x / total);
  }
  const id = 'soft-knn-lookup';
  const root = document.getElementById(id);
  if (!root) return;
  const state = { query: 0, count: 4, trace: null };
  const panels = [...root.querySelectorAll('[data-panel]')].map((panel) => {
    const kind = panel.dataset.panel,
      classic = kind === 'classic';
    const graph = svg('svg', {
      viewBox: '0 0 420 330',
      role: 'group',
      'aria-label': classic
        ? 'Test point, reference points, labels, and prediction'
        : 'Query, keys, values, and output',
    });
    [
      [35, classic ? 'Test point' : 'Query'],
      [145, classic ? 'References' : 'Keys'],
      [250, classic ? 'Labels' : 'Values'],
      [365, classic ? 'Prediction' : 'Output'],
    ].forEach(([x, t]) => graph.append(svg('text', { x, y: 24, 'text-anchor': 'middle' }, t)));
    const paths = svg('g'),
      nodes = svg('g');
    graph.append(paths, nodes);
    const query = svg('g');
    query.append(svg('path', { d: 'M 35 150 L 44 160 L 35 170 L 26 160 Z', fill: '#18181b' }));
    mathLabel(query, 10, 175, 50, classic ? 'x_i' : 'q_i', 14);
    graph.append(query);
    const output = svg('g');
    graph.append(output);
    graph.append(
      svg('rect', {
        x: 350,
        y: 131,
        width: 30,
        height: 58,
        rx: 2,
        fill: 'none',
        stroke: '#71717a',
        'stroke-width': 1,
      }),
    );
    mathLabel(graph, 340, 195, 50, classic ? '\\hat{y}_i' : 'o_i', 14);
    mathLabel(graph, 316, 220, 98, classic ? '\\sum_j w_{ij}y_j' : '\\sum_j \\alpha_{ij}v_j');
    panel.querySelector('.kv-drawing').append(graph);
    const detail = document.createElement('div');
    detail.className = 'kv-trace';
    panel.append(detail);
    const items = references.map((p) => {
      const y = 64 + p.id * 58;
      const incoming = svg('path', {
        d: `M 45 160 C 80 160, 105 ${y}, 134 ${y}`,
        class: 'kv-path',
        style: `--item-color:${p.color}`,
      });
      const outgoing = svg('path', {
        d: `M 274 ${y} C 306 ${y}, 322 160, 348 160`,
        class: 'kv-path',
        style: `--item-color:${p.color}`,
      });
      const pairing = svg('path', {
        d: `M 156 ${y} L 224 ${y}`,
        class: 'kv-pair-link',
        style: `--item-color:${p.color}`,
      });
      paths.append(incoming, outgoing, pairing);
      const item = svg('g', {
        class: 'kv-item',
        'data-item': p.id,
        tabindex: 0,
        role: 'button',
        'aria-label': `Trace ${p.name} through this lookup`,
        style: `--item-color:${p.color}`,
      });
      item.append(svg('rect', { x: 122, y: y - 22, width: 158, height: 44, class: 'kv-hit' }));
      item.append(svg('circle', { cx: 145, cy: y, r: 9 }));
      item.append(
        svg('text', { x: 145, y: y - 16, 'text-anchor': 'middle', class: 'kv-symbol' }, p.name),
      );
      const coefficient = mathLabel(item, 157, y - 29, 68, '', 11);
      coefficient.classList.add('kv-coefficient');
      item.append(svg('rect', { x: 226, y: y - 15, width: 48, height: 30, rx: 3 }));
      mathLabel(item, 226, y - 15, 48, `${classic ? 'y' : 'v'}_${p.name}`, 14);
      nodes.append(item);
      const part = svg('rect', {
        x: 351,
        y: 132,
        width: 28,
        height: 0,
        fill: p.color,
        class: 'kv-output-part',
      });
      output.append(part);
      return { incoming, outgoing, pairing, item, coefficient, part };
    });
    return { kind, classic, detail, items };
  });
  function render() {
    const points = references.slice(0, state.count);
    panels.forEach((panel) => {
      const alpha = weights(panel.kind, queries[state.query], points);
      let offset = 132;
      panel.items.forEach((item, i) => {
        const exists = i < state.count,
          weight = alpha[i] || 0;
        const coefficient = weight > 0 && weight < 0.005 ? '<.01' : `=${weight.toFixed(2)}`;
        item.coefficient.innerHTML = mathHTML(
          `${panel.classic ? 'w' : '\\alpha'}_{ij}${coefficient}`,
        );
        const dim = state.trace !== null && state.trace !== i;
        [item.item, item.pairing].forEach((e) => (e.style.display = exists ? '' : 'none'));
        item.item.classList.toggle('kv-active', state.trace === i);
        item.item.setAttribute('aria-pressed', String(state.trace === i));
        item.item.style.opacity = dim ? 0.25 : 1;
        item.pairing.style.opacity = dim ? 0.12 : 0.6;
        [item.incoming, item.outgoing].forEach((path) => {
          path.style.strokeWidth = String(1 + 7 * weight);
          path.style.opacity =
            exists && weight > 0 ? (dim ? 0.12 : 0.25 + 0.75 * Math.min(1, weight * 2)) : 0;
        });
        item.part.setAttribute('y', offset);
        item.part.setAttribute('height', weight * 56);
        item.part.style.opacity = dim ? 0.25 : 1;
        offset += weight * 56;
      });
      if (state.trace === null) {
        panel.detail.innerHTML = panel.classic
          ? `${mathHTML('w_{ij}')}: neighbor weights`
          : `${mathHTML('\\alpha_{ij}')}: attention coefficients`;
      } else {
        const point = references[state.trace];
        panel.detail.style.setProperty('--trace-color', point.color);
        const label = panel.classic ? 'y' : 'v',
          weight = panel.classic ? 'w' : '\\alpha';
        panel.detail.innerHTML = `<span>${panel.classic ? 'reference' : 'key'} ${point.name}</span> → <span>${mathHTML(`${label}_${point.name}`)}</span>, weighted by ${mathHTML(`${weight}_{i${point.name}}`)}`;
      }
    });
    root
      .querySelectorAll('[data-query]')
      .forEach((b) =>
        b.setAttribute('aria-pressed', String(Number(b.dataset.query) === state.query)),
      );
    const add = root.querySelector('[data-action="add"]');
    if (add) add.disabled = state.count === references.length;
  }
  root.addEventListener('click', (event) => {
    const query = event.target.closest('[data-query]'),
      item = event.target.closest('[data-item]'),
      action = event.target.closest('[data-action]');
    if (query) {
      state.query = Number(query.dataset.query);
      state.trace = null;
    } else if (item) {
      const next = Number(item.dataset.item);
      state.trace = state.trace === next ? null : next;
    } else if (action?.dataset.action === 'add') {
      state.count = references.length;
      state.trace = null;
    } else if (action?.dataset.action === 'reset')
      Object.assign(state, { query: 0, count: 4, trace: null });
    else return;
    render();
  });
  root.addEventListener('keydown', (event) => {
    const item = event.target.closest('[data-item]');
    if (item && ['Enter', ' '].includes(event.key)) {
      event.preventDefault();
      item.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    }
  });
  render();
})();
