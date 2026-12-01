/* Two-dimensional example, not a training simulation.
 * W_K = I and M_h^T = R(theta_h) / .22, so K_j = x_j and
 * x_i^T M_h x_j = (M_h^T x_i)^T K_j.
 * Moving an arrow changes M_h, not the token embeddings. Query changes preserve M_h.
 * Arrow lengths are schematic; their directions determine the displayed scores.
 * Output colors encode source coefficients, not numerical value vectors.
 */
(() => {
  'use strict';
  const root = document.getElementById('soft-knn-heads');
  if (!root) return;
  const ns = 'http://www.w3.org/2000/svg',
    tau = 2 * Math.PI;
  const colors = ['#2c5fd1', '#b25a16', '#238164', '#8455b0'];
  const points = [0, 30, 90, 160].map((a, i) => ({
    name: 'ABCD'[i],
    color: colors[i],
    x: Math.cos((a * Math.PI) / 180),
    y: Math.sin((a * Math.PI) / 180),
  }));
  const queries = [10, 120].map((a) => (a * Math.PI) / 180);
  const state = { query: 0, queryAngle: queries[0], rotation: [0, Math.PI / 2], trace: null };
  let queryFrame = null;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const center = { x: 112, y: 145 },
    radius = 78,
    arrowLength = 98;
  const element = (name, attrs = {}, text) => {
    const node = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  function mathLabel(parent, x, y, width, tex, size = 13) {
    const box = element('foreignObject', { x, y, width, height: 30 });
    const label = document.createElement('div');
    label.className = 'kv-math';
    label.style.fontSize = `${size}px`;
    if (window.katex) window.katex.render(tex, label, { throwOnError: false });
    else label.textContent = tex;
    box.append(label);
    parent.append(box);
    return box;
  }
  const heads = [...root.querySelectorAll('[data-panel]')].map((panel, h) => {
    const graph = element('svg', {
      viewBox: '0 0 420 292',
      role: 'group',
      'aria-label': `Head ${h + 1}: fixed keys, query direction, transformed scoring direction, and attention coefficients`,
    });
    graph.append(element('text', { x: 112, y: 24, 'text-anchor': 'middle' }, 'Keys'));
    mathLabel(graph, 310, 5, 70, '\\alpha_{ij}', 16).classList.add('mh-alpha-label');
    graph.append(element('line', { x1: 18, y1: 145, x2: 217, y2: 145, class: 'mh-axis' }));
    graph.append(element('line', { x1: 112, y1: 44, x2: 112, y2: 248, class: 'mh-axis' }));
    mathLabel(graph, 210, 147, 28, 'd_1');
    mathLabel(graph, 72, 27, 28, 'd_2');
    const guide = element('line', { class: 'mh-guide' }),
      projections = element('g');
    graph.append(guide, projections);
    const arrow = element('line', { x1: center.x, y1: center.y, class: 'mh-arrow' });
    const queryArrow = element('line', { x1: center.x, y1: center.y, class: 'mh-query-arrow' });
    const queryTip = element('path', {
      d: 'M 0 0 L -9 -4 L -9 4 Z',
      class: 'mh-query-tip',
    });
    const rotationArc = element('path', { class: 'mh-rotation-arc' });
    const handle = element('g', {
      class: 'mh-handle',
      tabindex: 0,
      role: 'slider',
      'aria-label': `Rotate scoring direction for head ${h + 1}`,
      'aria-valuemin': 0,
      'aria-valuemax': 359,
    });
    handle.append(element('circle', { r: 19, fill: 'transparent' }));
    handle.append(
      element('path', { d: 'M 0 0 L -12 -5 L -12 5 Z', fill: '#18181b', 'pointer-events': 'none' }),
    );
    graph.append(rotationArc, arrow, queryArrow, queryTip, handle);
    const queryLabel = mathLabel(graph, 0, 0, 34, 'x_i', 14);
    queryLabel.classList.add('mh-query-label');
    const direction = mathLabel(graph, 0, 0, 100, `M_${h + 1}^{T}x_i`, 14);
    direction.classList.add('mh-direction');
    graph.append(element('text', { x: 251, y: 140, 'text-anchor': 'middle' }, 'softmax'));
    graph.append(
      element('path', {
        d: 'M 229 153 H 269 M 264 149 L 269 153 L 264 157',
        fill: 'none',
        stroke: '#71717a',
      }),
    );
    const band = root.querySelector(`[data-band="head${h + 1}"]`);
    const items = points.map((p, j) => {
      const x = center.x + radius * p.x,
        y = center.y - radius * p.y;
      const projection = element('line', {
        x1: x,
        y1: y,
        class: 'mh-projection',
        style: `--item-color:${p.color}`,
      });
      const foot = element('circle', { r: 3, fill: p.color });
      projections.append(projection, foot);
      const token = element('g', {
        class: 'mh-token',
        'data-item': j,
        tabindex: 0,
        role: 'button',
        'aria-label': `Highlight key K_${p.name}`,
        style: `--item-color:${p.color}`,
      });
      token.append(element('circle', { cx: x, cy: y, r: 8 }));
      mathLabel(token, x + 19 * p.x - 19, y - 19 * p.y - 15, 38, `K_${p.name}`, 14);
      graph.append(token);
      const row = element('g', { 'data-row': j, style: `--item-color:${p.color}` });
      const rowY = 74 + j * 51;
      mathLabel(row, 258, rowY - 15, 32, `K_${p.name}`, 14);
      row.append(
        element('rect', { x: 292, y: rowY - 7, width: 74, height: 14, rx: 2, fill: '#eaeaec' }),
      );
      const bar = element('rect', {
        x: 292,
        y: rowY - 7,
        width: 0,
        height: 14,
        rx: 2,
        fill: p.color,
        class: 'mh-coefficient',
      });
      const coefficient = element('text', {
        x: 411,
        y: rowY + 5,
        'text-anchor': 'end',
        class: 'kv-symbol',
      });
      row.append(bar, coefficient);
      graph.append(row);
      const part = document.createElement('span');
      part.style.background = p.color;
      band.append(part);
      return { projection, foot, token, row, bar, coefficient, part };
    });
    panel.querySelector('.kv-drawing').append(graph);
    let pointer = null;
    function rotate(event) {
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(
        graph.getScreenCTM().inverse(),
      );
      const dx = point.x - center.x,
        dy = center.y - point.y;
      if (Math.hypot(dx, dy) < 12) return;
      state.rotation[h] = Math.atan2(dy, dx) - state.queryAngle;
      render();
    }
    handle.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      finishQueryChange();
      pointer = event.pointerId;
      handle.focus();
      handle.setPointerCapture(pointer);
      rotate(event);
    });
    handle.addEventListener('pointermove', (event) => {
      if (pointer === event.pointerId) rotate(event);
    });
    handle.addEventListener('pointerup', () => {
      pointer = null;
    });
    handle.addEventListener('pointercancel', () => {
      pointer = null;
    });
    handle.addEventListener('lostpointercapture', () => {
      pointer = null;
    });
    handle.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home'].includes(event.key)) return;
      event.preventDefault();
      finishQueryChange();
      if (event.key === 'Home') state.rotation[h] = (h * Math.PI) / 2;
      else
        state.rotation[h] +=
          ((['ArrowLeft', 'ArrowUp'].includes(event.key) ? 1 : -1) * Math.PI) / 36;
      render();
    });
    return {
      h,
      guide,
      arrow,
      queryArrow,
      queryTip,
      queryLabel,
      rotationArc,
      handle,
      direction,
      items,
    };
  });
  function finishQueryChange() {
    cancelAnimationFrame(queryFrame);
    state.queryAngle = queries[state.query];
  }
  function changeQuery(index) {
    cancelAnimationFrame(queryFrame);
    state.query = index;
    state.trace = null;
    if (reducedMotion.matches) {
      state.queryAngle = queries[index];
      render();
      return;
    }
    const from = state.queryAngle;
    const delta = Math.atan2(Math.sin(queries[index] - from), Math.cos(queries[index] - from));
    const start = performance.now();
    function animate(now) {
      const t = Math.min(1, (now - start) / 350);
      state.queryAngle = from + delta * t * t * (3 - 2 * t);
      render();
      if (t < 1) queryFrame = requestAnimationFrame(animate);
    }
    queryFrame = requestAnimationFrame(animate);
  }
  function render() {
    heads.forEach((head) => {
      const queryAngle = state.queryAngle;
      const qx = Math.cos(queryAngle),
        qy = Math.sin(queryAngle);
      const angle = queryAngle + state.rotation[head.h];
      const dx = Math.cos(angle),
        dy = Math.sin(angle);
      head.queryArrow.setAttribute('x2', center.x + 56 * qx);
      head.queryArrow.setAttribute('y2', center.y - 56 * qy);
      head.queryTip.setAttribute(
        'transform',
        `translate(${center.x + 56 * qx} ${center.y - 56 * qy}) rotate(${(-queryAngle * 180) / Math.PI})`,
      );
      head.queryLabel.setAttribute('x', center.x + 38 * qx + 15 * qy - 17);
      head.queryLabel.setAttribute('y', center.y - 38 * qy + 15 * qx - 15);
      const rotation = Math.atan2(
        Math.sin(state.rotation[head.h]),
        Math.cos(state.rotation[head.h]),
      );
      head.rotationArc.dataset.rotation = String(rotation);
      head.rotationArc.setAttribute(
        'd',
        Math.abs(rotation) < 0.001
          ? ''
          : `M ${center.x + 28 * qx} ${center.y - 28 * qy} A 28 28 0 0 ${rotation < 0 ? 1 : 0} ${center.x + 28 * dx} ${center.y - 28 * dy}`,
      );
      const scores = points.map((p) => (dx * p.x + dy * p.y) / (0.22 * Math.sqrt(2)));
      const max = Math.max(...scores),
        exp = scores.map((s) => Math.exp(s - max)),
        sum = exp.reduce((a, b) => a + b, 0);
      const alpha = exp.map((v) => v / sum);
      head.guide.setAttribute('x1', center.x - arrowLength * dx);
      head.guide.setAttribute('y1', center.y + arrowLength * dy);
      head.guide.setAttribute('x2', center.x + arrowLength * dx);
      head.guide.setAttribute('y2', center.y - arrowLength * dy);
      head.arrow.setAttribute('x2', center.x + arrowLength * dx);
      head.arrow.setAttribute('y2', center.y - arrowLength * dy);
      head.handle.setAttribute(
        'transform',
        `translate(${center.x + arrowLength * dx} ${center.y - arrowLength * dy}) rotate(${(-angle * 180) / Math.PI})`,
      );
      const degrees = ((((angle % tau) + tau) % tau) * 180) / Math.PI;
      head.handle.setAttribute('aria-valuenow', Math.round(degrees) % 360);
      head.handle.setAttribute(
        'aria-valuetext',
        `${Math.round(degrees) % 360} degree scoring direction`,
      );
      head.direction.setAttribute('x', center.x + 48 * dx - 18 * dy - 50);
      head.direction.setAttribute('y', center.y - 48 * dy - 18 * dx - 18);
      head.items.forEach((item, j) => {
        const p = points[j],
          dot = p.x * dx + p.y * dy,
          weight = alpha[j];
        const x = center.x + radius * dot * dx,
          y = center.y - radius * dot * dy;
        const dim = state.trace !== null && state.trace !== j;
        item.projection.setAttribute('x2', x);
        item.projection.setAttribute('y2', y);
        item.foot.setAttribute('cx', x);
        item.foot.setAttribute('cy', y);
        [item.token, item.row, item.part].forEach((node) => (node.style.opacity = dim ? 0.25 : 1));
        item.projection.style.opacity = dim ? 0.1 : 0.65;
        item.foot.style.opacity = dim ? 0.1 : 0.9;
        item.token.setAttribute('aria-pressed', String(state.trace === j));
        item.bar.setAttribute('width', weight * 74);
        item.bar.dataset.weight = String(weight);
        item.coefficient.textContent = weight < 0.005 ? '<.01' : weight.toFixed(2);
        item.part.style.width = `${weight * 100}%`;
      });
    });
    root
      .querySelectorAll('[data-query]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(Number(button.dataset.query) === state.query)),
      );
  }
  root.addEventListener('click', (event) => {
    const query = event.target.closest('[data-query]'),
      token = event.target.closest('[data-item]'),
      reset = event.target.closest('[data-action="reset"]');
    if (query) {
      changeQuery(Number(query.dataset.query));
      return;
    } else if (token) {
      const j = Number(token.dataset.item);
      state.trace = state.trace === j ? null : j;
    } else if (reset) {
      state.query = 0;
      finishQueryChange();
      state.rotation = [0, Math.PI / 2];
      state.trace = null;
    } else return;
    render();
  });
  root.addEventListener('keydown', (event) => {
    const token = event.target.closest('[data-item]');
    if (token && ['Enter', ' '].includes(event.key)) {
      event.preventDefault();
      token.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    }
  });
  render();
})();
