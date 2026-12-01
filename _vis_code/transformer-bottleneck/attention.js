/* Connectivity and row counts only: this figure does not assign attention scores.
 * A colored output border identifies the query slot, not unchanged token contents.
 */
(() => {
  'use strict';
  const root = document.getElementById('token-attention');
  if (!root) return;
  const xColors = ['#2c5fd1', '#b25a16', '#238164', '#8455b0', '#c04458'];
  const yColors = ['#008ca8', '#bb4e8c', '#787024', '#6a74ab', '#4c7467'];
  const state = { x: 3, y: 4, query: 0, added: null };
  const panels = [...root.querySelectorAll('[data-kind]')];
  const row = (i) => 76 + 43 * i;
  function math(x, y, width, tex) {
    const content = window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
    return `<foreignObject x="${x}" y="${y}" width="${width}" height="28"><div xmlns="http://www.w3.org/1999/xhtml" class="tv-math" style="font-size:14px">${content}</div></foreignObject>`;
  }
  function slot(x, y, tex, color, classes = '') {
    return `<g style="--token-color:${color}" class="${classes}"><rect class="tv-slot" x="${x}" y="${y - 14}" width="48" height="28" rx="3"/>${math(x, y - 14, 48, tex)}</g>`;
  }
  function render() {
    panels.forEach((panel) => {
      const self = panel.dataset.kind === 'self';
      const sources = self ? state.x : state.y,
        colors = self ? xColors : yColors;
      const selectedY = row(state.query);
      let drawing = '';
      [
        [40, 'Queries', 'from X'],
        [161, 'Keys', self ? 'from X' : 'from Y'],
        [235, 'Values', self ? 'from X' : 'from Y'],
        [367, 'Outputs', ''],
      ].forEach(([x, label, source]) => {
        drawing += `<text x="${x}" y="20" text-anchor="middle">${label}</text><text x="${x}" y="38" text-anchor="middle">${source}</text>`;
      });
      for (let j = 0; j < sources; j++) {
        const y = row(j),
          color = colors[j];
        drawing += `<path class="tv-edge" stroke="${xColors[state.query]}" opacity=".65" d="M 64 ${selectedY} C 95 ${selectedY}, 108 ${y}, 137 ${y}"/>`;
        drawing += `<path class="tv-edge" stroke="${color}" stroke-dasharray="3 3" d="M 185 ${y} H 211"/>`;
        drawing += `<path class="tv-edge" stroke="${color}" opacity=".65" d="M 259 ${y} C 290 ${y}, 311 ${selectedY}, 343 ${selectedY}"/>`;
        const added =
          (self && state.added === 'x' && j === sources - 1) ||
          (!self && state.added === 'y' && j === sources - 1);
        drawing += slot(137, y, `k_{${j + 1}}`, color, added ? 'tv-new' : '');
        drawing += slot(211, y, `v_{${j + 1}}`, color, added ? 'tv-new' : '');
      }
      for (let i = 0; i < state.x; i++) {
        const y = row(i),
          color = xColors[i],
          selected = i === state.query;
        const added = state.added === 'x' && i === state.x - 1 ? 'tv-new' : '';
        drawing += `<g class="tv-query ${added}" data-query="${i}" tabindex="0" role="button" aria-label="Follow query ${i + 1}" aria-pressed="${selected}">${slot(16, y, `q_{${i + 1}}`, color)}</g>`;
        drawing += `<g style="--token-color:${color}" class="${added}"><rect class="tv-slot ${selected ? 'tv-selected' : ''}" x="343" y="${y - 14}" width="48" height="28" rx="3"/>${math(343, y - 14, 48, `o_{${i + 1}}`)}</g>`;
      }
      panel.querySelector('.tv-drawing').innerHTML =
        `<svg viewBox="0 0 420 280" role="group" aria-label="${self ? 'Self' : 'Cross'}-attention: ${state.x} queries, ${sources} keys and values, ${state.x} outputs">${drawing}</svg>`;
      panel.querySelector('.tv-summary').textContent =
        `${state.x} queries → ${state.x} outputs · ${sources} source tokens`;
    });
    root.querySelector('[data-action="add-x"]').disabled = state.x === 5;
    root.querySelector('[data-action="add-y"]').disabled = state.y === 5;
  }
  root.addEventListener('click', (event) => {
    const query = event.target.closest('[data-query]'),
      action = event.target.closest('[data-action]');
    const panel = query?.closest('[data-kind]').dataset.kind;
    state.added = null;
    if (query) state.query = Number(query.dataset.query);
    else if (action?.dataset.action === 'add-x' && state.x < 5) {
      state.x++;
      state.added = 'x';
      state.query = state.x - 1;
    } else if (action?.dataset.action === 'add-y' && state.y < 5) {
      state.y++;
      state.added = 'y';
    } else if (action?.dataset.action === 'reset') Object.assign(state, { x: 3, y: 4, query: 0 });
    else return;
    render();
    if (query) root.querySelector(`[data-kind="${panel}"] [data-query="${state.query}"]`).focus();
  });
  root.addEventListener('keydown', (event) => {
    const query = event.target.closest('[data-query]');
    if (query && ['Enter', ' '].includes(event.key)) {
      event.preventDefault();
      query.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    }
  });
  render();
})();
