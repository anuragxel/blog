/* Requested off-diagonal scores are 1, others 0. Fixing self-scores to 3 makes
 * every mirrored matrix positive definite, hence realizable as X W W^T X^T.
 * Separate projections can realize the directed matrix (take X=I, W_K=I).
 * Graphs show raw scores only; row-normalized attention need not be symmetric.
 */
(() => {
  'use strict';
  const root = document.getElementById('attention-directions');
  if (!root) return;
  const positions = [
      [210, 45],
      [80, 205],
      [340, 205],
    ],
    colors = ['#2c5fd1', '#b25a16', '#238164'];
  const requests = [
      [0, 1],
      [1, 2],
      [2, 0],
    ],
    enabled = [true, false, false];
  const math = (x, y, tex) =>
    `<foreignObject x="${x - 24}" y="${y - 15}" width="48" height="30"><div xmlns="http://www.w3.org/1999/xhtml" class="cv-math" style="font-size:16px">${window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex}</div></foreignObject>`;
  function connection(from, to, forced, id) {
    const a = positions[from],
      b = positions[to],
      dx = b[0] - a[0],
      dy = b[1] - a[1],
      length = Math.hypot(dx, dy),
      ux = dx / length,
      uy = dy / length;
    const color = forced ? '#71717a' : colors[from];
    const start = [a[0] + 25 * ux, a[1] + 25 * uy],
      end = [b[0] - 25 * ux, b[1] - 25 * uy],
      control = [(a[0] + b[0]) / 2 - uy * 30, (a[1] + b[1]) / 2 + ux * 30];
    const marker = `${id}-${from}-${to}`;
    return `<defs><marker id="${marker}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="${color}"/></marker></defs><path data-edge="${from}-${to}" data-forced="${forced}" d="M ${start.join(' ')} Q ${control.join(' ')} ${end.join(' ')}" fill="none" stroke="${color}" stroke-width="2.5" ${forced ? 'stroke-dasharray="5 5"' : ''} marker-end="url(#${marker})"/>`;
  }
  function render() {
    root.querySelectorAll('[data-kind]').forEach((panel) => {
      const shared = panel.dataset.kind === 'shared',
        id = `directions-${panel.dataset.kind}`;
      let drawing = '';
      requests.forEach(([from, to], i) => {
        if (enabled[i]) {
          drawing += connection(from, to, false, id);
          if (shared) drawing += connection(to, from, true, id);
        }
      });
      positions.forEach(([x, y], i) => {
        drawing += `<g style="--item-color:${colors[i]}"><circle cx="${x}" cy="${y}" r="23" fill="#fafaf9" stroke="${colors[i]}" stroke-width="2"/>${math(x, y, `x_${'ABC'[i]}`)}</g>`;
      });
      panel.querySelector('.cv-drawing').innerHTML =
        `<svg viewBox="0 0 420 255" role="img" aria-label="${shared ? 'Shared projections also force every reverse score' : 'Separate projections allow just the requested directions'}">${drawing}</svg>`;
      const count = enabled.filter(Boolean).length;
      panel.querySelector('.cv-summary').textContent = shared
        ? `${count} reverse ${count === 1 ? 'score' : 'scores'} forced`
        : `${count} directed ${count === 1 ? 'request' : 'requests'}`;
    });
    root
      .querySelectorAll('[data-link]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(enabled[Number(button.dataset.link)])),
      );
  }
  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-link]');
    if (button) {
      const i = Number(button.dataset.link);
      enabled[i] = !enabled[i];
      render();
    }
  });
  render();
})();
