/* Tiny numeric helpers for the examples, not a model implementation. */
(() => {
  'use strict';
  const math = (tex) =>
    window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
  const number = (x) => Number(x.toFixed(2)).toString();
  const matrix = (rows) =>
    `<span class="pv-matrix" role="img" aria-label="${rows.map((r) => r.map(number).join(', ')).join('; ')}" style="grid-template-columns:repeat(${rows[0].length},auto)">${rows
      .flat()
      .map((x) => `<span>${number(x)}</span>`)
      .join('')}</span>`;
  const multiply = (a, b) =>
    a.map((row) => b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)));
  const weights = {
    q: [
      [0, 1],
      [1, 0],
    ],
    k: [
      [1, 0],
      [1, 1],
    ],
    v: [
      [2, 0],
      [0, 1],
    ],
  };
  const labels = (root) =>
    root
      .querySelectorAll('[data-tex-label]')
      .forEach((el) => (el.innerHTML = math(el.dataset.texLabel)));
  window.ProjectionFigures = { math, number, matrix, multiply, weights, labels };
})();
