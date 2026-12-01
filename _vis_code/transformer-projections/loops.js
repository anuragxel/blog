/* A small untrained block: residual one-head attention, then a residual tanh MLP.
 * Six 2×2 matrices = 24 weight entries. No bias, layer norm, position encoding or
 * causal mask. Eight passes are shown; this is not a demonstration of task quality.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-loops');
  if (!root) return;
  const { matrix, multiply, weights } = window.ProjectionFigures;
  const wo = [
      [0.25, 0],
      [0, 0.25],
    ],
    w1 = [
      [0.5, -0.25],
      [0.25, 0.5],
    ],
    w2 = [
      [0.2, 0],
      [0, 0.2],
    ];
  const initial = [
    [0.2, 0.8],
    [0.9, 0.1],
  ];
  let input = initial.map((r) => [...r]),
    pass = 1,
    output;
  function block(x) {
    const q = multiply(x, weights.q),
      k = multiply(x, weights.k),
      v = multiply(x, weights.v);
    const a = q.map((query) => {
      const scores = k.map((key) => query.reduce((s, n, i) => s + n * key[i], 0) / Math.sqrt(2));
      const exp = scores.map((s) => Math.exp(s - Math.max(...scores))),
        sum = exp.reduce((a, b) => a + b, 0);
      return exp.map((e) => e / sum);
    });
    const attention = multiply(multiply(a, v), wo),
      y = x.map((row, i) => row.map((n, j) => n + attention[i][j]));
    const hidden = multiply(y, w1).map((row) => row.map(Math.tanh)),
      mlp = multiply(hidden, w2);
    return y.map((row, i) => row.map((n, j) => n + mlp[i][j]));
  }
  const rows = (x) =>
    x
      .map(
        (row, i) =>
          `<div class="pl-row" style="--item-color:${i ? '#b25a16' : '#2c5fd1'}"><span>Token ${i + 1}</span>${matrix([row])}</div>`,
      )
      .join('');
  function render() {
    output = block(input);
    root.dataset.input = JSON.stringify(input);
    root.dataset.output = JSON.stringify(output);
    root.dataset.pass = String(pass);
    root.querySelector('.pl-input-label').textContent = `Input to pass ${pass}`;
    root.querySelector('.pl-output-label').textContent = `Output of pass ${pass}`;
    root.querySelector('.pl-input').innerHTML = rows(input);
    root.querySelector('.pl-output').innerHTML = rows(output);
    root.querySelector('.pl-pass').textContent = `Pass ${pass} of 8`;
    root.querySelector('[data-pass]').disabled = pass === 8;
  }
  root.querySelector('[data-pass]').addEventListener('click', () => {
    if (pass === 8) return;
    input = output.map((r) => [...r]);
    pass++;
    render();
  });
  root.querySelector('[data-reset]').addEventListener('click', () => {
    input = initial.map((r) => [...r]);
    pass = 1;
    render();
  });
  render();
})();
