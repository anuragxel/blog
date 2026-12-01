/* The comparison counts K/V projection pairs, not total decoder FLOPs. Both
 * paths perform the current query's attention lookup over the entire prefix.
 * Inputs are fixed causal-layer activations; cached rows are never recomputed.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-cache');
  if (!root) return;
  const { matrix, multiply, weights } = window.ProjectionFigures;
  const inputs = [
    [1, 2],
    [2, 1],
    [1, 3],
    [3, 1],
    [2, 3],
    [3, 2],
  ];
  let count = 0,
    cached = [];
  const project = (x) => ({ k: multiply([x], weights.k)[0], v: multiply([x], weights.v)[0] });
  const row = (pair, i, work) =>
    `<tr data-token="${i + 1}" data-work="${work}" data-key="${JSON.stringify(pair.k)}" data-value="${JSON.stringify(pair.v)}"><th scope="row">${i + 1}</th><td>${matrix([pair.k])}</td><td>${matrix([pair.v])}</td><td class="pc-status">${work === 'compute' ? 'Compute' : 'Reuse'}</td></tr>`;
  function lookup(pairs) {
    const q = multiply([inputs[count - 1]], weights.q)[0];
    const scores = pairs.map((p) => p.k.reduce((s, k, i) => s + k * q[i], 0) / Math.sqrt(2));
    const exps = scores.map((s) => Math.exp(s - Math.max(...scores))),
      sum = exps.reduce((a, b) => a + b, 0);
    return [0, 1].map((j) => pairs.reduce((s, p, i) => s + (exps[i] / sum) * p.v[j], 0));
  }
  function render() {
    const fresh = inputs.slice(0, count).map(project);
    const off = root.querySelector('[data-cache="off"]'),
      on = root.querySelector('[data-cache="on"]');
    off.querySelector('tbody').innerHTML = fresh.map((pair, i) => row(pair, i, 'compute')).join('');
    on.querySelectorAll('tbody tr').forEach((tr) => {
      tr.dataset.work = 'reuse';
      tr.querySelector('.pc-status').textContent = 'Reuse';
    });
    const table = on.querySelector('tbody');
    for (let i = table.children.length; i < count; i++)
      table.insertAdjacentHTML(
        'beforeend',
        row(cached[i], i, i === count - 1 ? 'compute' : 'reuse'),
      );
    for (const [panel, pairs] of [
      [off, fresh],
      [on, cached],
    ]) {
      const output = lookup(pairs);
      panel.dataset.output = JSON.stringify(output);
      panel.querySelector('.pc-result').innerHTML = matrix([output]);
    }
    off.querySelector('.pc-count').textContent = `${count} K/V pairs computed`;
    on.querySelector('.pc-count').textContent = `1 K/V pair computed · ${count - 1} reused`;
    root.querySelector('.pc-step').textContent = `Processing token ${count}`;
    root.querySelector('.pc-reading').textContent =
      `The current query reads all ${count} key/value pairs in both cases.`;
    root.dataset.count = String(count);
    root.querySelector('[data-next]').disabled = count === inputs.length;
  }
  function next() {
    if (count === inputs.length) return;
    cached.push(project(inputs[count]));
    count++;
    render();
  }
  function reset() {
    count = 3;
    cached = inputs.slice(0, count).map(project);
    root.querySelector('[data-cache="on"] tbody').innerHTML = '';
    render();
  }
  root.querySelector('[data-next]').addEventListener('click', next);
  root.querySelector('[data-reset]').addEventListener('click', reset);
  reset();
})();
