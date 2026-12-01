/* Full multi-head attention with h*d_k=d, two-layer 4d MLPs and untied embeddings.
 * No bias or normalization parameters. Head count is fixed at eight.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-parameters');
  if (!root) return;
  const groups = [
    ['Q / K / V weights', '#2c5fd1'],
    ['Output projections', '#8455b0'],
    ['MLP weights', '#b25a16'],
    ['Input / output embeddings', '#238164'],
  ];
  const format = (n) => `${(n / 1e6).toFixed(1)}M`;
  root.querySelector('.pp-bar').innerHTML = groups
    .map((g, i) => `<span data-part="${i}" style="--item-color:${g[1]}"></span>`)
    .join('');
  root.querySelector('.pp-breakdown').innerHTML = groups
    .map(
      (g, i) =>
        `<div class="pp-item" data-group="${i}" style="--item-color:${g[1]}"><span class="pp-color"></span><span>${g[0]}</span><output></output></div>`,
    )
    .join('');
  function render() {
    const layers = Number(root.querySelector('input').value),
      d = Number(root.querySelector('select').value);
    const counts = [3 * layers * d * d, layers * d * d, 8 * layers * d * d, 2 * 32000 * d],
      total = counts.reduce((a, b) => a + b, 0);
    root.dataset.total = String(total);
    root.dataset.counts = JSON.stringify(counts);
    root.querySelector('.pp-total').textContent = `${format(total)} parameters`;
    root.querySelector('[data-layers]').textContent = layers;
    counts.forEach((count, i) => {
      root.querySelector(`[data-part="${i}"]`).style.width = `${(100 * count) / total}%`;
      const output = root.querySelector(`[data-group="${i}"] output`);
      output.textContent = format(count);
      output.title = count.toLocaleString('en-US');
    });
  }
  root.addEventListener('input', render);
  root.addEventListener('change', render);
  render();
})();
