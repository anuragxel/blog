/* Standard multi-head attention (h*d_k=d), a two-matrix 4d MLP, and untied
 * embeddings. Bias/norm parameters and residual paths are omitted. */
(() => {
  'use strict';
  const root = document.getElementById('projection-parameters');
  if (!root) return;
  const { math } = window.ProjectionFigures;
  const number = (n) => n.toLocaleString('en-US');
  root.querySelectorAll('[data-symbol]').forEach((el) => (el.innerHTML = math(el.dataset.symbol)));
  function render() {
    const layers = Number(root.querySelector('input').value),
      d = Number(root.querySelector('select').value),
      dk = d / 8;
    const shapes = {
      embedding: [32000, d],
      unembedding: [d, 32000],
      q: [d, dk],
      k: [d, dk],
      v: [d, dk],
      o: [d, d],
      mlp1: [d, 4 * d],
      mlp2: [4 * d, d],
    };
    root.querySelectorAll('[data-matrix]').forEach((node) => {
      const [rows, cols] = shapes[node.dataset.matrix],
        count = rows * cols;
      node.dataset.count = String(count);
      node.dataset.shape = JSON.stringify([rows, cols]);
      node.querySelector('.pp-shape').textContent = `${number(rows)} × ${number(cols)}`;
      node.querySelector('.pp-count').textContent = number(count);
    });
    const layerTotal = 12 * d * d,
      counts = [3 * layers * d * d, layers * d * d, 8 * layers * d * d, 64000 * d];
    const total = counts.reduce((a, b) => a + b, 0);
    root.dataset.counts = JSON.stringify(counts);
    root.dataset.total = String(total);
    root.dataset.layerTotal = String(layerTotal);
    root.querySelector('[data-layer-count]').textContent = layers;
    root.querySelector('[data-layers]').textContent = layers;
    root.querySelector('[data-stack] .pp-count').textContent = number(layers * layerTotal);
    root.querySelector('[data-layer-total]').textContent =
      `${number(layerTotal)} parameters per layer`;
    root.querySelector('.pp-head-total').textContent = `${number(3 * d * dk)} parameters per head`;
    root.querySelector('.pp-mlp-total').textContent = `${number(8 * d * d)} parameters in the MLP`;
    root.querySelector('.pp-total').textContent = `Total: ${number(total)} parameters`;
  }
  root.addEventListener('input', render);
  root.addEventListener('change', render);
  render();
})();
