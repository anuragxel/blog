/* Hand-chosen vision features stand for two images. The adapter multiplication
 * is real; no vision encoder or language model is run by the illustration.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-adapter');
  if (!root) return;
  const { labels, matrix, multiply } = window.ProjectionFigures;
  const examples = [
      [
        [1, 0, 2],
        [0, 1, 1],
      ],
      [
        [0, 2, 1],
        [2, 1, 0],
      ],
    ],
    adapter = [
      [1, 0],
      [0, 1],
      [0.5, 0.5],
    ],
    text = [
      [1, 0],
      [0, 1],
    ];
  let selected = 0;
  labels(root);
  root.querySelector('.pa-weights').innerHTML = matrix(adapter);
  const rows = (data, label, cls) =>
    data
      .map(
        (row, i) =>
          `<div class="pa-row ${cls}"><span>${label} ${i + 1}</span>${matrix([row])}</div>`,
      )
      .join('');
  function render() {
    const z = examples[selected],
      bypass = root.querySelector('[data-bypass]').checked,
      visual = bypass ? z : multiply(z, adapter);
    root.dataset.bypass = String(bypass);
    root.dataset.image = String(selected);
    root.dataset.visual = JSON.stringify(visual);
    root.querySelector('.pa-image').textContent = `Example image ${selected + 1}`;
    root.querySelector('.pa-input').innerHTML = rows(z, 'Patch', 'pa-visual');
    root.querySelector('.pa-model-input').innerHTML =
      rows(visual, 'Visual', 'pa-visual') + rows(text, 'Text', 'pa-text');
    root.querySelector('.pa-formula').hidden = bypass;
    root.querySelector('.pa-bypassed').hidden = !bypass;
    root.querySelector('.pa-status').textContent = bypass
      ? 'Width mismatch: visual rows have 3 coordinates.'
      : 'All rows have 2 coordinates.';
  }
  root.querySelector('[data-image]').addEventListener('click', () => {
    selected = 1 - selected;
    render();
  });
  root.querySelector('[data-bypass]').addEventListener('change', render);
  render();
})();
