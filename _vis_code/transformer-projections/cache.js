/* Earlier rows are retained in the DOM and their numeric projections are never
 * recalculated on append. Inputs stand for a head's causal layer activations.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-cache');
  if (!root) return;
  const { labels, matrix, multiply, weights } = window.ProjectionFigures;
  const inputs = [
    [1, 2],
    [2, 1],
    [1, 3],
    [3, 1],
    [2, 3],
    [3, 2],
  ];
  const table = root.querySelector('tbody');
  let count = 0;
  labels(root);
  function append() {
    if (count >= inputs.length) return;
    table.querySelectorAll('tr').forEach((row) => {
      row.dataset.new = 'false';
      row.classList.remove('pv-change');
      row.querySelector('.pc-status').textContent = 'Reused';
    });
    const x = inputs[count],
      k = multiply([x], weights.k)[0],
      v = multiply([x], weights.v)[0];
    count++;
    table.insertAdjacentHTML(
      'beforeend',
      `<tr data-token="${count}" data-new="true" data-key="${JSON.stringify(k)}" data-value="${JSON.stringify(v)}" class="pv-change"><th scope="row">${count}</th><td style="color:#b25a16">${matrix([k])}</td><td style="color:#238164">${matrix([v])}</td><td class="pc-status">New</td></tr>`,
    );
    root.querySelector('.pc-input-label').textContent = `New input: token ${count}`;
    root.querySelector('.pc-input').innerHTML = matrix([x]);
    root.dataset.count = String(count);
    root.querySelector('[data-next]').disabled = count === inputs.length;
  }
  function reset() {
    count = 0;
    table.innerHTML = '';
    append();
    append();
  }
  root.querySelector('[data-next]').addEventListener('click', append);
  root.querySelector('[data-reset]').addEventListener('click', reset);
  reset();
})();
