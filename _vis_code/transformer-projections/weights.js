(() => {
  'use strict';
  const root = document.getElementById('projection-weights');
  if (!root) return;
  const { labels, matrix, multiply, weights } = window.ProjectionFigures;
  labels(root);
  const x = [1, 2];
  root
    .querySelectorAll('[data-projection]')
    .forEach(
      (panel) =>
        (panel.querySelector('.pw-weight').innerHTML = matrix(weights[panel.dataset.projection])),
    );
  function render() {
    root.querySelector('[data-input-vector]').innerHTML = matrix([x]);
    root.querySelectorAll('[data-projection]').forEach((panel) => {
      const vector = multiply([x], weights[panel.dataset.projection]);
      panel.dataset.vector = JSON.stringify(vector[0]);
      panel.querySelector('.pw-vector').innerHTML = matrix(vector);
    });
    x.forEach((v, i) => (root.querySelector(`[data-coordinate="${i}"]`).textContent = v));
  }
  root.addEventListener('input', (event) => {
    if (!event.target.matches('[data-input]')) return;
    x[Number(event.target.dataset.input)] = Number(event.target.value);
    render();
  });
  render();
})();
