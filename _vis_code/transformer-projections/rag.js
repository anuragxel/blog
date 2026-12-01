/* Predrawn answers for a fictional event illustrate grounding in retrieved text.
 * No language model runs here, and the comparison does not claim a measured
 * hallucination rate or that models always guess without retrieval.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-rag');
  if (!root) return;
  const locations = ['Bristol', 'Leeds'];
  let selected = 0;
  function render() {
    const city = locations[selected];
    root.dataset.city = city;
    root.querySelector('[data-reference-city]').textContent = city;
    root.querySelector('[data-answer-city]').textContent = city;
  }
  root.querySelector('[data-reference]').addEventListener('click', () => {
    selected = 1 - selected;
    render();
  });
  render();
})();
