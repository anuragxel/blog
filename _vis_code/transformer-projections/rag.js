/* Word/punctuation tokens and d=2 are illustrative; no tokenizer or encoder runs. */
(() => {
  'use strict';
  const root = document.getElementById('projection-rag');
  if (!root) return;
  const { math, matrix, weights } = window.ProjectionFigures;
  const question = ['Where', 'is', 'the', 'launch', '?'],
    passage = ['The', 'launch', 'is', 'in', 'Bristol', '.'];
  let retrieved = false;
  root.querySelector('.pr-weights').innerHTML = ['q', 'k', 'v']
    .map(
      (name) =>
        `<div class="pr-weight"><span class="pv-label">${math('W_' + name.toUpperCase())}</span>${matrix(weights[name])}</div>`,
    )
    .join('');
  function render() {
    const tokens = question.concat(retrieved ? passage : []);
    root.dataset.rows = String(tokens.length);
    root.querySelector('.pr-rows').innerHTML = tokens
      .map(
        (token, i) =>
          `<div class="pr-row ${i >= question.length ? 'pv-change' : ''}" data-source="${i < question.length ? 'question' : 'retrieval'}" style="--item-color:${i < question.length ? '#2c5fd1' : '#b25a16'};--cell-fill:${i < question.length ? '#eaf0fe' : '#fbf0e5'}"><span>${token}</span><i aria-hidden="true"></i><i aria-hidden="true"></i></div>`,
      )
      .join('');
    root.querySelector('.pr-size').textContent = `${tokens.length} tokens × 2 coordinates`;
    root.querySelector('[data-retrieval-legend]').hidden = !retrieved;
    const button = root.querySelector('[data-retrieval]');
    button.textContent = retrieved ? 'Remove retrieved passage' : 'Add retrieved passage';
    button.setAttribute('aria-pressed', String(retrieved));
  }
  root.querySelector('[data-retrieval]').addEventListener('click', () => {
    retrieved = !retrieved;
    render();
  });
  render();
})();
