/* A two-token score example. Self-scores can be fixed to 3: the shared matrix
 * [[3,s],[s,3]] is positive definite for every slider setting, hence a Gram
 * matrix of shared Q/K vectors. Separate projections can realize [[3,s],[.2,3]].
 * Only off-diagonal, pre-softmax scores are shown.
 */
(() => {
  'use strict';
  const root = document.getElementById('attention-directions');
  if (!root) return;
  const names = ['Triangle', 'Circle'];
  const paths = ['M24 7 L6 39 L42 39 Z', 'M39 24 A15 15 0 1 1 9 24 A15 15 0 1 1 39 24'];
  const token = (i) =>
    `<span class="ad-token"><svg class="cv-shape" viewBox="0 0 48 48" aria-hidden="true"><path d="${paths[i]}" fill="none" stroke="#34343c" stroke-width="3" stroke-linejoin="round"/></svg>${names[i]}</span>`;
  const formula = (tex) =>
    window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
  root.querySelectorAll('[data-kind]').forEach((panel) => {
    panel.querySelector('.ad-matches').innerHTML = [0, 1]
      .map(
        (i) =>
          `<div class="ad-match" data-direction="${i}" style="--item-color:${i ? '#b25a16' : '#2c5fd1'}">${token(i)}${token(1 - i)}<div class="ad-score"><output></output><div class="cv-bar"><span></span></div></div></div>`,
      )
      .join('');
    panel.querySelector('.ad-equation').innerHTML = formula(
      panel.dataset.kind === 'shared'
        ? 'k_{\\triangle}^{T}k_{\\circ} = k_{\\circ}^{T}k_{\\triangle}'
        : 'q_{\\triangle}^{T}k_{\\circ} \\;\\text{vs.}\\; q_{\\circ}^{T}k_{\\triangle}',
    );
  });
  function render() {
    const forward = Number(root.querySelector('#direction-score').value);
    root.querySelector('[data-forward-score]').textContent = forward.toFixed(1);
    root.querySelectorAll('[data-kind]').forEach((panel) => {
      const scores = [forward, panel.dataset.kind === 'shared' ? forward : 0.2];
      panel.querySelectorAll('[data-direction]').forEach((row, i) => {
        row.dataset.score = String(scores[i]);
        row.querySelector('output').textContent = scores[i].toFixed(1);
        row.querySelector('.cv-bar span').style.width = `${50 * scores[i]}%`;
      });
    });
  }
  root.querySelector('#direction-score').addEventListener('input', render);
  render();
})();
