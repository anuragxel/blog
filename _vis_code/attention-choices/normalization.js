/* Sliders set exp(score) directly, avoiding a second concept in a figure about
 * normalization. All are strictly positive. The [0.1,1] range keeps both results
 * on a fixed 0–130 axis. Scalar values make the convex hull a visible interval.
 */
(() => {
  'use strict';
  const root = document.getElementById('attention-normalization');
  if (!root) return;
  const values = [20, 40, 60],
    colors = ['#2c5fd1', '#b25a16', '#238164'];
  const weights = [1, 1, 1];
  const number = (x) => Number(x.toFixed(2)).toString();
  const position = (value) => 30 + (360 * value) / 130;
  function render() {
    const total = weights.reduce((a, b) => a + b, 0);
    const sum = weights.reduce((s, w, i) => s + w * values[i], 0);
    const terms = weights
      .map(
        (w, i) =>
          `<span class="an-term" style="--item-color:${colors[i]}">${number(w)} × ${values[i]}</span>`,
      )
      .join(' + ');
    root.querySelector('.an-arithmetic').innerHTML =
      `<div>Weighted sum: ${terms} = <strong>${number(sum)}</strong></div><div>Total weight: ${weights.map(number).join(' + ')} = <strong>${number(total)}</strong></div>`;
    weights.forEach(
      (w, i) => (root.querySelector(`[data-weight-value="${i}"]`).textContent = number(w)),
    );
    root.querySelectorAll('[data-kind]').forEach((panel) => {
      const normalized = panel.dataset.kind === 'softmax';
      const output = normalized ? sum / total : sum;
      panel.dataset.output = String(output);
      panel.dataset.total = String(normalized ? 1 : total);
      panel.querySelector('.an-calculation').textContent = normalized
        ? `${number(sum)} ÷ ${number(total)} = ${number(output)}`
        : `Result = ${number(output)}`;
      let drawing = `<rect x="${position(20)}" y="65" width="${position(60) - position(20)}" height="18" fill="#e1e8f4"/><path d="M30 74 H390" stroke="#a1a1aa"/><text x="30" y="105" text-anchor="middle">0</text><text x="390" y="105" text-anchor="middle">130</text>`;
      values.forEach(
        (v, i) =>
          (drawing += `<circle cx="${position(v)}" cy="74" r="4" fill="${colors[i]}"/><text x="${position(v)}" y="105" text-anchor="middle">${v}</text>`),
      );
      drawing += `<path d="M${position(output)} 45 V74" stroke="#18181b"/><circle cx="${position(output)}" cy="45" r="6" fill="#18181b"/><text x="${position(output)}" y="25" text-anchor="middle" style="fill:#18181b">Result</text>`;
      panel.querySelector('.cv-drawing').innerHTML =
        `<svg viewBox="0 0 420 120" role="img" aria-label="Result ${number(output)}. Stored values run from 20 to 60.">${drawing}</svg>`;
    });
  }
  root.addEventListener('input', (event) => {
    if (!event.target.matches('[data-weight]')) return;
    weights[Number(event.target.dataset.weight)] = Number(event.target.value);
    render();
  });
  render();
})();
