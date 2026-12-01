/* Scalar values make the convex hull an interval. Score range [-2,0] keeps the
 * unnormalized output within the fixed display range; no output is clipped.
 */
(() => {
  'use strict';
  const root = document.getElementById('attention-normalization');
  if (!root) return;
  const values = [20, 40, 60],
    colors = ['#2c5fd1', '#b25a16', '#238164'],
    scores = [0, 0, 0];
  const position = (value) => 30 + (360 * value) / 130;
  const formula = (tex) =>
    window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
  const math = (x, y, width, tex) =>
    `<foreignObject x="${x}" y="${y}" width="${width}" height="30"><div xmlns="http://www.w3.org/1999/xhtml" class="cv-math" style="font-size:14px">${formula(tex)}</div></foreignObject>`;
  function render() {
    const exp = scores.map(Math.exp),
      sum = exp.reduce((a, b) => a + b, 0);
    root.querySelectorAll('[data-kind]').forEach((panel) => {
      const normalized = panel.dataset.kind === 'softmax',
        weights = normalized ? exp.map((v) => v / sum) : exp;
      const output = weights.reduce((sum, w, i) => sum + w * values[i], 0),
        total = weights.reduce((a, b) => a + b, 0);
      panel.dataset.output = String(output);
      panel.dataset.total = String(total);
      let drawing = '';
      weights.forEach((w, i) => {
        const y = 26 + i * 39;
        drawing += `<g style="--item-color:${colors[i]}">${math(0, y - 14, 110, `v_${'ABC'[i]}=${values[i]}`)}<rect x="120" y="${y - 5}" width="175" height="10" fill="#eaeaec"/><rect data-weight="${i}" x="120" y="${y - 5}" width="${175 * w}" height="10" fill="${colors[i]}"/>${math(305, y - 14, 110, `${normalized ? '\\alpha' : 'w'}_{i${'ABC'[i]}}=${w.toFixed(2)}`)}</g>`;
      });
      drawing += `<rect x="${position(20)}" y="181" width="${position(60) - position(20)}" height="14" fill="#e1e8f4"/><path d="M 30 188 H 390" stroke="#a1a1aa"/>`;
      drawing +=
        '<text x="30" y="215" text-anchor="middle">0</text><text x="390" y="215" text-anchor="middle">130</text>';
      values.forEach((v, i) => {
        drawing += `<circle cx="${position(v)}" cy="188" r="4" fill="${colors[i]}"/><text x="${position(v)}" y="215" text-anchor="middle">${v}</text>`;
      });
      drawing += `<path d="M ${position(output)} 170 V 188" stroke="#18181b"/><circle class="an-output" cx="${position(output)}" cy="170" r="6" fill="#18181b"/>${math(position(output) - 20, 133, 40, 'o')}`;
      panel.querySelector('.cv-drawing').innerHTML =
        `<svg viewBox="0 0 420 235" role="img" aria-label="Output ${output.toFixed(1)} with total weight ${total.toFixed(2)}; stored values span 20 to 60">${drawing}</svg>`;
      panel.querySelector('.cv-summary').textContent =
        `Output ${output.toFixed(1)} · total weight ${total.toFixed(2)}`;
    });
    scores.forEach(
      (score, i) =>
        (root.querySelector(`[data-score-value="${i}"]`).textContent = score.toFixed(2)),
    );
  }
  root.addEventListener('input', (event) => {
    if (event.target.matches('[data-score]')) {
      scores[Number(event.target.dataset.score)] = Number(event.target.value);
      render();
    }
  });
  render();
})();
