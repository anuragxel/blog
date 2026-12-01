/* Single attention lookup over 16-dimensional bipolar keys.
 * Values are 5x5 RGB vectors, so their pixel-wise blend is an actual weighted sum.
 * Hand-picked entries illustrate lookup; no training or iterative Hopfield dynamics.
 */
(() => {
  'use strict';
  const root = document.getElementById('associative-memory');
  if (!root) return;
  const colors = ['#2c5fd1', '#b25a16', '#238164'];
  const keys = ['1100110011001100', '1111111100000000', '1010010110100101'].map((s) =>
    [...s].map(Number),
  );
  const shapes = [
    '0101011111111110111000100',
    '0010011111011101111100100',
    '0010001110111110010000100',
  ];
  const rgb = [
    [44, 95, 209],
    [178, 90, 22],
    [35, 129, 100],
  ];
  const images = shapes.map((shape, i) =>
    [...shape].map((bit) => (bit === '1' ? rgb[i] : [255, 255, 255])),
  );
  const state = { cue: [...keys[0]], values: [0, 1, 2], flips: 0 };
  const math = (tex) =>
    window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
  function image(pixels, n, label) {
    return `<svg viewBox="0 0 ${n} ${n}" role="img" aria-label="${label}" shape-rendering="crispEdges">${pixels.map((p, j) => `<rect x="${j % n}" y="${Math.floor(j / n)}" width="1" height="1" fill="rgb(${p.join(',')})"/>`).join('')}</svg>`;
  }
  const cue = root.querySelector('.am-cue');
  state.cue.forEach((_, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.pixel = i;
    button.setAttribute('aria-label', `Cue row ${Math.floor(i / 4) + 1}, column ${(i % 4) + 1}`);
    cue.append(button);
  });
  root.querySelector('.am-memory').innerHTML = keys
    .map(
      (key, j) =>
        `<div class="am-entry" data-entry="${j}" style="--item-color:${colors[j]}"><button type="button" class="am-key" data-key="${j}" aria-label="Copy key ${'ABC'[j]} into query"><span class="am-label">${math(`k_${'ABC'[j]}`)}</span>${image(
          key.map((v) => (v ? [24, 24, 27] : [255, 255, 255])),
          4,
          `Stored key ${'ABC'[j]}`,
        )}</button><span aria-hidden="true">→</span><div><span class="am-label">${math(`v_${'ABC'[j]}`)}</span><div class="am-image"></div></div><div class="am-weight"><span class="am-alpha"></span><div class="am-rail"><div class="am-fill"></div></div></div></div>`,
    )
    .join('');
  function render() {
    const scores = keys.map(
      (key) => key.reduce((sum, k, i) => sum + (2 * k - 1) * (2 * state.cue[i] - 1), 0) / 4,
    );
    const max = Math.max(...scores),
      exp = scores.map((s) => Math.exp(s - max)),
      sum = exp.reduce((a, b) => a + b, 0),
      weights = exp.map((v) => v / sum);
    cue
      .querySelectorAll('button')
      .forEach((button, i) => button.setAttribute('aria-pressed', String(Boolean(state.cue[i]))));
    root.querySelectorAll('.am-entry').forEach((entry, j) => {
      entry.dataset.weight = String(weights[j]);
      entry.querySelector('.am-image').innerHTML = image(
        images[state.values[j]],
        5,
        `Value stored under key ${'ABC'[j]}`,
      );
      entry.querySelector('.am-alpha').innerHTML = math(
        `\\alpha_{i${'ABC'[j]}}=${weights[j].toFixed(2)}`,
      );
      entry.querySelector('.am-fill').style.width = `${weights[j] * 100}%`;
    });
    const blend = images[0].map((_, pixel) =>
      [0, 1, 2].map((channel) =>
        Math.round(
          weights.reduce((sum, w, j) => sum + w * images[state.values[j]][pixel][channel], 0),
        ),
      ),
    );
    root.querySelector('.am-output').innerHTML = image(
      blend,
      5,
      'Attention-weighted blend of the stored value images',
    );
    const exact = keys.findIndex((key) => key.every((bit, i) => bit === state.cue[i]));
    root.querySelector('.am-exact').textContent =
      exact < 0 ? 'Exact lookup: no match.' : `Exact lookup: key ${'ABC'[exact]} matches.`;
  }
  root.addEventListener('click', (event) => {
    const pixel = event.target.closest('[data-pixel]'),
      key = event.target.closest('[data-key]'),
      action = event.target.closest('[data-action]')?.dataset.action;
    if (pixel) {
      const i = Number(pixel.dataset.pixel);
      state.cue[i] = 1 - state.cue[i];
    } else if (key) {
      state.cue = [...keys[Number(key.dataset.key)]];
      state.flips = 0;
    } else if (action === 'corrupt') {
      const i = (state.flips++ * 5) % 16;
      state.cue[i] = 1 - state.cue[i];
    } else if (action === 'swap')
      state.values = [state.values[1], state.values[2], state.values[0]];
    else if (action === 'reset')
      Object.assign(state, { cue: [...keys[0]], values: [0, 1, 2], flips: 0 });
    else return;
    render();
  });
  render();
})();
