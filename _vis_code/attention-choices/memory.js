/* The 48×48 grayscale outlines are query/key vectors, normalized to unit length.
 * Blur is a separable Gaussian applied to the query pixels. Scores = 16 q·k.
 * Values are RGB vectors, independent of the key pixels. This is a fixed toy
 * feature map, not a trained image encoder.
 */
(() => {
  'use strict';
  const root = document.getElementById('associative-memory');
  if (!root) return;
  const names = ['Triangle', 'Circle', 'Square'];
  const paths = [
    'M24 7 L6 39 L42 39 Z',
    'M39 24 A15 15 0 1 1 9 24 A15 15 0 1 1 39 24',
    'M10 10 H38 V38 H10 Z',
  ];
  const colors = [
    { name: 'Blue', rgb: [44, 95, 209] },
    { name: 'Orange', rgb: [211, 111, 40] },
    { name: 'Green', rgb: [35, 129, 100] },
  ];
  let selected = 0,
    rotation = 0;
  const size = 48;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const pixels = paths.map((path) => {
    ctx.clearRect(0, 0, size, size);
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 3;
    ctx.lineJoin = 'round';
    ctx.stroke(new Path2D(path));
    const rgba = ctx.getImageData(0, 0, size, size).data;
    return Array.from({ length: size * size }, (_, i) => rgba[4 * i + 3] / 255);
  });
  const unit = (v) => {
    const norm = Math.hypot(...v);
    return v.map((x) => x / norm);
  };
  const keys = pixels.map(unit);
  const rgb = (value) => `rgb(${value.join(',')})`;
  const shape = (i, sigma = 0) =>
    `<svg class="cv-shape" viewBox="0 0 48 48" role="img" aria-label="${names[i]}${sigma ? ', blurred' : ''}"${sigma ? ' style="overflow:visible"' : ''}>${sigma ? `<defs><filter id="memory-blur-filter" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="${sigma}"/></filter></defs>` : ''}<path d="${paths[i]}" fill="none" stroke="#34343c" stroke-width="3" stroke-linejoin="round" ${sigma ? 'filter="url(#memory-blur-filter)"' : ''}/></svg>`;
  // Zero padding outside the image, with the same Gaussian width shown in SVG.
  function blur(input, sigma) {
    if (!sigma) return input;
    const radius = Math.ceil(3 * sigma);
    const kernel = Array.from({ length: 2 * radius + 1 }, (_, i) =>
      Math.exp(-((i - radius) ** 2) / (2 * sigma * sigma)),
    );
    const sum = kernel.reduce((a, b) => a + b, 0);
    const weights = kernel.map((x) => x / sum);
    let source = input;
    for (const vertical of [false, true]) {
      const output = Array(size * size).fill(0);
      for (let y = 0; y < size; y++)
        for (let x = 0; x < size; x++) {
          weights.forEach((w, j) => {
            const xx = x + (vertical ? 0 : j - radius),
              yy = y + (vertical ? j - radius : 0);
            if (xx >= 0 && xx < size && yy >= 0 && yy < size)
              output[y * size + x] += w * source[yy * size + xx];
          });
        }
      source = output;
    }
    return source;
  }
  function render() {
    const sigma = Number(root.querySelector('#memory-blur').value);
    const q = unit(blur(pixels[selected], sigma));
    const scores = keys.map((k) => 16 * k.reduce((sum, v, i) => sum + v * q[i], 0));
    const exp = scores.map((s) => Math.exp(s - Math.max(...scores)));
    const total = exp.reduce((a, b) => a + b, 0),
      weights = exp.map((x) => x / total);
    const values = names.map((_, i) => colors[(i + rotation) % 3]);
    root.querySelector('.am-query').innerHTML = shape(selected, sigma);
    root.querySelector('.am-query svg').style.width = '100%';
    root.querySelector('.am-query svg').style.height = '100%';
    root.querySelector('#memory-blur-value').textContent =
      sigma === 0 ? 'Clear' : sigma === 8 ? 'Very blurry' : 'Blurring';
    root
      .querySelectorAll('[data-query]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(Number(button.dataset.query) === selected)),
      );
    root.querySelector('.am-memory').innerHTML = names
      .map(
        (name, i) =>
          `<tr data-entry="${i}" data-weight="${weights[i]}" style="--item-color:${rgb(values[i].rgb)}"><td><div class="am-key">${shape(i)}<span>${name}</span></div></td><td class="am-value"><span class="cv-swatch"></span>${values[i].name}</td><td class="am-weight"><span class="am-percent">${(weights[i] * 100).toFixed(1)}%</span><div class="cv-bar"><span style="width:${100 * weights[i]}%"></span></div></td></tr>`,
      )
      .join('');
    const result = [0, 1, 2].map((channel) =>
      weights.reduce((sum, w, i) => sum + w * values[i].rgb[channel], 0),
    );
    const out = root.querySelector('.am-output');
    out.style.backgroundColor = rgb(result);
    out.dataset.rgb = JSON.stringify(result);
    const description = values
      .map((v, i) => `${(100 * weights[i]).toFixed(1)}% ${v.name.toLowerCase()}`)
      .join(', ');
    out.setAttribute('aria-label', description);
    const best = weights.indexOf(Math.max(...weights));
    root.querySelector('.am-result-note').textContent =
      weights[best] > 0.9
        ? `Mostly ${values[best].name.toLowerCase()}.`
        : 'A mix of the stored colors.';
  }
  root.querySelector('#memory-blur').addEventListener('input', render);
  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-query]');
    if (button) selected = Number(button.dataset.query);
    else if (event.target.closest('.am-swap')) rotation = (rotation + 1) % 3;
    else return;
    render();
  });
  render();
})();
