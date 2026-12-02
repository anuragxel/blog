(() => {
  'use strict';
  const root = document.getElementById('ssl-dino-collapse');
  if (!root) return;
  const { colors, names, scene, softmax, math } = window.VisualSSL;
  // Fixed logits with a shared bias and small differences between images.
  // For repeated batches of these examples, the running center converges to bias.
  const bias = [0.7, 0.05, -0.02, 0];
  const logits = names
    .slice(0, 4)
    .map((_, i) => bias.map((value, j) => value + (i === j ? 0.12 : -0.04)));
  const center = bias.map((_, j) => logits.reduce((sum, row) => sum + row[j], 0) / logits.length);
  let centered = false,
    temperature = 0.04;
  root.querySelector('.dc-images').innerHTML = names
    .slice(0, 4)
    .map(
      (name, i) =>
        `<section class="dc-image" aria-label="Teacher output for the ${name.toLowerCase()} image"><div class="dc-photo">${scene(i)}</div><div class="dc-output-label"><span aria-hidden="true">↓</span><span data-ssl-tex="P_t(x)"></span></div><div class="dc-bars">${colors
          .slice(0, 4)
          .map(
            (color, j) =>
              `<div class="dc-bin" style="--ssl-item:${color}"><span class="dc-percent" data-probability-label></span><span class="dc-bar"><span data-bar></span></span><span>${j + 1}</span></div>`,
          )
          .join('')}</div><span class="ssl-small dc-axis-label">Prototype</span></section>`,
    )
    .join('');
  function render() {
    const probabilities = logits.map((row) =>
      softmax(row.map((value, j) => (value - (centered ? center[j] : 0)) / temperature)),
    );
    root.querySelectorAll('.dc-image').forEach((card, i) => {
      card.querySelectorAll('.dc-bin').forEach((bin, j) => {
        const p = probabilities[i][j];
        bin.querySelector('[data-bar]').style.height = `${100 * p}%`;
        bin.querySelector('[data-probability-label]').textContent = `${Math.round(100 * p)}%`;
        bin.setAttribute('aria-label', `Prototype ${j + 1}: ${(100 * p).toFixed(1)} percent`);
        bin.dataset.probability = p;
      });
    });
    const button = root.querySelector('[data-centering]');
    button.setAttribute('aria-pressed', String(centered));
    button.textContent = `Centering: ${centered ? 'on' : 'off'}`;
    root.querySelector('[data-center-operation]').dataset.sslTex = centered
      ? 'g_{\\theta_t}(x)-c'
      : 'g_{\\theta_t}(x)';
    root.querySelector('[data-temperature-value]').textContent = temperature.toFixed(2);
    const peak = Math.max(...probabilities[0]);
    root.querySelector('[data-status]').textContent = !centered
      ? 'All four images favor prototype 1.'
      : peak < 0.35
        ? 'The outputs are nearly uniform. Lower τₜ to sharpen them.'
        : 'Different images now favor different prototypes.';
    root.dataset.centered = String(centered);
    root.dataset.temperature = temperature;
    root.dataset.logits = JSON.stringify(logits);
    root.dataset.center = JSON.stringify(center);
    root.dataset.probabilities = JSON.stringify(probabilities);
    math(root);
  }
  root.querySelector('[data-centering]').addEventListener('click', () => {
    centered = !centered;
    render();
  });
  root.querySelector('[data-temperature]').addEventListener('input', (event) => {
    temperature = Number(event.target.value);
    render();
  });
  render();
})();
