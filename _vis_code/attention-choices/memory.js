/* Key vectors are the three unit basis vectors. The query matches a selected
 * key. Attention uses softmax(concentration * q·k); exact lookup reads that key's
 * value. The tape depicts stored pairs, not a positional or sequential read.
 */
(() => {
  'use strict';
  const root = document.getElementById('associative-memory');
  if (!root) return;
  const values = [20, 40, 60];
  const colors = ['#2c5fd1', '#b25a16', '#238164'];
  let selected = 0;
  function render() {
    const concentration = Number(root.querySelector('#memory-focus').value);
    const exp = values.map((_, i) => Math.exp(i === selected ? concentration : 0));
    const total = exp.reduce((a, b) => a + b, 0);
    root.querySelectorAll('[data-memory]').forEach((panel) => {
      const soft = panel.dataset.memory === 'soft';
      const weights = exp.map((v, i) => (soft ? v / total : Number(i === selected)));
      const result = weights.reduce((sum, w, i) => sum + w * values[i], 0);
      panel.dataset.weights = JSON.stringify(weights);
      panel.dataset.output = String(result);
      let drawing = `<rect x="150" y="4" width="120" height="36" rx="4" fill="#fafaf9" stroke="#71717a"/><text x="210" y="28" text-anchor="middle" style="font-size:18px;fill:#18181b">Query: key ${selected + 1}</text>`;
      drawing +=
        '<path d="M0 118 H15 M405 118 H420 M0 218 H15 M405 218 H420" stroke="#a1a1aa" stroke-dasharray="3 3"/>';
      weights.forEach((w, i) => {
        const x = 15 + 130 * i,
          center = x + 65,
          color = colors[i];
        if (w > 0) {
          const marker = `memory-${panel.dataset.memory}-${i}`;
          drawing += `<defs><marker id="${marker}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="${color}"/></marker></defs><path d="M210 40 C210 68 ${center} 65 ${center} 114" fill="none" stroke="${color}" stroke-width="${1 + 4 * w}" opacity="${0.3 + 0.7 * w}" marker-end="url(#${marker})"/><rect x="${center - 30}" y="82" width="60" height="24" rx="4" fill="#fafaf9"/><text x="${center}" y="100" text-anchor="middle" style="font-size:17px;fill:${color}">${(100 * w).toFixed(soft ? 1 : 0)}%</text>`;
        }
        drawing += `<g data-block="${i}"><rect x="${x}" y="118" width="130" height="100" fill="${color}" fill-opacity="${0.03 + 0.17 * w}" stroke="#a1a1aa"/><path d="M${x} 158 H${x + 130}" stroke="#c4c4ca"/><text x="${center}" y="145" text-anchor="middle" style="font-size:19px;fill:#18181b">Key ${i + 1}</text><text x="${center}" y="194" text-anchor="middle" style="font-size:20px;fill:${color}">Value ${values[i]}</text></g>`;
      });
      panel.querySelector('.am-drawing').innerHTML =
        `<svg viewBox="0 0 420 230" role="img" aria-label="${soft ? 'Attention reads a weighted amount from every block' : `Key ${selected + 1} selects value ${values[selected]}`}">${drawing}</svg>`;
      panel.querySelector('output').textContent = soft ? result.toFixed(1) : String(result);
    });
    root
      .querySelectorAll('[data-query]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(Number(button.dataset.query) === selected)),
      );
  }
  root.querySelector('#memory-focus').addEventListener('input', render);
  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-query]');
    if (!button) return;
    selected = Number(button.dataset.query);
    render();
  });
  render();
})();
