/* Names use normalized 26-letter count vectors; prices are scalar values.
 * Scores are six times the query/key dot product, followed by softmax.
 * This fixed feature map illustrates approximate lookup, not learned semantics.
 */
(() => {
  'use strict';
  const root = document.getElementById('associative-memory');
  if (!root) return;
  const names = ['tea', 'coffee', 'juice'];
  const colors = ['#2c5fd1', '#b25a16', '#238164'];
  const prices = [2, 5, 8];
  const query = root.querySelector('.am-query');
  const money = (value) => `$${value.toFixed(2)}`;
  function embedding(name) {
    const vector = Array(26).fill(0);
    for (const letter of name.toLowerCase().replace(/[^a-z]/g, '')) {
      vector[letter.charCodeAt(0) - 97]++;
    }
    const norm = Math.hypot(...vector);
    return norm ? vector.map((value) => value / norm) : null;
  }
  const keys = names.map(embedding);
  root.querySelector('.am-memory').innerHTML = names
    .map(
      (name, i) =>
        `<tr data-entry="${i}" style="--item-color:${colors[i]}"><td><button type="button" class="am-key" data-key="${i}" aria-label="Look up ${name}">${name}</button></td><td>$ <input class="am-price" type="number" min="0" max="100" step="0.5" value="${prices[i]}" data-price="${i}" aria-label="Price of ${name}"></td><td class="am-weight"><span class="am-percent"></span><div class="am-rail"><div class="am-fill"></div></div></td></tr>`,
    )
    .join('');
  function render() {
    const q = embedding(query.value);
    const scores = q
      ? keys.map((key) => 6 * key.reduce((sum, value, j) => sum + value * q[j], 0))
      : [];
    const exps = scores.map((score) => Math.exp(score - Math.max(...scores)));
    const sum = exps.reduce((a, b) => a + b, 0);
    const weights = exps.map((value) => value / sum);
    root.querySelectorAll('[data-entry]').forEach((row, i) => {
      row.dataset.weight = q ? String(weights[i]) : '';
      row.querySelector('.am-percent').textContent = q ? `${(100 * weights[i]).toFixed(1)}%` : '—';
      row.querySelector('.am-fill').style.width = `${q ? 100 * weights[i] : 0}%`;
    });
    root.querySelector('.am-output').textContent = q
      ? money(weights.reduce((sum, w, i) => sum + w * prices[i], 0))
      : '—';
    const exact = names.indexOf(query.value.trim().toLowerCase());
    root.querySelector('.am-exact').textContent = !q
      ? 'Enter an item name.'
      : exact < 0
        ? 'Exact lookup: no match.'
        : `Exact lookup: ${money(prices[exact])}`;
  }
  root.addEventListener('input', (event) => {
    if (event.target === query) render();
    else if (
      event.target.matches('[data-price]') &&
      event.target.validity.valid &&
      Number.isFinite(event.target.valueAsNumber)
    ) {
      prices[Number(event.target.dataset.price)] = event.target.valueAsNumber;
      render();
    }
  });
  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-key]');
    if (!button) return;
    query.value = names[Number(button.dataset.key)];
    render();
  });
  render();
})();
