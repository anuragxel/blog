(() => {
  'use strict';
  const root = document.getElementById('ssl-masking');
  if (!root) return;
  const { scene } = window.VisualSSL;
  let hidden = new Set(
    Array.from({ length: 16 }, (_, i) => i).filter((i) => ![0, 6, 9, 15].includes(i)),
  );
  const patch = (i) => scene(0, `${(i % 4) * 25} ${Math.floor(i / 4) * 20} 25 20`);
  root.querySelector('[data-input-grid]').innerHTML = Array.from(
    { length: 16 },
    (_, i) =>
      `<button type="button" data-patch="${i}">${patch(i)}<span aria-hidden="true">×</span></button>`,
  ).join('');
  root.querySelector('[data-target-grid]').innerHTML = Array.from(
    { length: 16 },
    (_, i) => `<span data-target="${i}">${patch(i)}</span>`,
  ).join('');
  function render() {
    root.querySelectorAll('[data-patch]').forEach((button) => {
      const i = Number(button.dataset.patch),
        masked = hidden.has(i);
      button.setAttribute('aria-pressed', String(masked));
      button.setAttribute('aria-label', `${masked ? 'Reveal' : 'Hide'} patch ${i + 1}`);
    });
    root.querySelectorAll('[data-target]').forEach((el) => {
      el.classList.toggle('sm-scored', hidden.has(Number(el.dataset.target)));
    });
    root.querySelectorAll('[data-method]').forEach((panel) => {
      const mae = panel.dataset.method === 'mae';
      panel.querySelector('[data-encoder-tokens]').innerHTML = Array.from(
        { length: 16 },
        (_, i) => {
          if (mae && hidden.has(i)) return '';
          return `<span class="sm-token ${hidden.has(i) ? 'sm-mask' : ''}" data-token="${i}" aria-label="${hidden.has(i) ? 'Mask' : 'Visible patch'} ${i + 1}">${hidden.has(i) ? '×' : patch(i)}</span>`;
        },
      ).join('');
      panel.querySelector('[data-encoder-count]').textContent = mae ? 16 - hidden.size : 16;
    });
    root.querySelector('[data-mask-count]').textContent = hidden.size;
    root.querySelector('[data-hidden-count]').textContent = hidden.size;
    root.querySelector('[data-mask-ratio]').value = [4, 8, 12].includes(hidden.size)
      ? String(hidden.size)
      : 'custom';
    root.dataset.masked = JSON.stringify([...hidden].sort((a, b) => a - b));
  }
  function shuffle(count) {
    const indices = Array.from({ length: 16 }, (_, i) => i);
    for (let i = 15; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    hidden = new Set(indices.slice(0, count));
    render();
  }
  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-patch]');
    if (button) {
      const i = Number(button.dataset.patch);
      if (hidden.has(i)) hidden.delete(i);
      else hidden.add(i);
      render();
    }
    if (event.target.closest('[data-shuffle]')) shuffle(hidden.size);
  });
  root
    .querySelector('[data-mask-ratio]')
    .addEventListener('change', (event) => shuffle(Number(event.target.value)));
  render();
})();
