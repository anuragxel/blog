(() => {
  const root = document.getElementById('mpi-placements');
  if (!root) return;
  const { colors, pale } = window.MPIFigures;
  let selected = 5;
  const owner = (i) => Math.floor(i / 4);
  const cells = (indices, source = false) =>
    indices
      .map(
        (i) =>
          `<button type="button" data-entry="${i}" style="--mc:${colors[owner(i)]};--mp:${pale[owner(i)]}" aria-label="${source ? 'Find' : 'Select'} array entry ${i + 1}">${i + 1}</button>`,
      )
      .join('');
  root.querySelector('[data-source]').innerHTML = cells(
    Array.from({ length: 16 }, (_, i) => i),
    true,
  );
  for (const mode of ['replicated', 'sharded'])
    root.querySelector(`[data-placement="${mode}"]`).innerHTML = Array.from(
      { length: 4 },
      (_, rank) =>
        `<div class="mpi-device"><h5>Device ${rank}</h5><div class="mp-array">${cells(Array.from({ length: mode === 'replicated' ? 16 : 4 }, (_, i) => (mode === 'replicated' ? i : rank * 4 + i)))}</div></div>`,
    ).join('');
  function render() {
    root.querySelectorAll('[data-entry]').forEach((el) => {
      const active = Number(el.dataset.entry) === selected;
      el.classList.toggle('mpi-selected', active);
      el.setAttribute('aria-pressed', String(active));
    });
    root.dataset.selected = selected;
  }
  root.addEventListener('click', (event) => {
    const cell = event.target.closest('[data-entry]');
    if (cell) {
      selected = Number(cell.dataset.entry);
      render();
    }
  });
  render();
})();
