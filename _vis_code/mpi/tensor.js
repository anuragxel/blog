(() => {
  const root = document.getElementById('mpi-tensor');
  if (!root) return;
  const { colors, math, multiply, gelu, number } = window.MPIFigures;
  // Follow one input row and one output column of Y = GeLU(XA)B.
  const x = [[1, 0, 2, 1]];
  const a = [
    [1, 0, -1, 0, 1, 1],
    [0, 1, 1, 1, -1, 0],
    [1, -1, 0, 0, 1, -1],
    [-1, 1, 0, 1, 0, 1],
  ];
  const b = [[1], [0], [1], [-1], [1], [0]];
  const width = (value) => `${value * 10}%`;
  function render() {
    const partials = [0, 1].map((rank) => {
      const columns = a.map((row) => row.slice(rank * 3, rank * 3 + 3));
      const rows = b.slice(rank * 3, rank * 3 + 3);
      return multiply(
        multiply(x, columns).map((row) => row.map(gelu)),
        rows,
      )[0][0];
    });
    const total = partials[0] + partials[1];
    partials.forEach((value, rank) => {
      root.querySelector(`[data-partial="${rank}"]`).textContent = number(value);
      root.querySelector(`[data-partial-bar="${rank}"]`).style.width = width(value);
    });
    // The approximation sign accounts for rounding each displayed contribution.
    root.querySelector('[data-sum]').innerHTML =
      `<span class="mpi-owner-0">${number(partials[0])}</span> + <span class="mpi-owner-1">${number(partials[1])}</span> ≈ <strong>${number(total)}</strong>`;
    root.querySelectorAll('[data-result]').forEach((el) => {
      el.innerHTML = partials
        .map(
          (value, rank) => `<span style="background:${colors[rank]};width:${width(value)}"></span>`,
        )
        .join('');
      el.setAttribute('aria-label', `Output entry: ${number(total)}`);
    });
    root.dataset.partials = JSON.stringify(partials);
    root.dataset.output = total;
  }
  root.querySelector('[data-input]').addEventListener('input', (event) => {
    x[0][0] = Number(event.target.value);
    render();
  });
  math(root);
  render();
})();
