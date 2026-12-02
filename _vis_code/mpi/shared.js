(() => {
  'use strict';
  const colors = ['#2c5fd1', '#b15b22', '#277752', '#7c4ba6'];
  const pale = ['#eaf0fe', '#fff0e6', '#edf5ec', '#f2ecf8'];
  const math = (root) =>
    root.querySelectorAll('[data-mpi-tex]').forEach((el) => {
      if (window.katex) window.katex.render(el.dataset.mpiTex, el, { throwOnError: false });
      else el.textContent = el.dataset.mpiTex;
    });
  const number = (value) => Number(value.toFixed(2)).toString();
  const chip = (value, owner = 0, attrs = '') =>
    `<span class="mpi-chip" style="--mc:${colors[owner % 4]};--mp:${pale[owner % 4]}" ${attrs}><span>${value}</span></span>`;
  const multiply = (a, b) =>
    a.map((row) => b[0].map((_, j) => row.reduce((sum, value, k) => sum + value * b[k][j], 0)));
  const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
  window.MPIFigures = { colors, pale, math, number, chip, multiply, gelu };
})();
