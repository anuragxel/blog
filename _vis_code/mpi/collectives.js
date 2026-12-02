(() => {
  const root = document.getElementById('mpi-collectives');
  if (!root) return;
  const { colors, pale } = window.MPIFigures;
  const inputs = [
    [1, 2],
    [3, 4],
  ];
  let operation = 'reduce',
    sourceRoot = 0,
    selected = [0, 0],
    outputs;
  const item = (value, sources) => ({ value, sources });
  root.querySelector('[data-before]').innerHTML = inputs
    .map(
      (row, rank) =>
        `<section class="mpi-device"><h4>Device ${rank}</h4><span class="mpi-note">Start</span><div class="mpi-array">${row.map((value, i) => `<span class="mpi-chip" data-input="${rank}-${i}" style="--mc:${colors[rank]};--mp:${pale[rank]}">${value}</span>`).join('')}</div></section>`,
    )
    .join('');
  function trace() {
    const result = outputs[selected[0]][selected[1]];
    root.querySelectorAll('[data-input]').forEach((el) =>
      el.classList.toggle(
        'mpi-selected',
        result.sources.some(([r, i]) => el.dataset.input === `${r}-${i}`),
      ),
    );
    root.querySelectorAll('[data-result]').forEach((el) => {
      const active = el.dataset.result === selected.join('-');
      el.classList.toggle('mpi-selected', active);
      el.setAttribute('aria-pressed', String(active));
    });
    const terms = result.sources.map(([r, i]) => inputs[r][i]);
    root.querySelector('[data-calculation]').textContent =
      terms.length > 1
        ? `${terms.join(' + ')} = ${result.value}`
        : `${result.value} is copied from device ${result.sources[0][0]}.`;
    const area = root.querySelector('.mc-diagram'),
      box = area.getBoundingClientRect(),
      svg = root.querySelector('.mc-links');
    svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    const target = root
      .querySelector(`[data-result="${selected.join('-')}"]`)
      .getBoundingClientRect();
    svg.innerHTML =
      `<defs><marker id="mc-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#717781"/></marker></defs>` +
      result.sources
        .map(([r, i]) => {
          const source = root.querySelector(`[data-input="${r}-${i}"]`).getBoundingClientRect();
          const x = source.left + source.width / 2 - box.left,
            y = source.bottom - box.top,
            tx = target.left + target.width / 2 - box.left,
            ty = target.top - box.top;
          return `<path d="M${x} ${y + 3}C${x} ${(y + ty) / 2} ${tx} ${(y + ty) / 2} ${tx} ${ty - 4}" fill="none" stroke="${colors[r]}" stroke-width="2" marker-end="url(#mc-arrow)"/>`;
        })
        .join('');
  }
  function render() {
    const direct = (r, i) => item(inputs[r][i], [[r, i]]);
    if (operation === 'broadcast')
      outputs = [0, 1].map(() => inputs[sourceRoot].map((_, i) => direct(sourceRoot, i)));
    if (operation === 'gather')
      outputs = [0, 1].map(() => inputs.flatMap((row, r) => row.map((_, i) => direct(r, i))));
    if (operation === 'reduce')
      outputs = [0, 1].map(() =>
        [0, 1].map((i) =>
          item(inputs[0][i] + inputs[1][i], [
            [0, i],
            [1, i],
          ]),
        ),
      );
    if (operation === 'scatter')
      outputs = [0, 1].map((i) => [
        item(inputs[0][i] + inputs[1][i], [
          [0, i],
          [1, i],
        ]),
      ]);
    if (operation === 'alltoall')
      outputs = [0, 1].map((destination) => [0, 1].map((r) => direct(r, destination)));
    if (selected[1] >= outputs[selected[0]].length) selected = [selected[0], 0];
    root.querySelector('[data-after]').innerHTML = outputs
      .map(
        (row, rank) =>
          `<section class="mpi-device"><span class="mpi-note">Result on device ${rank}</span><div class="mpi-array">${row.map((result, i) => `<button type="button" class="mpi-chip" data-result="${rank}-${i}" style="--mc:${result.sources.length === 1 ? colors[result.sources[0][0]] : '#41454d'};--mp:${result.sources.length === 1 ? pale[result.sources[0][0]] : '#f0f0f2'}" aria-label="Trace result ${result.value} on device ${rank}">${result.value}</button>`).join('')}</div></section>`,
      )
      .join('');
    root
      .querySelectorAll('button[data-operation]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(button.dataset.operation === operation)),
      );
    root.querySelector('[data-root-control]').hidden = operation !== 'broadcast';
    const captions = {
      broadcast: `Device ${sourceRoot} copies its array to the other device. Click a result to trace it back.`,
      gather:
        'All-gather puts both arrays on every device, in rank order. Click a result to see where it came from.',
      reduce:
        'All-reduce adds matching entries and gives the result to both devices. Click a result to see the entries that produced it.',
      scatter:
        'Reduce-scatter does the same addition, but each device keeps a different slice. Click a result to see its contributions.',
      alltoall:
        'The first entry from each device goes to device 0; the second goes to device 1. Click a result to follow its path.',
    };
    root.querySelector('[data-caption]').textContent = captions[operation];
    root.dataset.operation = operation;
    root.dataset.outputs = JSON.stringify(outputs.map((row) => row.map((x) => x.value)));
    trace();
  }
  root.addEventListener('click', (event) => {
    const op = event.target.closest('button[data-operation]'),
      result = event.target.closest('[data-result]');
    if (op) {
      operation = op.dataset.operation;
      selected = [0, 0];
      render();
    } else if (result) {
      selected = result.dataset.result.split('-').map(Number);
      trace();
    }
  });
  root.querySelector('[data-root]').addEventListener('change', (event) => {
    sourceRoot = Number(event.target.value);
    render();
  });
  render();
  new ResizeObserver(trace).observe(root.querySelector('.mc-diagram'));
  document.fonts.ready.then(trace);
})();
