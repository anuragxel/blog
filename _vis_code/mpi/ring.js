(() => {
  const root = document.getElementById('mpi-ring');
  if (!root) return;
  const { colors, pale } = window.MPIFigures;
  const initial = Array.from({ length: 4 }, (_, r) =>
    Array.from({ length: 4 }, (_, c) => r + 1 + 4 * c),
  );
  let values, step, messages;
  let selectedChunk = 0;
  const mod = (n) => (n + 8) % 4;
  function render() {
    const transfer = messages.find((message) => message.chunk === selectedChunk);
    const color = colors[selectedChunk];
    const positions = [
      [60, 28],
      [465, 28],
      [465, 260],
      [60, 260],
    ];
    const cards = positions
      .map(([x, y], rank) => {
        const receiving = transfer?.to === rank;
        const sending = transfer?.from === rank;
        const action = receiving
          ? `Received ${transfer.value}`
          : sending
            ? `Sent ${transfer.value}`
            : '';
        return `<g data-ring-device="${rank}">
        <rect x="${x}" y="${y}" width="250" height="112" rx="6" fill="white" stroke="${receiving ? color : '#bfc4cd'}" stroke-width="${receiving ? 2.5 : 1}"/>
        <text x="${x + 16}" y="${y + 25}" class="mr-device">Device ${rank}</text>
        <text x="${x + 234}" y="${y + 25}" text-anchor="end" class="mr-action" fill="${color}" data-action>${action}</text>
        ${values[rank]
          .map((value, chunk) => {
            const selected = chunk === selectedChunk;
            return `<g opacity="${selected ? 1 : 0.4}">
            <text x="${x + 41 + chunk * 56}" y="${y + 48}" text-anchor="middle" class="mr-chunk">Chunk ${chunk}</text>
            <rect x="${x + 17 + chunk * 56}" y="${y + 57}" width="48" height="36" rx="3" fill="${value === null ? '#f5f5f6' : pale[chunk]}" stroke="${selected ? color : '#d8dbe1'}" stroke-width="${selected && receiving ? 3 : selected ? 2 : 1}"/>
            <text x="${x + 41 + chunk * 56}" y="${y + 81}" text-anchor="middle" fill="${value === null ? '#8a8e98' : colors[chunk]}">${value === null ? '–' : value}</text>
          </g>`;
          })
          .join('')}
      </g>`;
      })
      .join('');
    const paths = ['M322 84H453', 'M590 150V248', 'M453 316H322', 'M185 248V150'];
    const labels = [
      [388, 58],
      [656, 188],
      [388, 340],
      [112, 188],
    ];
    const arrows = paths
      .map((path, rank) => {
        const message = messages.find((m) => m.from === rank);
        const selected = message?.chunk === selectedChunk;
        const stroke = selected ? color : '#c9cdd4';
        return `<defs><marker id="mr-arrow-${rank}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="${stroke}"/></marker></defs>
        <path d="${path}" stroke="${stroke}" fill="none" stroke-width="${selected ? 3.5 : 1.5}" marker-end="url(#mr-arrow-${rank})" ${selected ? 'data-transfer-arrow' : ''}/>
        ${selected ? `<text x="${labels[rank][0]}" y="${labels[rank][1]}" text-anchor="middle" class="mr-message" fill="${color}"><tspan x="${labels[rank][0]}">Chunk ${selectedChunk}</tspan><tspan x="${labels[rank][0]}" dy="18">Sent ${message.value}</tspan></text>` : ''}`;
      })
      .join('');
    const phase =
      step === 0
        ? 'Ready'
        : step <= 3
          ? `Reduce-scatter · ${step} / 3`
          : `All-gather · ${step - 3} / 3`;
    const route = transfer
      ? `Chunk ${selectedChunk}: Device ${transfer.from} → Device ${transfer.to}`
      : `Following chunk ${selectedChunk}`;
    const calculation = transfer
      ? step <= 3
        ? `${transfer.localValue} + ${transfer.value} = ${transfer.result}`
        : `Copy ${transfer.value}`
      : initial.map((row) => row[selectedChunk]).join(' + ') +
        ' = ' +
        initial.reduce((sum, row) => sum + row[selectedChunk], 0);
    root.querySelector('.mr-diagram').innerHTML =
      `<svg viewBox="0 0 780 405" role="img" aria-label="${phase}. ${route}. ${calculation}.">
      ${cards}${arrows}
      <text x="390" y="178" text-anchor="middle" class="mr-phase">${phase}</text>
      <text x="390" y="203" text-anchor="middle" class="mr-route" data-route>${route}</text>
      <text x="390" y="230" text-anchor="middle" class="mr-calculation" fill="${color}" data-calculation>${calculation}</text>
    </svg>`;
    root.querySelectorAll('button[data-follow-chunk]').forEach((button) => {
      const chunk = Number(button.dataset.followChunk);
      button.setAttribute('aria-pressed', String(chunk === selectedChunk));
      button.style.setProperty('--mc', colors[chunk]);
      button.style.setProperty('--mp', pale[chunk]);
    });
    root.querySelector('[data-next]').disabled = step === 6;
    root.querySelector('[data-sent]').textContent =
      `Sent per device: ${step === 0 ? '0' : step === 4 ? 'V' : `${step}V/4`}${step === 6 ? ' = 1.5V' : ''}`;
    root.querySelector('[data-status]').textContent = !transfer
      ? 'Next exchange shows who sends this chunk and who receives it.'
      : step <= 3
        ? `Device ${transfer.from} sent chunk ${selectedChunk} (${transfer.value}) to device ${transfer.to}, which added it to its ${transfer.localValue} to get ${transfer.result}.`
        : `Device ${transfer.from} sent the completed chunk ${selectedChunk} (${transfer.value}) to device ${transfer.to}, which kept a copy.`;
    root.dataset.step = step;
    root.dataset.values = JSON.stringify(values);
    root.dataset.messages = JSON.stringify(messages);
    root.dataset.selectedChunk = selectedChunk;
  }
  function next() {
    if (step === 6) return;
    const before = values.map((row) => row.slice());
    messages = Array.from({ length: 4 }, (_, rank) => {
      const chunk = step < 3 ? mod(rank - step - 1) : mod(rank - (step - 3));
      const to = (rank + 1) % 4;
      const value = before[rank][chunk];
      const localValue = before[to][chunk];
      return {
        from: rank,
        to,
        chunk,
        value,
        localValue,
        result: step < 3 ? localValue + value : value,
      };
    });
    messages.forEach(({ to, chunk, result }) => {
      values[to][chunk] = result;
    });
    step++;
    if (step === 3)
      values = values.map((row, rank) =>
        row.map((value, chunk) => (chunk === rank ? value : null)),
      );
    render();
  }
  function reset() {
    values = initial.map((row) => row.slice());
    step = 0;
    messages = [];
    render();
  }
  root.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-follow-chunk]');
    if (button) {
      selectedChunk = Number(button.dataset.followChunk);
      render();
    }
  });
  root.querySelector('[data-next]').addEventListener('click', next);
  root.querySelector('[data-reset]').addEventListener('click', reset);
  reset();
})();
