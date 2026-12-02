(() => {
  const root = document.getElementById('mpi-pipeline');
  if (!root) return;
  const stages = 3;
  let microbatches = 4,
    time = 0,
    selected = 1,
    timer = null,
    grids;
  function gpipe(m) {
    const grid = Array.from({ length: stages }, () => Array(2 * (m + stages - 1)).fill(null));
    for (let s = 0; s < stages; s++)
      for (let i = 0; i < m; i++) {
        grid[s][s + i] = ['F', i + 1];
        grid[s][m + stages - 1 + stages - 1 - s + i] = ['B', i + 1];
      }
    return grid;
  }
  function oneFoneB(m) {
    const queues = Array.from({ length: stages }, (_, s) => {
      const warmup = Math.min(stages - s - 1, m),
        queue = [];
      for (let i = 0; i < warmup; i++) queue.push(['F', i + 1]);
      for (let i = 0; i < m - warmup; i++) queue.push(['F', warmup + i + 1], ['B', i + 1]);
      for (let i = m - warmup; i < m; i++) queue.push(['B', i + 1]);
      return queue;
    });
    const grid = Array.from({ length: stages }, () => []),
      done = new Set();
    while (queues.some((q) => q.length)) {
      const ready = [];
      queues.forEach((queue, s) => {
        let cell = null;
        if (queue.length) {
          const [kind, micro] = queue[0],
            deps = [];
          if (kind === 'F' && s > 0) deps.push(`${s - 1}-F-${micro}`);
          if (kind === 'B') {
            deps.push(`${s}-F-${micro}`);
            if (s < stages - 1) deps.push(`${s + 1}-B-${micro}`);
          }
          if (deps.every((dep) => done.has(dep))) {
            cell = queue.shift();
            ready.push(`${s}-${kind}-${micro}`);
          }
        }
        grid[s].push(cell);
      });
      if (!ready.length) throw new Error('Pipeline dependency deadlock');
      ready.forEach((key) => done.add(key));
    }
    return grid;
  }
  function saved(row, until) {
    const active = new Set();
    for (const cell of row.slice(0, until)) {
      if (cell) {
        if (cell[0] === 'F') active.add(cell[1]);
        else active.delete(cell[1]);
      }
    }
    return [...active].sort((a, b) => a - b);
  }
  function peak(row) {
    let count = 0,
      max = 0;
    row.forEach((cell) => {
      if (cell) {
        count += cell[0] === 'F' ? 1 : -1;
        max = Math.max(max, count);
      }
    });
    return max;
  }
  function render() {
    const length = grids.GPipe[0].length;
    root.querySelector('[data-schedules]').innerHTML = Object.entries(grids)
      .map(
        ([name, grid]) =>
          `<section class="ml-schedule"><div class="mpi-step-heading"><h4>${name}</h4><span class="mpi-note">${length} slots · ${Math.round(100 * (1 - (2 * microbatches) / length))}% idle</span></div><div class="ml-scroll" role="region" aria-label="${name} timeline" tabindex="0"><div class="ml-grid" style="grid-template-columns:76px repeat(${length},minmax(24px,1fr))"><span></span>${Array.from({ length }, (_, t) => `<span class="ml-time">${t + 1}</span>`).join('')}${grid.map((row, s) => `<span class="ml-device">Device ${s}<small>Layers ${s * 4 + 1}–${s * 4 + 4}</small></span>${row.map((cell, t) => (cell ? `<button type="button" class="ml-cell ${cell[0] === 'F' ? 'ml-forward' : 'ml-backward'} ${t >= time ? 'ml-future' : ''} ${t === time - 1 ? 'ml-now' : ''} ${cell[1] === selected ? 'ml-follow' : ''}" data-micro="${cell[1]}" data-schedule="${name}" data-slot="${t}" data-stage="${s}" aria-label="${name}, device ${s}, time ${t + 1}: ${cell[0] === 'F' ? 'forward' : 'backward'} microbatch ${cell[1]}" aria-pressed="${cell[1] === selected}">${cell[0]}${cell[1]}</button>` : `<span class="ml-cell ml-idle ${t === time - 1 ? 'ml-now' : ''}" aria-label="Idle"></span>`)).join('')}`).join('')}</div></div><div class="ml-memory"><span class="mpi-note">Saved activations</span>${grid
            .map(
              (row, s) =>
                `<span class="ml-saved" data-memory="${name}-${s}"><strong>D${s}</strong>${
                  saved(row, time)
                    .map((m) => `<i class="${m === selected ? 'ml-follow' : ''}">${m}</i>`)
                    .join('') || '<span class="mpi-note">none</span>'
                }</span>`,
            )
            .join(
              '',
            )}</div><p class="mpi-note">Peak saved: ${grid.map((row, s) => `device ${s}: ${peak(row)}`).join(' · ')}</p></section>`,
      )
      .join('');
    root.querySelector('[data-clock]').textContent = `${time} / ${length}`;
    root.querySelector('[data-time]').max = length;
    root.querySelector('[data-time]').value = time;
    root.querySelector('[data-next]').disabled = time >= length;
    root.querySelector('[data-play]').textContent = timer
      ? 'Pause'
      : time === length
        ? 'Replay'
        : 'Play';
    root.querySelector('[data-following]').textContent = `Following microbatch ${selected}`;
    root.dataset.time = time;
    root.dataset.microbatches = microbatches;
    root.dataset.schedules = JSON.stringify(grids);
    root.dataset.saved = JSON.stringify(
      Object.fromEntries(
        Object.entries(grids).map(([name, grid]) => [name, grid.map((row) => saved(row, time))]),
      ),
    );
  }
  function stop() {
    clearInterval(timer);
    timer = null;
  }
  function next() {
    if (time < grids.GPipe[0].length) time++;
    if (time === grids.GPipe[0].length) stop();
    render();
  }
  root.querySelector('[data-next]').addEventListener('click', () => {
    stop();
    next();
  });
  root.querySelector('[data-play]').addEventListener('click', () => {
    if (timer) stop();
    else {
      if (time === grids.GPipe[0].length) time = 0;
      timer = setInterval(next, 700);
    }
    render();
  });
  root.querySelector('[data-time]').addEventListener('input', (event) => {
    stop();
    time = Number(event.target.value);
    render();
  });
  root.querySelector('[data-microbatches]').addEventListener('change', (event) => {
    stop();
    microbatches = Number(event.target.value);
    selected = Math.min(selected, microbatches);
    time = 0;
    grids = { GPipe: gpipe(microbatches), '1F1B': oneFoneB(microbatches) };
    render();
  });
  root.addEventListener('click', (event) => {
    const cell = event.target.closest('[data-micro]');
    if (cell) {
      selected = Number(cell.dataset.micro);
      const selector = `[data-schedule="${cell.dataset.schedule}"][data-stage="${cell.dataset.stage}"][data-slot="${cell.dataset.slot}"]`;
      render();
      root.querySelector(selector).focus({ preventScroll: true });
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      stop();
      render();
    }
  });
  grids = { GPipe: gpipe(microbatches), '1F1B': oneFoneB(microbatches) };
  render();
})();
