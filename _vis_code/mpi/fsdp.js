(() => {
  const root = document.getElementById('mpi-fsdp');
  if (!root) return;
  const { chip } = window.MPIFigures;
  const phases = [
    ['Owned state', false, 'none', 'Each device owns two parameters and their Adam state.'],
    [
      'All-gather for forward',
      true,
      'none',
      'Both devices gather all four weights and run forward on their own data.',
    ],
    [
      'Forward finished',
      false,
      'none',
      'Free the temporary full weights. Each device keeps its owned shard.',
    ],
    ['All-gather for backward', true, 'none', 'Gather the same weights again for backward.'],
    [
      'Backward finished',
      true,
      'local',
      'Each device has a gradient contribution for every parameter.',
    ],
    [
      'Reduce-scatter, then divide by 2',
      false,
      'shard',
      'Sum the contributions, send each slice to its owner, and average over the two devices.',
    ],
    [
      'Update owned parameters',
      false,
      'shard',
      'Each device updates its own weights and Adam state using its averaged gradient shard.',
    ],
  ];
  const contributions = [
    [1, 2, 3, 4],
    [3, 2, 1, 4],
  ];
  let step = 0;
  function render() {
    const [label, full, gradients, status] = phases[step];
    root.querySelector('[data-phase]').textContent = label;
    root.querySelector('[data-progress]').textContent = `${step + 1} / ${phases.length}`;
    root.querySelector('.mf-devices').innerHTML = [0, 1]
      .map((rank) => {
        const owned = [2 * rank, 2 * rank + 1];
        const theta = (i) => `θ<sub>${i}</sub>${step === 6 ? '′' : ''}`;
        const gradientIndices =
          gradients === 'local' ? [0, 1, 2, 3] : gradients === 'shard' ? owned : [];
        return `<section class="mpi-device" data-device="${rank}"><h4>Device ${rank}</h4><div class="mf-state"><span class="mpi-note">Owned weights</span><div class="mpi-array" data-owned>${owned.map((i) => chip(theta(i), rank)).join('')}</div><span class="mpi-note">Adam state for</span><div class="mpi-array">${owned.map((i) => chip(`θ<sub>${i}</sub>`, rank)).join('')}</div></div><div class="mf-temporary"><span class="mpi-note">Temporary full layer</span><div class="mpi-array" data-full>${[0, 1, 2, 3].map((i) => (full ? chip(theta(i), Math.floor(i / 2)) : '<span class="mpi-empty">–</span>')).join('')}</div></div><div><span class="mpi-note">${gradients === 'local' ? 'Local gradient contributions' : 'Averaged gradient shard'}</span><div class="mpi-array mf-gradients" data-gradients>${gradientIndices.length ? gradientIndices.map((i) => chip(`<small>θ<sub>${i}</sub></small>${gradients === 'local' ? contributions[rank][i] : (contributions[0][i] + contributions[1][i]) / 2}`, Math.floor(i / 2))).join('') : '<span class="mpi-note">Not computed yet</span>'}</div></div></section>`;
      })
      .join('');
    root.querySelector('[data-next]').disabled = step === phases.length - 1;
    root.querySelector('[data-next]').textContent =
      step === 0 || step === 2
        ? 'Next: all-gather'
        : step === 4
          ? 'Next: reduce-scatter'
          : step === 5
            ? 'Next: optimizer step'
            : 'Next';
    root.querySelector('[data-status]').textContent = status;
    root.dataset.step = step;
    root.dataset.full = String(full);
    root.dataset.gradientStage = gradients;
  }
  root.querySelector('[data-next]').addEventListener('click', () => {
    if (step < phases.length - 1) {
      step++;
      render();
    }
  });
  root.querySelector('[data-reset]').addEventListener('click', () => {
    step = 0;
    render();
  });
  render();
})();
