(() => {
  const root = document.getElementById('jax-placement');
  if (!root) return;
  const colors = ['#2c5fd1', '#b15b22', '#277752', '#7c4ba6'];
  const pale = ['#eaf0fe', '#fff0e6', '#edf5ec', '#f2ecf8'];
  const layouts = {
    none: { mesh: [1, 1, 1], caption: 'One device holds the full batch and both weight matrices.' },
    dp: {
      mesh: [4, 1, 1],
      caption: 'The batch is split four ways. Every device keeps a full copy of the weights.',
    },
    fsdp: {
      mesh: [2, 2, 1],
      caption:
        'The batch is still split four ways. The two devices on each host share the weights.',
    },
    tp: {
      mesh: [2, 1, 2],
      caption:
        'Both devices on a host read the same half of the batch. Each handles half of the hidden neurons.',
    },
  };
  // Mesh axes splitting each array dimension, exactly as in the post's PartitionSpecs.
  const arrays = {
    x: { shape: [8, 4], axes: [[0, 1], []] },
    w_up: { shape: [4, 6], axes: [[1], [2]] },
    w_down: { shape: [6, 4], axes: [[2], [1]] },
  };
  let layout = 'none',
    selectedArray = 'x',
    anchor = [0, 0];
  Object.keys(arrays).forEach((name) => {
    root.querySelector(`[data-source-array="${name}"]`).innerHTML = Array.from(
      { length: 4 },
      (_, i) =>
        `<button type="button" class="jp-slice" data-source="${name}" data-slice="${i}"></button>`,
    ).join('');
  });
  [0, 1].forEach((host) => {
    root.querySelector(`[data-host="${host}"]`).innerHTML = [0, 1]
      .map((local) => {
        const device = host * 2 + local;
        return `<div class="jp-device" data-device-card="${device}"><strong>Device ${device}</strong><div class="jp-device-arrays">${Object.keys(
          arrays,
        )
          .map(
            (name) =>
              `<button type="button" class="jp-local-array" data-local="${name}" data-device="${device}"><code>${name}</code><span class="jp-local-slot"><span class="jp-matrix"><span class="jp-slice" data-local-slice></span></span></span><span class="jp-small" data-local-shape></span></button>`,
          )
          .join(
            '',
          )}</div><span class="jp-unused jp-small" data-unused hidden>Not used</span></div>`;
      })
      .join('');
  });
  function placement(name) {
    const mesh = layouts[layout].mesh,
      config = arrays[name];
    const splits = config.axes.map((axes) => axes.reduce((size, axis) => size * mesh[axis], 1));
    const shape = config.shape.map((size, dimension) => size / splits[dimension]);
    const shards = Array.from({ length: splits[0] * splits[1] }, (_, id) => ({
      id,
      start: [Math.floor(id / splits[1]) * shape[0], (id % splits[1]) * shape[1]],
      shape,
      devices: [],
    }));
    const count = mesh.reduce((a, b) => a * b, 1);
    const devices = Array.from({ length: 4 }, (_, device) => {
      if (device >= count) return null;
      const coordinates = [
        Math.floor(device / (mesh[1] * mesh[2])),
        Math.floor(device / mesh[2]) % mesh[1],
        device % mesh[2],
      ];
      const index = config.axes.map((axes) =>
        axes.reduce((value, axis) => value * mesh[axis] + coordinates[axis], 0),
      );
      const shard = shards[index[0] * splits[1] + index[1]];
      shard.devices.push(device);
      return shard;
    });
    return { shards, devices };
  }
  function size(matrix, shape) {
    matrix.style.setProperty('--rows', shape[0]);
    matrix.style.setProperty('--cols', shape[1]);
  }
  function position(element, shard, globalShape) {
    element.style.top = `${(100 * shard.start[0]) / globalShape[0]}%`;
    element.style.left = `${(100 * shard.start[1]) / globalShape[1]}%`;
    element.style.height = `${(100 * shard.shape[0]) / globalShape[0]}%`;
    element.style.width = `${(100 * shard.shape[1]) / globalShape[1]}%`;
    element.style.setProperty('--jp-color', colors[shard.id]);
    element.style.setProperty('--jp-fill', pale[shard.id]);
  }
  function sliceLabel(name, shard) {
    const pieces = [];
    if (shard.shape[0] !== arrays[name].shape[0])
      pieces.push(`rows ${shard.start[0]}–${shard.start[0] + shard.shape[0] - 1}`);
    if (shard.shape[1] !== arrays[name].shape[1])
      pieces.push(`columns ${shard.start[1]}–${shard.start[1] + shard.shape[1] - 1}`);
    return pieces.length ? `${name}, ${pieces.join(', ')}` : `All of ${name}`;
  }
  function render() {
    const mesh = layouts[layout].mesh;
    const placements = Object.fromEntries(
      Object.keys(arrays).map((name) => [name, placement(name)]),
    );
    const selected = placements[selectedArray].shards.find((shard) =>
      anchor.every(
        (value, i) => value >= shard.start[i] && value < shard.start[i] + shard.shape[i],
      ),
    );
    root
      .querySelectorAll('button[data-layout]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(button.dataset.layout === layout)),
      );
    root.querySelectorAll('[data-mesh-axis]').forEach((el) => {
      el.textContent = mesh[Number(el.dataset.meshAxis)];
    });
    root.querySelector('[data-caption]').textContent = layouts[layout].caption;
    Object.entries(placements).forEach(([name, { shards, devices }]) => {
      const source = root.querySelector(`[data-source-array="${name}"]`);
      size(source, arrays[name].shape);
      source.querySelectorAll('button[data-slice]').forEach((button, i) => {
        const shard = shards[i];
        button.hidden = !shard;
        if (!shard) return;
        position(button, shard, arrays[name].shape);
        button.setAttribute('aria-label', `Find ${sliceLabel(name, shard)} on the devices`);
        button.setAttribute('aria-pressed', String(name === selectedArray && shard === selected));
      });
      devices.forEach((shard, i) => {
        const button = root.querySelector(`button[data-local="${name}"][data-device="${i}"]`);
        button.disabled = !shard;
        const active = name === selectedArray && shard === selected;
        button.setAttribute('aria-pressed', String(active));
        if (shard) {
          size(button.querySelector('.jp-matrix'), arrays[name].shape);
          const local = button.querySelector('[data-local-slice]');
          position(local, shard, arrays[name].shape);
          local.classList.toggle('jp-selected-slice', active);
          button.querySelector('[data-local-shape]').textContent = shard.shape.join(' × ');
          button.setAttribute(
            'aria-label',
            `Device ${i}: ${sliceLabel(name, shard)}. Show its source.`,
          );
          button.dataset.shard = shard.id;
        } else delete button.dataset.shard;
      });
    });
    root.querySelectorAll('[data-device-card]').forEach((card) => {
      const device = Number(card.dataset.deviceCard),
        used = layout !== 'none' || device === 0;
      card.querySelector('.jp-device-arrays').hidden = !used;
      card.querySelector('[data-unused]').hidden = used;
      card.classList.toggle('jp-unused-device', !used);
      card.classList.toggle('jp-selected-device', selected.devices.includes(device));
      card.style.setProperty('--jp-color', colors[selected.id]);
    });
    const owners = selected.devices,
      destinations =
        owners.length === 1
          ? `Device ${owners[0]}`
          : `Devices ${owners.slice(0, -1).join(', ')} and ${owners.at(-1)}`;
    const trace = root.querySelector('[data-trace]');
    trace.textContent = `${sliceLabel(selectedArray, selected)} → ${destinations}`;
    trace.style.setProperty('--jp-color', colors[selected.id]);
    root.dataset.layout = layout;
    root.dataset.selectedArray = selectedArray;
    root.dataset.selected = selected.id;
    root.dataset.shards = JSON.stringify(
      Object.fromEntries(Object.entries(placements).map(([name, p]) => [name, p.shards])),
    );
  }
  root.addEventListener('click', (event) => {
    const mode = event.target.closest('button[data-layout]');
    const source = event.target.closest('button[data-source]');
    const local = event.target.closest('button[data-local]');
    if (mode) layout = mode.dataset.layout;
    else if (source) {
      selectedArray = source.dataset.source;
      anchor = placement(selectedArray).shards[Number(source.dataset.slice)].start.slice();
    } else if (local) {
      selectedArray = local.dataset.local;
      const shard = placement(selectedArray).devices[Number(local.dataset.device)];
      if (!shard) return;
      anchor = shard.start.slice();
    } else return;
    render();
  });
  render();
})();
