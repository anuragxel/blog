(() => {
  'use strict';
  const root = document.getElementById('ssl-simclr');
  if (!root) return;
  const { names, scene, dot, softmax, math } = window.VisualSSL;
  const centers = [
    -Math.PI / 2,
    Math.PI / 6,
    (5 * Math.PI) / 6,
    -Math.PI / 6,
    Math.PI / 2,
    (7 * Math.PI) / 6,
  ];
  const angles = centers.flatMap((angle) => [angle - 0.24, angle + 0.24]);
  const embeddings = angles.map((angle) => [Math.cos(angle), Math.sin(angle)]);
  const green = '#277752',
    red = '#b14d46';
  let batch = 3,
    temperature = 0.3,
    anchor = 0;
  const crop = (index) => scene(Math.floor(index / 2), index % 2 ? '30 15 70 65' : '0 0 70 65');
  const cropName = (index) =>
    `${names[Math.floor(index / 2)].toLowerCase()} crop ${(index % 2) + 1}`;
  root.querySelector('.sc-candidates').innerHTML = embeddings
    .map(
      (_, index) =>
        `<div class="sc-candidate" data-candidate="${index}"><button type="button" class="sc-crop" data-view="${index}" aria-label="Select ${cropName(index)} as anchor">${crop(index)}<span data-role></span></button><span class="sc-similarity"></span><span class="sc-weight"><span class="ssl-track"><span></span></span><span class="sc-percent"></span></span></div>`,
    )
    .join('');

  function plot(partner) {
    const point = (angle, radius = 108) => [
      180 + radius * Math.cos(angle),
      165 + radius * Math.sin(angle),
    ];
    const arcs = [],
      markers = [];
    for (let index = 0; index < 2 * batch; index++) {
      const angle = angles[index],
        [x, y] = point(angle),
        selected = index === anchor,
        positive = index === partner;
      const color = selected ? '#18181b' : positive ? green : red;
      if (!selected && Math.abs(Math.sin(angle - angles[anchor])) > 1e-6) {
        // Direction of the loss gradient along the circle, with the anchor held fixed.
        const direction = (positive ? -1 : 1) * Math.sign(Math.sin(angle - angles[anchor]));
        const [sx, sy] = point(angle, 135),
          [ex, ey] = point(angle + direction * 0.25, 135);
        arcs.push(
          `<path d="M${sx} ${sy}A135 135 0 0 ${direction > 0 ? 1 : 0} ${ex} ${ey}" fill="none" stroke="${color}" stroke-width="2" marker-end="url(#sc-${positive ? 'pull' : 'push'})"/>`,
        );
      }
      const thumbnail = crop(index).replace(
        'class="ssl-scene"',
        `x="${x - 17}" y="${y - 16}" width="34" height="32" style="width:34px;height:32px"`,
      );
      markers.push(
        `<g class="sc-point" role="button" tabindex="0" data-view="${index}" aria-label="Select ${cropName(index)} as anchor" aria-pressed="${selected}"><title>${cropName(index)}: [${embeddings[index].map((v) => v.toFixed(2)).join(', ')}]</title><rect x="${x - 21}" y="${y - 20}" width="42" height="40" rx="4" fill="white" stroke="${color}" stroke-width="${selected ? 3 : 2}"/>${thumbnail}${selected ? `<text x="${x}" y="${y + 34}" text-anchor="middle">Anchor</text>` : ''}</g>`,
      );
    }
    const [ax, ay] = point(angles[anchor], 83);
    root.querySelector('.sc-plot').innerHTML =
      `<svg viewBox="0 0 360 340" role="group" aria-label="Crop embeddings; green arrows pull the positive closer and red arrows push negatives away"><defs>${[
        ['pull', green],
        ['push', red],
      ]
        .map(
          ([name, color]) =>
            `<marker id="sc-${name}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="${color}"/></marker>`,
        )
        .join(
          '',
        )}</defs><path d="M40 165H320M180 25V305" stroke="#dedee3" stroke-dasharray="3 5"/><circle cx="180" cy="165" r="108" fill="none" stroke="#d5d8de"/><path d="M180 165L${ax} ${ay}" stroke="#18181b" stroke-width="1.5"/><circle cx="180" cy="165" r="3" fill="#18181b"/>${arcs.join('')}${markers.join('')}</svg>`;
  }
  function render() {
    const partner = anchor ^ 1;
    const candidates = Array.from({ length: 2 * batch }, (_, i) => i).filter((i) => i !== anchor);
    const similarities = candidates.map((i) => dot(embeddings[anchor], embeddings[i]));
    const weights = softmax(similarities.map((value) => value / temperature));
    root.querySelectorAll('[data-candidate]').forEach((row) => {
      const index = Number(row.dataset.candidate),
        position = candidates.indexOf(index);
      row.hidden = position === -1;
      if (row.hidden) return;
      const positive = index === partner;
      row.classList.toggle('sc-positive', positive);
      row.style.setProperty('--ssl-item', positive ? green : red);
      row.querySelector('[data-role]').textContent = positive ? 'Positive' : 'Negative';
      row.querySelector('.sc-similarity').textContent = similarities[position].toFixed(2);
      row.querySelector('.ssl-track > span').style.width = `${100 * weights[position]}%`;
      row.querySelector('.sc-percent').textContent = `${(100 * weights[position]).toFixed(1)}%`;
      row.dataset.weight = weights[position];
      row.dataset.similarity = similarities[position];
    });
    root.querySelector('[data-anchor-crop]').innerHTML = crop(anchor);
    const positiveWeight = weights[candidates.indexOf(partner)];
    const values = {
      'view-count': `${batch} images → ${2 * batch} crops`,
      'batch-value': batch,
      'temperature-value': temperature.toFixed(2),
      'positive-weight': `${(100 * positiveWeight).toFixed(1)}%`,
      loss: (-Math.log(positiveWeight)).toFixed(2),
      'candidate-count': 2 * batch - 1,
      'negative-count': 2 * batch - 2,
    };
    Object.entries(values).forEach(([key, value]) => {
      root.querySelector(`[data-${key}]`).textContent = value;
    });
    root.dataset.anchor = anchor;
    root.dataset.loss = -Math.log(positiveWeight);
    root.dataset.embeddings = JSON.stringify(embeddings.slice(0, 2 * batch));
    plot(partner);
  }
  root.addEventListener('click', (event) => {
    const view = event.target.closest('[data-view]');
    if (view) {
      anchor = Number(view.dataset.view);
      render();
    }
  });
  root.addEventListener('keydown', (event) => {
    const view = event.target.closest('.sc-point');
    if (view && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      anchor = Number(view.dataset.view);
      render();
      root.querySelector(`.sc-point[data-view="${anchor}"]`).focus();
    }
  });
  root.querySelector('[data-batch]').addEventListener('input', (event) => {
    batch = Number(event.target.value);
    if (anchor >= 2 * batch) anchor = 0;
    render();
  });
  root.querySelector('[data-temperature]').addEventListener('input', (event) => {
    temperature = Number(event.target.value);
    render();
  });
  math(root);
  render();
})();
