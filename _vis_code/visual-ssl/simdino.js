(() => {
  'use strict';
  const root = document.getElementById('ssl-simdino');
  if (!root) return;
  const { colors, names, scene, math } = window.VisualSSL;
  const presets = {
    collapsed: [0, 0, 0, 0],
    line: [0, 0, Math.PI, Math.PI],
    spread: [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2],
  };
  const epsilon = 0.5,
    scale = 2 / (4 * epsilon ** 2),
    maxRate = Math.log(5),
    pairGap = 0.2;
  let angles = presets.spread.slice(),
    frame;
  root.querySelector('.ss-images').innerHTML = names
    .slice(0, 4)
    .map(
      (name, i) =>
        `<div style="--ssl-item:${colors[i]}"><span class="ss-pair">${scene(i, '0 0 70 65')}${scene(i, '30 15 70 65')}</span><span><i class="ssl-dot"></i>${name}</span></div>`,
    )
    .join('');
  const pathSector = (x, y, r, start, end) =>
    `M${x} ${y}L${x + r * Math.cos(start)} ${y + r * Math.sin(start)}A${r} ${r} 0 ${end - start > Math.PI ? 1 : 0} 1 ${x + r * Math.cos(end)} ${y + r * Math.sin(end)}Z`;
  function render() {
    const vectors = angles.map((a) => [Math.cos(a - pairGap / 2), Math.sin(a - pairGap / 2)]);
    const teachers = angles.map((a) => [Math.cos(a + pairGap / 2), Math.sin(a + pairGap / 2)]);
    const alignment =
      vectors.reduce(
        (sum, vector, i) =>
          sum + 0.5 * ((vector[0] - teachers[i][0]) ** 2 + (vector[1] - teachers[i][1]) ** 2),
        0,
      ) / vectors.length;
    const xx = vectors.reduce((sum, v) => sum + v[0] ** 2, 0),
      yy = vectors.reduce((sum, v) => sum + v[1] ** 2, 0),
      xy = vectors.reduce((sum, v) => sum + v[0] * v[1], 0);
    const codingRate = 0.5 * Math.log((1 + scale * xx) * (1 + scale * yy) - (scale * xy) ** 2);
    const groups = [];
    [
      ['student', vectors],
      ['teacher', teachers],
    ].forEach(([model, points]) => {
      points.forEach((vector, i) => {
        const group = groups.find(
          (g) =>
            g.model === model &&
            Math.hypot(g.vector[0] - vector[0], g.vector[1] - vector[1]) < 0.001,
        );
        if (group) group.indices.push(i);
        else groups.push({ vector, indices: [i], model });
      });
    });
    const links = vectors
      .map(
        (vector, i) =>
          `<line x1="${150 + 98 * vector[0]}" y1="${142 - 98 * vector[1]}" x2="${150 + 98 * teachers[i][0]}" y2="${142 - 98 * teachers[i][1]}" stroke="#b6bdc7" stroke-width="1.5"/>`,
      )
      .join('');
    const markers = groups
      .map(({ vector, indices, model }) => {
        const x = 150 + 98 * vector[0],
          y = 142 - 98 * vector[1],
          r = indices.length > 1 ? 8 : 6;
        const teacher = model === 'teacher';
        const glyph =
          indices.length === 1
            ? `<circle cx="${x}" cy="${y}" r="${r}" fill="${teacher ? 'white' : colors[indices[0]]}" stroke="${colors[indices[0]]}" stroke-width="2"/>`
            : indices
                .map(
                  (i, j) =>
                    `<path d="${pathSector(x, y, r, (j * 2 * Math.PI) / indices.length, ((j + 1) * 2 * Math.PI) / indices.length)}" fill="${colors[i]}"/>`,
                )
                .join('') +
              (teacher ? `<circle cx="${x}" cy="${y}" r="${r - 2.5}" fill="white"/>` : '');
        return `<g data-model="${model}" data-count="${indices.length}"><title>${model}: ${indices.map((i) => names[i]).join(', ')} (${vector.map((v) => v.toFixed(2)).join(', ')})</title><circle cx="${x}" cy="${y}" r="${r + 2}" fill="white"/>${glyph}${indices.length > 1 ? `<text x="${x + r + 5}" y="${y + 4}">×${indices.length}</text>` : ''}</g>`;
      })
      .join('');
    root.querySelector('.ss-plot').innerHTML =
      `<svg viewBox="0 0 300 290" aria-hidden="true"><path d="M35 142H265M150 27V257" stroke="#dedee3" stroke-dasharray="3 5"/><circle cx="150" cy="142" r="98" fill="none" stroke="#aeb6c0" stroke-width="1.5"/>${links}${markers}</svg>`;
    root.querySelector('[data-alignment]').textContent = alignment.toFixed(3);
    root.querySelector('[data-rate]').textContent = codingRate.toFixed(2);
    root.querySelector('[data-rate-bar]').style.width = `${(100 * codingRate) / maxRate}%`;
    root.dataset.vectors = JSON.stringify(vectors);
    root.dataset.teacherVectors = JSON.stringify(teachers);
    root.dataset.alignment = alignment;
    root.dataset.rate = codingRate;
  }
  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-preset]');
    if (!button) return;
    cancelAnimationFrame(frame);
    const name = button.dataset.preset,
      start = angles.slice();
    const delta = presets[name].map((target, i) =>
      Math.atan2(Math.sin(target - start[i]), Math.cos(target - start[i])),
    );
    root
      .querySelectorAll('[data-preset]')
      .forEach((el) => el.setAttribute('aria-pressed', String(el === button)));
    root.dataset.preset = name;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
      angles = presets[name].slice();
      render();
      return;
    }
    const begin = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - begin) / 450),
        eased = t * t * (3 - 2 * t);
      angles = start.map((angle, i) => angle + delta[i] * eased);
      render();
      if (t < 1) frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  });
  root.dataset.preset = 'spread';
  math(root);
  render();
})();
