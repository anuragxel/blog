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
    maxRate = Math.log(5);
  let angles = presets.collapsed.slice(),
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
    const vectors = angles.map((a) => [Math.cos(a), Math.sin(a)]);
    const xx = vectors.reduce((sum, v) => sum + v[0] ** 2, 0),
      yy = vectors.reduce((sum, v) => sum + v[1] ** 2, 0),
      xy = vectors.reduce((sum, v) => sum + v[0] * v[1], 0);
    const codingRate = 0.5 * Math.log((1 + scale * xx) * (1 + scale * yy) - (scale * xy) ** 2);
    const groups = [];
    vectors.forEach((vector, i) => {
      const group = groups.find(
        (g) => Math.hypot(g.vector[0] - vector[0], g.vector[1] - vector[1]) < 0.001,
      );
      if (group) group.indices.push(i);
      else groups.push({ vector, indices: [i] });
    });
    const markers = groups
      .map(({ vector, indices }) => {
        const x = 150 + 98 * vector[0],
          y = 142 - 98 * vector[1],
          r = indices.length > 1 ? 12 : 8;
        const glyph =
          indices.length === 1
            ? `<circle cx="${x}" cy="${y}" r="${r}" fill="${colors[indices[0]]}"/>`
            : indices
                .map(
                  (i, j) =>
                    `<path d="${pathSector(x, y, r, (j * 2 * Math.PI) / indices.length, ((j + 1) * 2 * Math.PI) / indices.length)}" fill="${colors[i]}"/>`,
                )
                .join('');
        return `<g><title>${indices.map((i) => names[i]).join(', ')}: (${vector.map((v) => v.toFixed(2)).join(', ')})</title><circle cx="${x}" cy="${y}" r="${r + 3}" fill="white" stroke="#fff"/>${glyph}${indices.length > 1 ? `<text x="${x}" y="${y - r - 9}" text-anchor="middle">${indices.length} images</text>` : ''}</g>`;
      })
      .join('');
    root.querySelector('.ss-plot').innerHTML =
      `<svg viewBox="0 0 300 290" aria-hidden="true"><path d="M35 142H265M150 27V257" stroke="#dedee3" stroke-dasharray="3 5"/><circle cx="150" cy="142" r="98" fill="none" stroke="#aeb6c0" stroke-width="1.5"/>${markers}</svg>`;
    root.querySelector('[data-rate]').textContent = codingRate.toFixed(2);
    root.querySelector('[data-rate-bar]').style.width = `${(100 * codingRate) / maxRate}%`;
    root.dataset.vectors = JSON.stringify(vectors);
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
  root.dataset.preset = 'collapsed';
  math(root);
  render();
})();
