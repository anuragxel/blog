/* One causal layer: a growing KV cache versus one recurrent state.
 * Cells represent storage layout; no numeric model or memory loss is simulated.
 */
(() => {
  'use strict';
  const root = document.getElementById('token-memory');
  if (!root) return;
  const colors = ['#2c5fd1', '#b25a16', '#238164', '#8455b0', '#c04458', '#008ca8'];
  let count = 1,
    timer = null;
  function formula(tex) {
    return window.katex ? window.katex.renderToString(tex, { throwOnError: false }) : tex;
  }
  function math(x, y, width, tex) {
    return `<foreignObject x="${x}" y="${y}" width="${width}" height="30"><div xmlns="http://www.w3.org/1999/xhtml" class="tv-math" style="font-size:15px">${formula(tex)}</div></foreignObject>`;
  }
  function arrow(path, color = '#71717a') {
    return `<path d="${path}" fill="none" stroke="${color}" stroke-width="1.8"/>`;
  }
  function render() {
    const name = 'ABCDEF'[count - 1],
      color = colors[count - 1];
    root.querySelector('.tv-stream').innerHTML =
      '<span>Input stream</span>' +
      colors
        .map(
          (color, i) =>
            `<span class="tv-stream-token ${i >= count ? 'tv-future' : ''} ${i === count - 1 ? 'tv-current' : ''}" style="--token-color:${color}">${formula(`x_${'ABCDEF'[i]}`)}</span>`,
        )
        .join('');
    const input = `<text x="56" y="116" text-anchor="middle">Latest input</text><g style="--token-color:${color}"><rect class="tv-slot" x="25" y="137" width="62" height="32" rx="3"/>${math(25, 138, 62, `x_${name}`)}</g>`;
    let cache = '<text x="263" y="22" text-anchor="middle">Stored keys / values</text>';
    for (let i = 0; i < count; i++) {
      const y = 48 + i * 33,
        token = 'ABCDEF'[i];
      cache += `<g class="tv-cache-row ${i === count - 1 ? 'tv-new' : ''}" style="--token-color:${colors[i]}"><rect class="tv-slot" x="189" y="${y}" width="62" height="27" rx="3"/><rect class="tv-slot" x="274" y="${y}" width="62" height="27" rx="3"/>${math(189, y - 2, 62, `k_${token}`)}${math(274, y - 2, 62, `v_${token}`)}</g>`;
    }
    const y = 61.5 + (count - 1) * 33;
    cache += arrow(
      `M 87 153 C 130 153, 145 ${y}, 179 ${y} M 173 ${y - 4} L 179 ${y} L 173 ${y + 4}`,
      color,
    );
    const transformer = root.querySelector('[data-kind="transformer"]');
    transformer.querySelector('.tv-drawing').innerHTML =
      `<svg viewBox="0 0 420 290" role="img" aria-label="${count} separately stored key/value pairs">${input}${cache}</svg>`;
    transformer.querySelector('.tv-summary').textContent =
      `${count} cached ${count === 1 ? 'token' : 'tokens'} · one K/V entry per token`;
    let recurrent = input + arrow('M 87 153 H 132 M 126 149 L 132 153 L 126 157', color);
    recurrent +=
      '<rect x="135" y="128" width="80" height="50" rx="4" fill="none" stroke="#a1a1aa"/><text x="175" y="158" text-anchor="middle">Update</text>';
    recurrent += arrow('M 215 153 H 272 M 266 149 L 272 153 L 266 157', color);
    recurrent += arrow('M 339 128 V 78 H 175 V 125 M 171 119 L 175 125 L 179 119');
    recurrent += '<text x="258" y="65" text-anchor="middle">Previous state</text>';
    recurrent += `<g style="--token-color:${color}" class="tv-state"><rect x="275" y="128" width="128" height="50" rx="4" fill="none" stroke="#71717a"/>`;
    for (let i = 0; i < 4; i++)
      recurrent += `<rect class="tv-state-cell" x="${285 + i * 28}" y="141" width="24" height="24" rx="2"/>`;
    recurrent += math(275, 184, 128, `h_{${count}}\\in\\mathbb{R}^{d_h}`) + '</g>';
    const state = root.querySelector('[data-kind="recurrent"]');
    state.querySelector('.tv-drawing').innerHTML =
      `<svg viewBox="0 0 420 290" role="img" aria-label="The same fixed-width state after ${count} tokens">${recurrent}</svg>`;
    state.querySelector('.tv-summary').textContent =
      '1 recurrent state · the same width at every step';
    root.querySelector('[data-action="next"]').disabled = count === colors.length;
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    const button = root.querySelector('[data-action="play"]');
    button.textContent = 'Play loop';
    button.setAttribute('aria-pressed', 'false');
    root
      .querySelectorAll('.tv-summary')
      .forEach((node) => node.setAttribute('aria-live', 'polite'));
  }
  root.addEventListener('click', (event) => {
    const action = event.target.closest('[data-action]')?.dataset.action;
    if (action === 'play') {
      if (timer) {
        stop();
        return;
      }
      root.querySelectorAll('.tv-summary').forEach((node) => node.setAttribute('aria-live', 'off'));
      const button = root.querySelector('[data-action="play"]');
      button.textContent = 'Pause';
      button.setAttribute('aria-pressed', 'true');
      timer = setInterval(() => {
        count = count === colors.length ? 1 : count + 1;
        render();
      }, 1200);
    } else if (action === 'next') {
      stop();
      count = Math.min(colors.length, count + 1);
      render();
    } else if (action === 'reset') {
      stop();
      count = 1;
      render();
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stop();
  });
  render();
})();
