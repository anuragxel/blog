/* Schematic interactions, not learned attention weights. */
(() => {
  'use strict';
  const root = document.getElementById('attention-figure');
  if (!root) return;
  const ns = 'http://www.w3.org/2000/svg';
  const imageNodes = Array.from({length: 6}, (_, i) => ({group: 'image', index: i, x: 30 + i * 48, y: 69}));
  const mapNodes = Array.from({length: 3}, (_, i) => ({group: 'map', index: i, x: 78 + i * 72, y: 233}));
  let selected = {group: 'map', index: 1};
  const panels = [...root.querySelectorAll('.panel')];

  function svgElement(name, attrs = {}, text) {
    const el = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function label(svg, text, x, y, cls = '', anchor = 'middle') {
    svg.append(svgElement('text', {x, y, class: cls, 'text-anchor': anchor}, text));
  }
  function edge(svg, method, source, target, geometry = false) {
    const sameRow = source.y === target.y;
    let d;
    if (source.x === target.x && sameRow) {
      d = `M ${source.x - 8} ${source.y - 13} C ${source.x - 40} ${source.y - 48}, ${source.x + 40} ${source.y - 48}, ${source.x + 8} ${source.y - 13}`;
    } else if (sameRow) {
      const lift = Math.min(48, 16 + Math.abs(source.x - target.x) * .15);
      d = `M ${source.x} ${source.y - 14} Q ${(source.x + target.x) / 2} ${source.y - lift - 30} ${target.x} ${target.y - 17}`;
    } else {
      const direction = target.y > source.y ? 1 : -1;
      d = `M ${source.x} ${source.y + direction * 14} C ${source.x} ${(source.y + target.y) / 2}, ${target.x} ${(source.y + target.y) / 2}, ${target.x} ${target.y - direction * 18}`;
    }
    svg.append(svgElement('path', {d, class: `edge ${source.group === 'map' ? 'from-map' : ''} ${geometry ? 'projection' : ''}`, 'marker-end': `url(#${method}-${geometry ? 'geometry' : source.group}-arrow)`}));
  }
  function node(svg, item, isSource, muted = false) {
    const active = selected.group === item.group && selected.index === item.index;
    const g = svgElement('g', {class: `node ${item.group} ${active ? 'selected' : ''} ${isSource ? 'source' : ''} ${muted && !active ? 'muted' : ''}`, tabindex: 0, role: 'button', 'aria-label': `Inspect ${item.group} token ${item.index + 1}`, 'aria-pressed': String(active), 'data-group': item.group, 'data-index': item.index});
    g.append(svgElement('rect', {x: item.x - 12, y: item.y - 12, width: 24, height: 24, rx: 3}));
    if (active) g.append(svgElement('rect', {x: item.x - 17, y: item.y - 17, width: 34, height: 34, rx: 5, class: 'selection-ring'}));
    svg.append(g);
  }
  function renderPanel(panel) {
    const method = panel.dataset.method;
    const isImage = selected.group === 'image';
    const target = (isImage ? imageNodes : mapNodes)[selected.index];
    const svg = svgElement('svg', {viewBox: '0 0 300 320', role: 'group', 'aria-label': `${panel.querySelector('h2, h4').textContent}: select a representative token to inspect its inputs`});
    const defs = svgElement('defs');
    ['image', 'map', 'geometry'].forEach(group => {
      const marker = svgElement('marker', {id: `${method}-${group}-arrow`, viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 5, markerHeight: 5, orient: 'auto-start-reverse'});
      marker.append(svgElement('path', {d: 'M 0 0 L 8 4 L 0 8 Z', fill: group === 'image' ? '#2c5fd1' : group === 'map' ? '#a74a18' : '#a1a1aa'}));
      defs.append(marker);
    });
    svg.append(defs);
    label(svg, 'List[Type[Image]]', 150, 16, 'group-title');
    const incoming = method === 'self' ? [...imageNodes, ...mapNodes] : method === 'cross' && !isImage ? imageNodes : [];
    incoming.forEach(source => edge(svg, method, source, target));

    if (method === 'bev') {
      const operation = {x: 150, y: 147, group: 'geometry'};
      if (isImage) edge(svg, method, target, operation, true);
      svg.append(svgElement('path', {d: 'M 59 124 L 241 124 L 221 173 L 79 173 Z', class: 'geometry'}));
      label(svg, 'Depth + camera geometry', 150, 145);
      label(svg, 'Lift and splat', 150, 162, 'hint');
      for (let row = 0; row < 5; row++) for (let col = 0; col < 16; col++) {
        svg.append(svgElement('rect', {x: 54 + col * 12, y: 205 + row * 12, width: 12, height: 12, class: 'bev-cell'}));
      }
      if (isImage) edge(svg, method, {x: 150, y: 164, group: 'geometry'}, {x: 150, y: 221}, true);
      if (!isImage) {
        const cell = {x: 150, y: 235, group: 'map'};
        edge(svg, method, {x: 150, y: 164, group: 'geometry'}, cell, true);
        svg.append(svgElement('rect', {x: 144, y: 229, width: 12, height: 12, fill: '#f3ccad', stroke: '#18181b', 'stroke-width': 2}));
      }
      const hit = svgElement('rect', {x: 49, y: 200, width: 202, height: 70, fill: 'transparent', class: 'node', role: 'button', tabindex: 0, 'aria-label': 'Inspect a BEV cell', 'data-group': 'map', 'data-index': 1});
      svg.append(hit);
      label(svg, 'List[Type[BEV]]', 150, 291, 'group-title map-label');
      label(svg, 'Cells have fixed spatial addresses.', 150, 310, 'hint');
    } else {
      mapNodes.forEach(item => node(svg, item, method === 'self', method === 'cross' && isImage));
      label(svg, 'List[Type[FlatMap]]', 150, 291, 'group-title map-label');
      label(svg, 'Keep these tokens for the decoder.', 150, 310, 'hint');
    }
    imageNodes.forEach(item => node(svg, item, incoming.includes(item), method === 'cross' && isImage));
    if (isImage && method === 'cross') label(svg, 'No incoming update', 150, 157, 'hint');
    if (method === 'self') label(svg, isImage ? 'Reads images + map tokens' : 'Reads images + other map tokens', 150, 177, 'hint');
    if (method === 'cross' && !isImage) label(svg, 'Reads fixed image tokens', 150, 177, 'hint');
    panel.querySelector('.diagram').replaceChildren(svg);

    const notes = {
      bev: isImage ? ['Image feature', 'Type[Image]', 'projected into Type[BEV]', 'Depth and camera geometry assign this feature to a place on the grid.'] : ['Selected grid cell', 'Type[BEV]', 'location fixed by construction', 'Collects image features projected to this location.'],
      cross: isImage ? ['Selected image token', 'Type[Image]', 'stays Type[Image]', 'Stays fixed. Only the map queries receive updates.'] : ['Selected map token', 'Learned query', 'learn Type[FlatMap]', 'Reads fixed image tokens and combines their information into a map representation.'],
      self: isImage ? ['Selected image token', 'Type[Image]', 'learn Type[MultiViewImageRep]', 'Reads image and map tokens, building context across views.'] : ['Selected map token', 'Learned query', 'learn Type[FlatMap]', 'Reads image and map tokens. The source image features also gain context across layers.']
    }[method];
    panel.querySelector('.type-note').innerHTML = `${notes[0]}<code>${notes[1]}</code><code class="result-type">${notes[2]}</code>`;
    panel.querySelector('.explanation').innerHTML = notes[3];
  }
  function render() {
    panels.forEach(renderPanel);
    root.querySelectorAll('[data-inspect]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.inspect === selected.group)));
    root.querySelector('.selection-summary').textContent = selected.group === 'image'
      ? 'The distinction becomes visible at the source: only joint self-attention lets the image tokens read from one another inside the lifter.'
      : 'Both attention designs aim for List[Type[FlatMap]]. The difference is whether the source image representations also get to change.';
  }
  root.addEventListener('click', event => {
    const button = event.target.closest('[data-inspect]');
    const token = event.target.closest('[data-group]');
    if (button) selected = {group: button.dataset.inspect, index: button.dataset.inspect === 'image' ? 2 : 1};
    else if (token) selected = {group: token.dataset.group, index: Number(token.dataset.index)};
    else return;
    render();
  });
  root.addEventListener('keydown', event => {
    const token = event.target.closest('[data-group]');
    if (token && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      selected = {group: token.dataset.group, index: Number(token.dataset.index)};
      const method = token.closest('.panel').dataset.method;
      render();
      root.querySelector(`[data-method="${method}"] [data-group="${selected.group}"][data-index="${selected.index}"]`)?.focus();
    }
  });
  render();
})();
