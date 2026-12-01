/* Qualitative information flow, with hand-authored questions/answers. No LLM or
 * tokenizer runs; line emphasis represents the supporting fact, not measured
 * attention weights or the full multi-layer generation process.
 */
(() => {
  'use strict';
  const root = document.getElementById('projection-rag');
  if (!root) return;
  const examples = {
    where: {
      question: 'Where is the launch event?',
      query: 'Where?',
      token: 2,
      answer: 'Bristol',
      guess: 'London',
    },
    when: {
      question: 'When does the launch event start?',
      query: 'When?',
      token: 4,
      answer: '18:00',
      guess: '19:00',
    },
  };
  let selected = 'where',
    retrieved = true;
  const flow = root.querySelector('.pr-flow'),
    svg = root.querySelector('.pr-edges');
  function draw() {
    if (!retrieved) {
      svg.innerHTML = '';
      return;
    }
    const bounds = flow.getBoundingClientRect();
    const point = (node, right) => {
      const b = node.getBoundingClientRect();
      return [b.left - bounds.left + (right ? b.width : 0), b.top - bounds.top + b.height / 2];
    };
    const query = point(root.querySelector('.pr-query'), true),
      answer = point(root.querySelector('.pr-answer'), false);
    const curve = (a, b) => {
      const mid = (a[0] + b[0]) / 2;
      return `M${a[0]} ${a[1]} C${mid} ${a[1]},${mid} ${b[1]},${b[0]} ${b[1]}`;
    };
    let drawing = '';
    root.querySelectorAll('[data-token]').forEach((node) => {
      const active = Number(node.dataset.token) === examples[selected].token;
      drawing += `<path d="${curve(query, point(node, false))}" fill="none" stroke="${active ? '#238164' : '#c4c4ca'}" stroke-width="${active ? 3 : 1}"/>`;
      if (active)
        drawing += `<path d="${curve(point(node, true), answer)}" fill="none" stroke="#238164" stroke-width="3"/>`;
    });
    svg.setAttribute('viewBox', `0 0 ${bounds.width} ${bounds.height}`);
    svg.innerHTML = drawing;
  }
  function render() {
    const example = examples[selected];
    root.dataset.query = selected;
    root.dataset.retrieved = String(retrieved);
    root.querySelector('[data-question]').textContent = example.question;
    root.querySelector('.pr-query').textContent = example.query;
    root.querySelector('.pr-answer').textContent = retrieved ? example.answer : example.guess;
    root.querySelector('.pr-answer-note').textContent = retrieved
      ? 'From the highlighted token'
      : 'Illustrated guess; no source';
    root.querySelector('.pr-tokens').hidden = !retrieved;
    root.querySelector('.pr-empty').hidden = retrieved;
    root
      .querySelectorAll('[data-token]')
      .forEach(
        (node) => (node.dataset.selected = String(Number(node.dataset.token) === example.token)),
      );
    root
      .querySelectorAll('[data-query]')
      .forEach((button) =>
        button.setAttribute('aria-pressed', String(button.dataset.query === selected)),
      );
    const toggle = root.querySelector('[data-reference]');
    toggle.textContent = retrieved ? 'Remove reference' : 'Add reference';
    toggle.setAttribute('aria-pressed', String(retrieved));
    draw();
  }
  root.addEventListener('click', (event) => {
    const button = event.target.closest('button');
    if (!button) return;
    if (button.dataset.query) selected = button.dataset.query;
    else if (button.hasAttribute('data-reference')) retrieved = !retrieved;
    else return;
    render();
  });
  new ResizeObserver(draw).observe(flow);
  document.fonts.ready.then(draw);
  render();
})();
