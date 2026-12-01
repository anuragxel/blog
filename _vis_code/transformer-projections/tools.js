/* Predrawn calls illustrate the interface contract; no language model or tool runs. */
(() => {
  'use strict';
  const root = document.getElementById('projection-tools');
  if (!root) return;
  const interfaces = [
    { name: 'sum', args: ['a', 'b'] },
    { name: 'add', args: ['left', 'right'] },
  ];
  let selected = 0;
  function render() {
    const tool = interfaces[selected];
    root.querySelector('.pt-interface').textContent =
      `${tool.name}(${tool.args.join(', ')})\n\nAdds two numbers.`;
    const call = { name: tool.name, arguments: { [tool.args[0]]: 2, [tool.args[1]]: 3 } };
    root.querySelector('.pt-call').textContent = JSON.stringify(call, null, 2);
    root.dataset.interface = String(selected);
  }
  root.querySelector('[data-interface]').addEventListener('click', () => {
    selected = 1 - selected;
    render();
  });
  render();
})();
