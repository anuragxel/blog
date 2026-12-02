(() => {
  'use strict';
  const colors = ['#2c5fd1', '#b15b22', '#7c4ba6', '#277752', '#b04467', '#526b82'];
  const names = ['Mountain', 'Boat', 'House', 'Flower', 'Bicycle', 'Fish'];
  const drawings = [
    '<circle cx="78" cy="17" r="8" fill="#e6c77c"/><path d="M-5 70 30 16 73 70 85 45 108 80H-5Z" fill="#becce8" stroke="#5273a7" stroke-width="2"/><path d="m19 32 11-16 14 18-12-5-5 5Z" fill="white"/><path d="M0 72Q45 54 100 72V80H0Z" fill="#bdd4b3"/><path d="M75 70V37M60 56l15-24 15 24Zm3-13 12-20 12 20Z" fill="#7fa77b" stroke="#426f50" stroke-width="2"/>',
    '<path d="M0 54Q25 46 50 54T100 54V80H0Z" fill="#b6d7e2"/><path d="M23 52h55L65 66H36Z" fill="#bb8064" stroke="#85583f" stroke-width="2"/><path d="M50 51V12l25 32H50M44 20 26 44h18Z" fill="white" stroke="#5273a7" stroke-width="2"/>',
    '<path d="M0 69Q50 60 100 71V80H0Z" fill="#bdd4b3"/><path d="M21 68V35h56v33Z" fill="#e7d5b7" stroke="#8b6b48" stroke-width="2"/><path d="m12 36 36-25 38 25Z" fill="#bd8171" stroke="#865848" stroke-width="2"/><path d="M43 68V48h15v20M29 44h8v10h-8Zm33 0h8v10h-8Z" fill="#c4daea" stroke="#5273a7" stroke-width="2"/>',
    '<path d="M49 72V32M49 58Q24 34 20 51q11 19 29 7M50 62q24-28 32-13-13 19-32 13" fill="#9fbe8e" stroke="#426f50" stroke-width="2"/><g fill="#dda6c3" stroke="#ad668a" stroke-width="1.5"><ellipse cx="49" cy="19" rx="9" ry="13"/><ellipse cx="35" cy="31" rx="13" ry="9"/><ellipse cx="63" cy="31" rx="13" ry="9"/><ellipse cx="49" cy="44" rx="9" ry="13"/></g><circle cx="49" cy="31" r="10" fill="#e6c77c"/>',
    '<g fill="none" stroke-width="3"><g stroke="#62727c"><circle cx="25" cy="54" r="17"/><circle cx="77" cy="54" r="17"/></g><path d="m25 54 17-27 15 27H25l11-19h34l7 19M70 35l-5-15h11M36 26h13" stroke="#aa684a"/></g>',
    '<path d="M0 63q25-12 50 0t50 0v17H0Z" fill="#b6d7e2"/><path d="M16 39q30-34 59 0-29 34-59 0m59 0 19-19v38Z" fill="#e7bd81" stroke="#a47b42" stroke-width="2"/><circle cx="31" cy="35" r="3" fill="#41454a"/><path d="M51 25 58 16 66 29M48 50l12 11 8-16" fill="#c88b69"/><g fill="none" stroke="#95becd"><circle cx="13" cy="15" r="4"/><circle cx="6" cy="27" r="3"/></g>',
  ];
  const scene = (index = 0, crop = '0 0 100 80') =>
    `<svg class="ssl-scene" viewBox="${crop}" preserveAspectRatio="none" aria-hidden="true"><rect width="100" height="80" fill="#f0f4f7"/>${drawings[index]}</svg>`;
  const softmax = (values) => {
    const max = Math.max(...values);
    const exps = values.map((v) => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / sum);
  };
  const normalize = (vector) => {
    const norm = Math.hypot(...vector);
    return vector.map((value) => value / norm);
  };
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const math = (root) =>
    root.querySelectorAll('[data-ssl-tex]').forEach((el) => {
      if (window.katex) window.katex.render(el.dataset.sslTex, el, { throwOnError: false });
      else el.textContent = el.dataset.sslTex;
    });
  window.VisualSSL = { colors, names, scene, softmax, normalize, dot, math };
})();
