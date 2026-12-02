/* A small linear example of gradient-versus-EMA updates, not a DINO training run. */
(() => {
  'use strict';
  const root = document.getElementById('ssl-dino');
  if (!root) return;
  const { colors, scene, dot, softmax, math } = window.VisualSSL;
  const initial = [
    [0.9, -0.3, 0.1],
    [-0.3, 0.9, 0],
    [0.2, 0.1, 0.1],
    [-0.3, -0.2, 0.1],
  ];
  const teacherInput = [0.9, 0.2, 1],
    studentInput = [0.2, 0.9, 1];
  const teacherTemperature = 0.5,
    studentTemperature = 0.7,
    rate = 0.15,
    momentum = 0.9;
  let teacher, student, phase, steps;
  root.querySelector('[data-teacher-crop]').innerHTML = scene(0);
  root.querySelector('[data-student-crop]').innerHTML = scene(0, '42 18 55 55');
  for (const branch of ['teacher', 'student']) {
    root.querySelector(`[data-${branch}-output]`).innerHTML = colors
      .slice(0, 4)
      .map(
        (color, i) =>
          `<div class="sd-bin" style="--ssl-item:${color}"><span>${i + 1}</span><span class="ssl-track"><span></span></span><span data-percent></span></div>`,
      )
      .join('');
  }
  const output = (weights, input, temperature) =>
    softmax(weights.map((row) => dot(row, input) / temperature));
  function render(message) {
    const teacherProb = output(teacher, teacherInput, teacherTemperature);
    const studentProb = output(student, studentInput, studentTemperature);
    [
      ['teacher', teacherProb],
      ['student', studentProb],
    ].forEach(([branch, probs]) => {
      root.querySelectorAll(`[data-${branch}-output] .sd-bin`).forEach((row, i) => {
        row.querySelector('.ssl-track > span').style.width = `${100 * probs[i]}%`;
        row.querySelector('[data-percent]').textContent = `${Math.round(100 * probs[i])}%`;
      });
      root.dataset[`${branch}Probabilities`] = JSON.stringify(probs);
    });
    root.dataset.teacherWeights = JSON.stringify(teacher);
    root.dataset.studentWeights = JSON.stringify(student);
    root.dataset.phase = phase;
    root.dataset.steps = steps;
    root.dataset.crossEntropy = -teacherProb.reduce(
      (sum, p, i) => sum + p * Math.log(studentProb[i]),
      0,
    );
    root.querySelector('[data-train]').disabled = phase !== 'student' || steps >= 12;
    root.querySelector('[data-update]').disabled = phase !== 'teacher';
    root.querySelector('[data-status]').textContent = message;
  }
  function flash(branch) {
    root.querySelectorAll('.sd-active').forEach((el) => el.classList.remove('sd-active'));
    root.querySelector(`[data-${branch}-model]`).classList.add('sd-active');
    root.querySelector(branch === 'student' ? '.sd-match' : '.sd-ema').classList.add('sd-active');
  }
  function reset() {
    student = initial.map((row) => row.slice());
    teacher = initial.map((row) => row.slice());
    phase = 'student';
    steps = 0;
    root.querySelectorAll('.sd-active').forEach((el) => el.classList.remove('sd-active'));
    render('Watch the student’s bars when you click “Train student”.');
  }
  root.querySelector('[data-train]').addEventListener('click', () => {
    if (phase !== 'student' || steps >= 12) return;
    const target = output(teacher, teacherInput, teacherTemperature);
    const prediction = output(student, studentInput, studentTemperature);
    student = student.map((row, i) =>
      row.map(
        (weight, j) =>
          weight - (rate * (prediction[i] - target[i]) * studentInput[j]) / studentTemperature,
      ),
    );
    phase = 'teacher';
    flash('student');
    render('The student’s bars moved toward the teacher’s. Now update the teacher.');
  });
  root.querySelector('[data-update]').addEventListener('click', () => {
    if (phase !== 'teacher') return;
    teacher = teacher.map((row, i) =>
      row.map((weight, j) => momentum * weight + (1 - momentum) * student[i][j]),
    );
    phase = 'student';
    steps++;
    flash('teacher');
    render(
      steps === 12
        ? 'Reset to try the updates again.'
        : 'The teacher’s weights have moved toward the student’s. Train the student again.',
    );
  });
  root.querySelector('[data-reset]').addEventListener('click', reset);
  math(root);
  reset();
})();
