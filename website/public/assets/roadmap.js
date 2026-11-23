// the summary counts itself from the items, so the page never disagrees with its own list
(function () {
  var n = {d: 0, n: 0, p: 0}, all = 0;
  document.querySelectorAll('.items li').forEach(function (li) {
    var k = li.classList.contains('d') ? 'd' : li.classList.contains('n') ? 'n' : 'p';
    n[k]++; all++;
  });
  ['d', 'n', 'p'].forEach(function (k) { var e = document.getElementById('n-' + k); if (e) e.textContent = n[k]; });
  if (all) {
    document.getElementById('b-d').style.width = (100 * n.d / all) + '%';
    document.getElementById('b-n').style.width = (100 * n.n / all) + '%';
  }
  // each area gets the same bar as the top, under its heading, with its own counts
  document.querySelectorAll('.area').forEach(function (area) {
    var c = {d: 0, n: 0, p: 0}, t = 0;
    area.querySelectorAll('.items li').forEach(function (li) {
      c[li.classList.contains('d') ? 'd' : li.classList.contains('n') ? 'n' : 'p']++; t++;
    });
    if (!t) return;
    var mini = document.createElement('div'), bar = document.createElement('div'), label = document.createElement('span');
    mini.className = 'mini';
    bar.className = 'bar';
    [['d', c.d], ['n', c.n]].forEach(function (x) {
      var i = document.createElement('i');
      i.className = x[0];
      i.style.width = (100 * x[1] / t) + '%';
      bar.appendChild(i);
    });
    label.textContent = c.d + ' done · ' + c.n + ' in progress · ' + c.p + ' planned';
    mini.appendChild(bar);
    mini.appendChild(label);
    area.querySelector('h2').after(mini);
  });
})();
