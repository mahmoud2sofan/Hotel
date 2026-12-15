const $ = selector => document.querySelector(selector);
const each = (selector, fn) => document.querySelectorAll(selector).forEach(fn);
$('#menu').onclick = () => {
  const open = $('#nav').classList.toggle('open');
  $('#menu').setAttribute('aria-expanded', open);
};
each('[data-open]', button => button.onclick = () => document.getElementById(button.dataset.open).showModal());
each('[data-close]', button => button.onclick = () => button.closest('dialog').close());
each('dialog', dialog => dialog.addEventListener('click', event => {
  if (event.target === dialog && !event.target.closest('button')) {
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  }
}));
each('[data-enlarge]', button => button.onclick = () => {
  const image = button.querySelector('img');
  $('#viewer img').src = image.src;
  $('#viewer h2').textContent = image.alt;
  $('#viewer').showModal();
});
each('[data-step]', button => button.onclick = () => {
  const input = $('#sample');
  input.value = Number(input.value) + Number(button.dataset.step);
  input.form.requestSubmit();
});
each('[data-view]', button => button.onclick = () => {
  $('#scene').src = '/static/' + button.dataset.view + '.jpg';
  $('#scene').alt = button.dataset.view.endsWith('room') ? 'Illustrative hotel room' : 'Illustrative hotel exterior';
  each('[data-view]', option => option.setAttribute('aria-pressed', option === button));
});
each('[data-submit]', select => select.onchange = () => select.form.requestSubmit());
if ($('#metric')) $('#metric').onchange = event => each('.metric', td => td.textContent = td.dataset[event.target.value]);
if ($('#train')) {
  $('#train-model').onchange = event => {
    each('[data-parameters]', el => el.hidden = el.dataset.parameters !== event.target.value);
    if ($('.notice')) $('.notice').hidden = true;
  };
  $('#train-scope').onchange = () => { if ($('.notice')) $('.notice').hidden = true; };
  $('#train').onsubmit = event => {
    const progress = $('#progress');
    progress.hidden = false;
    if (event.submitter.value === 'load') progress.textContent = 'Loading the saved pipeline…';
    setTimeout(() => each('#train button', button => button.disabled = true), 0);
  };
}
if ($('#predict')) {
  $('#predict-model').onchange = event => {
    each('#pipeline [data-owner]', opt => {
      opt.disabled = opt.hidden = opt.dataset.owner !== event.target.value;
    });
    $('#pipeline').value = 'saved';
  };
  $('#predict').oninput = () => $('#outcome').innerHTML = '<p>Booking or model changed. Run the prediction to update the result.</p>';
  $('#predict').onsubmit = () => { $('#run').disabled = true; $('#run').textContent = 'Predicting…'; };
  if ($('.output') || $('.error')) $('#outcome').scrollIntoView({block:'nearest'});
}
window.addEventListener('pageshow', e => {
  if (e.persisted) {
    each('#train button,#run', b => b.disabled = false);
    if ($('#progress')) $('#progress').hidden = true;
    if ($('#run')) $('#run').textContent = 'Predict cancellation';
  }
});
