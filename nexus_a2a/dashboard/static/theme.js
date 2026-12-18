/* nexus-a2a dashboard — theme (light / dark / system).
 *
 * Loaded synchronously in <head>, before the stylesheet paints, so the page
 * never flashes the wrong theme. The choice is a display preference only and
 * is kept in localStorage; "system" follows prefers-color-scheme live.
 * Any element with data-theme-set="light|dark|system" acts as a switch.
 */
'use strict';

(function () {
  var KEY = 'nexus-ui-theme';
  var root = document.documentElement;
  var media = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

  function stored() {
    try {
      var v = window.localStorage.getItem(KEY);
      return v === 'light' || v === 'dark' ? v : 'system';
    } catch (_) {
      return 'system'; // storage blocked: follow the system
    }
  }

  function apply(choice) {
    var dark = choice === 'dark' || (choice === 'system' && !!media && media.matches);
    root.setAttribute('data-theme', dark ? 'dark' : 'light');
    root.setAttribute('data-theme-choice', choice);
    var buttons = document.querySelectorAll('[data-theme-set]');
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].setAttribute('aria-pressed', buttons[i].getAttribute('data-theme-set') === choice ? 'true' : 'false');
    }
  }

  function choose(choice) {
    if (choice !== 'light' && choice !== 'dark') choice = 'system';
    try {
      if (choice === 'system') window.localStorage.removeItem(KEY);
      else window.localStorage.setItem(KEY, choice);
    } catch (_) { /* preference just isn't remembered */ }
    apply(choice);
  }

  apply(stored());

  if (media) {
    var onSystemChange = function () { if (stored() === 'system') apply('system'); };
    if (media.addEventListener) media.addEventListener('change', onSystemChange);
    else if (media.addListener) media.addListener(onSystemChange);
  }

  // Another tab changed the theme.
  window.addEventListener('storage', function (ev) { if (ev.key === KEY) apply(stored()); });

  document.addEventListener('DOMContentLoaded', function () {
    apply(stored()); // sync the switches' pressed state now they exist
    document.addEventListener('click', function (ev) {
      var target = ev.target;
      var button = target && target.closest ? target.closest('[data-theme-set]') : null;
      if (button) choose(button.getAttribute('data-theme-set'));
    });
  });
})();
