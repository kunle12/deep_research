/* Apply the saved theme before first paint (classic, CSP-safe script).
   The original UI follows the OS unless the user saved a choice; LCARS is
   light-first. app.js::initTheme() keeps the toggle in sync afterwards. */
(function () {
  var root = document.documentElement;
  var saved = null;
  try {
    saved = localStorage.getItem("dr-theme");
  } catch (e) {}
  if (root.dataset.uiTheme === "lcars") {
    root.dataset.theme = saved === "dark" ? "dark" : "light";
  } else if (saved === "light" || saved === "dark") {
    root.dataset.theme = saved;
  }
})();
