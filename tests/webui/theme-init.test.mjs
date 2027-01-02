import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const script = readFileSync(
  new URL("../../deep_research/webui/static/js/theme-init.js", import.meta.url),
  "utf8",
);

function runThemeInit({ uiTheme, saved = null, storageThrows = false }) {
  const root = { dataset: { uiTheme } };
  const localStorage = {
    getItem(key) {
      assert.equal(key, "dr-theme");
      if (storageThrows) throw new Error("storage blocked");
      return saved;
    },
  };
  vm.runInNewContext(script, { document: { documentElement: root }, localStorage });
  return root.dataset.theme;
}

test("original follows prefers-color-scheme when no choice was saved", () => {
  assert.equal(runThemeInit({ uiTheme: "original" }), undefined);
});

test("original applies an explicit saved light/dark choice", () => {
  assert.equal(runThemeInit({ uiTheme: "original", saved: "light" }), "light");
  assert.equal(runThemeInit({ uiTheme: "original", saved: "dark" }), "dark");
  assert.equal(runThemeInit({ uiTheme: "original", saved: "bogus" }), undefined);
});

test("LCARS is light-first unless the user saved dark", () => {
  assert.equal(runThemeInit({ uiTheme: "lcars" }), "light");
  assert.equal(runThemeInit({ uiTheme: "lcars", saved: "light" }), "light");
  assert.equal(runThemeInit({ uiTheme: "lcars", saved: "dark" }), "dark");
});

test("blocked localStorage still applies the LCARS light default", () => {
  assert.equal(runThemeInit({ uiTheme: "lcars", storageThrows: true }), "light");
  assert.equal(runThemeInit({ uiTheme: "original", storageThrows: true }), undefined);
});
