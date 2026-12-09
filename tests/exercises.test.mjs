// Every exercise file loads, has a starter, and the untouched starter code does NOT pass.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
const require = createRequire(import.meta.url);
const { loadExercise, runChecks } = require("./exercise_harness.cjs");

const root = new URL("../courses/", import.meta.url).pathname;
for (const course of fs.readdirSync(root)) {
  const dir = path.join(root, course, "exercises");
  if (!fs.existsSync(dir)) continue;
  for (const f of fs.readdirSync(dir).filter((x) => x.endsWith(".js"))) {
    test(`${course}/${f}: loads and the starter does not pass`, async () => {
      const ex = loadExercise(path.join(dir, f));
      assert.equal(ex.id, f.replace(/\.js$/, ""));
      assert.ok(ex.starter && ex.prompt && typeof ex.tests === "function");
      const r = await runChecks(ex, ex.starter);
      assert.equal(r.passed, false);
    });
  }
}

// Reference solutions kept beside a course (courses/<slug>/solutions/<id>.js, never served) must pass.
for (const course of fs.readdirSync(root)) {
  const sdir = path.join(root, course, "solutions");
  if (!fs.existsSync(sdir)) continue;
  for (const f of fs.readdirSync(sdir).filter((x) => x.endsWith(".js"))) {
    test(`${course}/solutions/${f}: passes its exercise`, async () => {
      const ex = loadExercise(path.join(root, course, "exercises", f));
      const r = await runChecks(ex, fs.readFileSync(path.join(sdir, f), "utf8"));
      assert.equal(r.passed, true, r.results.filter((x) => !x.pass).map((x) => `${x.name}: ${x.detail}`).join("; "));
    });
  }
}
