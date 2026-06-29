// Static lint for web/app.js: guarantee every call to a bare
// identifier resolves to a top-level declaration in this file.
//
// Why this exists: an earlier edit silently deleted the ``toError``
// function while the file continued to reference it in three call
// sites. Node's ``node -c`` parses the file as valid syntax, and
// there is no browser-side test yet, so the missing identifier
// only surfaces at runtime — as ``ReferenceError: toError is not
// defined`` in the user's face when any API call returns non-2xx.
//
// This linter is deliberately a pure-Node script with no npm deps
// so the deploy script can run it unconditionally before uploading.
// It is intentionally NOT a full JS parser — it catches the one
// class of bug that has hit us (top-level-identifier-not-defined)
// and will happily miss subtler issues. The deploy script owns
// this check; future upgrades can swap in ESLint / TypeScript if
// the surface grows.

"use strict";

const fs = require("fs");
const path = require("path");

const target = process.argv[2] || "web/app.js";
const rawSrc = fs.readFileSync(target, "utf8");

// Strip comments and string literals before scanning — otherwise a
// comment like "body (left)" or a template literal with "(" inside
// looks like a call site of identifier "body" to the naive regex.
// We replace their content with spaces to preserve offsets (useful
// if we later want line-number reporting) but kill the tokens.
function stripNoise(text) {
  let out = "";
  let i = 0;
  const n = text.length;
  while (i < n) {
    const two = text.slice(i, i + 2);
    // Line comment: // … \n
    if (two === "//") {
      while (i < n && text[i] !== "\n") i++;
      continue;
    }
    // Block comment: /* … */
    if (two === "/*") {
      i += 2;
      while (i < n && text.slice(i, i + 2) !== "*/") i++;
      i += 2;
      continue;
    }
    const ch = text[i];
    // String literal: ', ", or `. Handle simple escapes; template
    // literals are treated as a single opaque string here — any
    // ${...} inside a template is walked character-by-character with
    // the same logic, nested by nothing more clever than tracking
    // the opening quote.
    if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n) {
        if (text[i] === "\\") { i += 2; continue; }
        if (text[i] === quote) { i++; break; }
        // For template literals, re-enter comment/string stripping
        // inside ${...}. We don't bother here because the only
        // template literals in app.js contain SVG / CSS strings,
        // not function calls.
        i++;
      }
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

const src = stripNoise(rawSrc);

// Built-in browser globals that are OK to call without a local decl.
const known = new Set([
  "fetch", "FormData", "URL", "URLSearchParams", "Image", "Event",
  "Promise", "Error", "TypeError", "Number", "String", "Boolean",
  "Array", "Object", "JSON", "RegExp",
  "setTimeout", "setInterval", "clearTimeout", "clearInterval",
  "requestAnimationFrame", "FileReader", "crypto", "performance",
  "console", "document", "window", "location",
  "parseInt", "parseFloat", "isNaN", "isFinite", "Math", "Date",
  "Map", "Set", "WeakMap", "WeakSet",
  "$",  // the local alias defined as (id) => document.getElementById(id)
  // Language control-flow keywords that the naive regex picks up
  // as identifiers-followed-by-paren. Filtered here rather than
  // in the regex so the set of "known callable tokens" stays the
  // single source of truth.
  "if", "for", "while", "switch", "catch", "return", "typeof",
  "new", "await", "yield", "in", "of", "do", "function",
]);

// Top-level function / arrow / var declarations.
const decls = new Set();

// function foo(...) or async function foo(...)  — hoisted declarations
for (const m of src.matchAll(/^\s*(?:async\s+)?function\s+(\w+)/gm)) {
  decls.add(m[1]);
}
// const/let/var foo = ...
for (const m of src.matchAll(/^\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)/gm)) {
  decls.add(m[1]);
}

// Parameter names + destructured bindings — treat as in-scope callables
// since we are not doing proper scope tracking. False negatives are
// acceptable; false positives (flagging a genuinely-declared parameter
// as undefined) would be annoying.
for (const m of src.matchAll(/\bfunction\s+\w*\s*\(([^)]*)\)/g)) {
  for (const p of m[1].split(",").map((s) => s.trim().split(/[=\s]/)[0]).filter(Boolean)) {
    known.add(p);
  }
}
for (const m of src.matchAll(/\(([^)]*)\)\s*=>/g)) {
  for (const p of m[1].split(",").map((s) => s.trim().split(/[=\s]/)[0]).filter(Boolean)) {
    known.add(p);
  }
}
for (const m of src.matchAll(/(?:const|let|var)\s+\{([^}]+)\}/g)) {
  for (const p of m[1].split(",").map((s) => s.trim().split(/[:=\s]/)[0]).filter(Boolean)) {
    known.add(p);
  }
}

// Call sites of the form ``ident(``, where ``ident`` is preceded by
// whitespace or the start of an expression (not ``.`` or a word char).
const missing = new Set();
const callRe = /(?:^|[^.\w$])([A-Za-z_$][\w$]*)\s*\(/g;
let m;
while ((m = callRe.exec(src)) !== null) {
  const id = m[1];
  if (decls.has(id) || known.has(id)) continue;
  missing.add(id);
}

if (missing.size) {
  console.error(
    `[lint:${path.basename(target)}] undefined call targets:`,
    [...missing].sort(),
  );
  process.exit(1);
}
console.log(
  `[lint:${path.basename(target)}] ok — every call resolves to a declaration or known global`,
);
