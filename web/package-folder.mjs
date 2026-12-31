// file:// cannot fetch sibling ES modules or Wasm. Package the same build for
// local use, both alongside folder.html and as a portable single file.
import {readFileSync, writeFileSync} from 'node:fs';
const file = path => new URL(path, import.meta.url);
const glue = readFileSync(file('pkg/slimdeer_wasm.js'), 'utf8');
const wasm = readFileSync(file('pkg/slimdeer_wasm_bg.wasm')).toString('base64');
const code = `window.localEngine = ${JSON.stringify({glue, wasm})};`;
writeFileSync(file('pkg/folder-engine.js'), code);
const html = readFileSync(file('folder.html'), 'utf8');
writeFileSync(file('pkg/folder.html'), html.replace('/* portable engine */',
  () => code.replaceAll('<', '\\u003c')));
