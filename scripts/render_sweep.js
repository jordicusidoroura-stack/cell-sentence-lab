// Run a page's own draw function over every control combination, with a DOM
// stub, and report any coordinate that is not a finite number or that leaves
// the canvas. A curve that renders as nothing, or off the edge, is the failure
// this catches: the kind one screenshot misses and a reader finds.
//
//   node scripts/render_sweep.js web/<page>.html '<json of control values>'
const fs = require('fs');
const file = process.argv[2];
const combos = JSON.parse(process.argv[3]);   // {id: [values...]}
const page = fs.readFileSync(file, 'utf8');
const cut = page.indexOf('// L\u2019envoltant s\u00f3n') >= 0
  ? page.indexOf('// L\u2019envoltant s\u00f3n') : page.indexOf('for (const id of');
const model = page.slice(page.indexOf('const FEASIBLE = ['), cut);

const ids = Object.keys(combos);
const vals = {};
for (const id of ids) vals[id] = combos[id][0];
const nodes = {};
function node(id){ if(!nodes[id]) nodes[id] = {id, textContent:'', innerHTML:'',
  get value(){ return vals[id]; }, addEventListener(){} }; return nodes[id]; }
let sink = '';
global.document = { getElementById: node,
  querySelector: () => ({ set innerHTML(v){ sink = v; }, get innerHTML(){ return sink; } }),
  querySelectorAll: () => [] };
eval(model);

const svgIds = [...page.matchAll(/<svg id="([^"]+)"[^>]*viewBox="0 0 (\d+) (\d+)"/g)]
  .map(m => ({id: m[1], w: +m[2], h: +m[3]}));

function* product(i, acc){
  if (i === ids.length){ yield Object.assign({}, acc); return; }
  for (const v of combos[ids[i]]){ acc[ids[i]] = v; yield* product(i+1, acc); }
}

let n = 0, coords = 0, bad = [];
for (const combo of product(0, {})){
  Object.assign(vals, combo);
  dibuixa();
  // El panell de tandes es dibuixa amb retard a la pagina; aqui es crida
  // directament, perque una escombrada que no el dibuixa no el comprova.
  if (typeof dibuixaTandes === 'function') dibuixaTandes();
  n++;
  for (const {id, w, h} of svgIds){
    const svg = nodes[id] && nodes[id].innerHTML;
    if (!svg || svg.length < 200){ bad.push([JSON.stringify(combo), id, 'empty']); continue; }
    if (/NaN|Infinity|undefined/.test(svg)) bad.push([JSON.stringify(combo), id, 'NaN/undefined']);
    const check = (a, b, what) => {
      coords++;
      if (!isFinite(a) || !isFinite(b)) bad.push([JSON.stringify(combo), id, 'not finite ' + what]);
      else if (a < -5 || a > w+5 || b < -5 || b > h+5)
        bad.push([JSON.stringify(combo), id, 'outside ' + what]);
    };
    for (const m of svg.matchAll(/points="([^"]+)"/g))
      for (const pt of m[1].trim().split(/\s+/)){
        const [a, b] = pt.split(',').map(Number);
        check(a, b, pt);
      }
    // Lines and circles too: a panel drawn with those alone would otherwise go
    // unchecked, which is how a sweep comes back clean without looking.
    for (const m of svg.matchAll(/<line [^>]*x1="([-\d.]+)"[^>]*y1="([-\d.]+)"[^>]*x2="([-\d.]+)"[^>]*y2="([-\d.]+)"/g)){
      check(+m[1], +m[2], `line start ${m[1]},${m[2]}`);
      check(+m[3], +m[4], `line end ${m[3]},${m[4]}`);
    }
    for (const m of svg.matchAll(/<circle [^>]*cx="([-\d.]+)"[^>]*cy="([-\d.]+)"/g))
      check(+m[1], +m[2], `circle ${m[1]},${m[2]}`);
  }
}
console.log(`${file}`);
console.log(`  combinations: ${n}`);
console.log(`  coordinates checked: ${coords}`);
console.log(`  problems: ${bad.length}`);
bad.slice(0, 10).forEach(r => console.log('    ', r.join(' ')));
process.exit(bad.length ? 1 : 0);
