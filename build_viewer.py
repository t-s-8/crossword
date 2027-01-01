"""Build viewer.html: a single self-contained page that draws the committed puzzles.

Usage: uv run python build_viewer.py
Reads puzzles/*.json and writes viewer.html next to this file.
No dependencies, no server, no build step. Opens from disk or from GitHub Pages.
"""

from __future__ import annotations

import json
from pathlib import Path

PUZZLE_DIR = Path("puzzles")
OUTPUT = Path("viewer.html")

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crossword Engine - puzzle viewer</title>
<style>
:root{--bg:#0e1116;--panel:#161b22;--line:#2a313c;--ink:#e6edf3;--dim:#8b949e;--good:#3fb950;--bad:#f85149;--skip:#6e7681;--accent:#58a6ff;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;}
header{padding:20px 24px 0;border-bottom:1px solid var(--line)}
h1{margin:0 0 4px;font-size:19px;font-weight:650;letter-spacing:-.01em}
.sub{color:var(--dim);font-size:13px;margin-bottom:14px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;padding-bottom:0}
.tab{background:none;border:1px solid var(--line);border-bottom:none;color:var(--dim);padding:8px 14px;border-radius:8px 8px 0 0;cursor:pointer;font:inherit;font-size:13px}
.tab:hover{color:var(--ink)}
.tab.on{background:var(--panel);color:var(--ink);border-color:var(--line)}
main{display:grid;grid-template-columns:auto minmax(380px,1fr) 290px;gap:26px;padding:24px;align-items:start}
@media(max-width:1240px){
 main{grid-template-columns:auto 1fr;grid-template-areas:"grid personas" "clues clues";gap:22px 26px}
 main>div:nth-child(1){grid-area:grid}
 main>div:nth-child(2){grid-area:clues}
 main>div:nth-child(3){grid-area:personas}
 .grid{grid-template-columns:repeat(9,42px);grid-auto-rows:42px}
 .personas-row{display:flex;flex-direction:column;gap:10px}
 .persona{margin-bottom:0}
}
@media(max-width:820px){
 main{grid-template-columns:1fr;grid-template-areas:"grid" "personas" "clues"}
 .cols{grid-template-columns:1fr}
}
.grid{display:grid;grid-template-columns:repeat(9,42px);grid-auto-rows:42px;gap:2px;background:var(--line);padding:2px;border-radius:6px;justify-self:start}
.cell{position:relative;background:#f6f8fa;color:#0d1117;font-weight:700;font-size:18px;display:flex;align-items:center;justify-content:center;border-radius:2px}
.cell.block{background:#0d1117}
.cell .num{position:absolute;top:1px;left:3px;font-size:9px;font-weight:600;color:#57606a;line-height:1}
.cell.solved{background:#d7f5dd}
.cell.miss{background:#ffdcd8}
.cell .mk{position:absolute;bottom:1px;right:3px;font-size:9px;line-height:1}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--dim);margin:0 0 10px;font-weight:600}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}
ul{list-style:none;margin:0;padding:0}
li{display:flex;gap:9px;padding:5px 0;border-bottom:1px solid rgba(42,49,60,.55);font-size:13.5px}
li:last-child{border-bottom:none}
.n{color:var(--accent);font-variant-numeric:tabular-nums;min-width:22px;font-weight:600}
.q{flex:1}
.a{color:var(--good);font-weight:700;letter-spacing:.04em;display:none}
body.reveal .a{display:inline}
.topic{font-size:10px;color:var(--dim);border:1px solid var(--line);border-radius:9px;padding:1px 6px;align-self:flex-start;margin-top:3px;white-space:nowrap}
.persona{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:12px 14px;margin-bottom:10px}
.persona .top{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:7px}
.persona .name{font-weight:650;font-size:13.5px}
.persona .score{font-variant-numeric:tabular-nums;font-weight:700}
.persona .meta{font-size:11px;color:var(--dim);margin-bottom:8px}
.pips{display:flex;gap:3px;flex-wrap:wrap}
.pip{width:22px;height:20px;border-radius:4px;font-size:10px;display:flex;align-items:center;justify-content:center;font-weight:700;background:#21262d;color:var(--dim)}
.pip.solved{background:rgba(63,185,80,.18);color:var(--good)}
.pip.wrong{background:rgba(248,81,73,.18);color:var(--bad)}
.pip.no_answer{background:rgba(110,118,129,.18);color:var(--skip)}
.bar{display:flex;gap:10px;align-items:center;margin-bottom:16px;flex-wrap:wrap}
button.act{background:var(--panel);border:1px solid var(--line);color:var(--ink);padding:7px 13px;border-radius:7px;cursor:pointer;font:inherit;font-size:13px}
button.act:hover{border-color:var(--accent)}
.legend{font-size:11.5px;color:var(--dim);margin:-4px 0 12px}.legend b{font-weight:600}.legend .pip{display:inline-flex;margin:0 3px;vertical-align:middle}
.src{font-size:11px;color:var(--dim);margin-top:3px}
.src a{color:var(--dim);text-decoration:none;border-bottom:1px dotted var(--line)}
footer{padding:8px 24px 28px;color:var(--dim);font-size:12px;border-top:1px solid var(--line);margin-top:8px}
</style>
</head>
<body>
<header>
  <h1>Crossword Engine</h1>
  <div class="sub">A creator agent builds a 9x9 crossword from one day of news; three personas play it. Click a date, reveal the answers when you want them.</div>
  <div class="tabs" id="tabs"></div>
</header>
<main>
  <div>
    <div class="bar"><button class="act" id="reveal">Reveal answers</button></div>
    <div class="grid" id="grid"></div>
  </div>
  <div>
    <div class="cols">
      <div><h2>Across</h2><ul id="across"></ul></div>
      <div><h2>Down</h2><ul id="down"></ul></div>
    </div>
  </div>
  <div><h2>Personas</h2><div class="legend">Per word: <span class="pip solved">ok</span> solved, <span class="pip wrong">no</span> wrong, <span class="pip no_answer">-</span> declined</div><div id="personas" class="personas-row"></div></div>
</main>
<footer id="foot"></footer>
<script>
const PUZZLES = __DATA__;
let idx = PUZZLES.length - 1;
let revealed = false;
const el = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function render(){
  const p = PUZZLES[idx];
  document.querySelectorAll('.tab').forEach((t,i)=>t.classList.toggle('on', i===idx));

  const starts = {};
  p.words.forEach(w => { starts[(w.row-1)+','+(w.col-1)] = (starts[(w.row-1)+','+(w.col-1)]||'') || w.id.replace(/[AD]$/,''); });
  const numAt = {};
  p.words.forEach(w => { const k=(w.row-1)+','+(w.col-1); numAt[k] = Math.min(numAt[k]||99, parseInt(w.id,10)); });

  const best = {};
  (p.plays||[]).forEach(pl => (pl.outcomes||[]).forEach(o => {
    best[o.word] = best[o.word] || [];
    best[o.word].push(o.result);
  }));

  const g = el('grid'); g.innerHTML = '';
  p.grid.forEach((row,r) => row.split('').forEach((ch,c) => {
    const d = document.createElement('div');
    d.className = 'cell' + (ch === '#' ? ' block' : '');
    if (ch !== '#'){
      if (numAt[r+','+c] !== undefined){ const s=document.createElement('span'); s.className='num'; s.textContent=numAt[r+','+c]; d.appendChild(s); }
      const t=document.createElement('span'); t.className='letter'; t.textContent = revealed ? ch : ''; d.appendChild(t);
      const res = best[Object.keys(best).find(k=>k===(p.words.find(w=>w.row-1===r&&w.col-1===c&&w.direction==='across')||{}).id)] || [];
    }
    g.appendChild(d);
  }));

  const list = (dir, node) => {
    node.innerHTML = '';
    p.words.filter(w=>w.direction===dir).sort((a,b)=>parseInt(a.id)-parseInt(b.id)).forEach(w=>{
      const li=document.createElement('li');
      li.innerHTML = '<span class="n">'+esc(w.id)+'</span><span class="q">'+esc(w.clue)+' <span class="a">'+esc(w.answer)+'</span>'
        + '<div class="src">'+esc((w.source&&w.source.title)||'')+'</div></span><span class="topic">'+esc(w.topic)+'</span>';
      node.appendChild(li);
    });
  };
  list('across', el('across')); list('down', el('down'));

  const pn = el('personas'); pn.innerHTML='';
  (p.plays||[]).forEach(pl=>{
    const d=document.createElement('div'); d.className='persona';
    const pips=(pl.outcomes||[]).map(o=>'<span class="pip '+o.result+'" title="'+esc(o.word)+' '+o.result+'">'+esc(o.word)+'</span>').join('');
    d.innerHTML = '<div class="top"><span class="name">'+esc(pl.persona)+'</span><span class="score">'+pl.words_solved+'/8</span></div>'
      + '<div class="meta">'+esc(pl.provider||'')+' / '+esc(pl.model||'')+(pl.gave_up?' · gave up':'')+'</div>'
      + '<div class="pips">'+pips+'</div>';
    pn.appendChild(d);
  });
  el('foot').textContent = 'News date ' + p.news_date + ' · ' + (p.plays||[]).length + ' plays · generated by build_viewer.py';
}

PUZZLES.forEach((p,i)=>{
  const b=document.createElement('button');
  b.className='tab'; b.textContent=p.news_date;
  b.onclick=()=>{ idx=i; revealed=false; document.body.classList.remove('reveal'); el('reveal').textContent='Reveal answers'; render(); };
  el('tabs').appendChild(b);
});
el('reveal').onclick = () => {
  revealed = !revealed;
  document.body.classList.toggle('reveal', revealed);
  el('reveal').textContent = revealed ? 'Hide answers' : 'Reveal answers';
  render();
};
render();
</script>
</body>
</html>
"""


def main() -> int:
    files = sorted(PUZZLE_DIR.glob("*.json"))
    if not files:
        raise SystemExit("no puzzles found in puzzles/")
    data = []
    for f in files:
        p = json.loads(f.read_text(encoding="utf-8"))
        data.append({
            "news_date": p.get("news_date") or f.stem,
            "grid": p["grid"],
            "words": [
                {
                    "id": w["id"], "direction": w["direction"], "row": w["row"], "col": w["col"],
                    "answer": w["answer"], "clue": w["clue"], "topic": w.get("topic", ""),
                    "source": {"title": (w.get("source") or {}).get("title", ""),
                               "url": (w.get("source") or {}).get("url", "")},
                }
                for w in p["words"]
            ],
            "plays": [
                {
                    "persona": pl.get("persona", ""), "provider": pl.get("provider", ""),
                    "model": pl.get("model", ""), "gave_up": pl.get("gave_up", False),
                    "words_solved": pl.get("words_solved", 0),
                    "outcomes": pl.get("outcomes", []),
                }
                for pl in p.get("plays", [])
            ],
        })
    OUTPUT.write_text(PAGE.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    print(f"Wrote {OUTPUT} with {len(data)} puzzles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
