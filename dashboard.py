"""
dashboard.py
────────────
Serves the benchmark results at http://localhost:5000

Run:
    python dashboard.py
"""

import json
from pathlib import Path
from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

RESULTS_FILE = "benchmark_results.json"

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>RAG Benchmark — Naive vs Optimised</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0F172A;color:#E2E8F0;padding:2rem;min-height:100vh}
h1{font-size:1.5rem;font-weight:600;color:#F1F5F9;margin-bottom:.2rem}
.sub{font-size:.82rem;color:#64748B;margin-bottom:2rem}
.free-badge{display:inline-block;background:#064E3B;color:#6EE7B7;font-size:.7rem;font-weight:600;padding:.2rem .7rem;border-radius:10px;margin-left:.6rem;vertical-align:middle}
.grid-4{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1rem}
.grid-3{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-bottom:1rem}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-bottom:1rem}
.card{background:#1E293B;border-radius:12px;padding:1.25rem;border:1px solid #334155}
.card-title{font-size:.68rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#64748B;margin-bottom:.75rem}
.stat-num{font-size:2rem;font-weight:700;line-height:1}
.stat-lbl{font-size:.74rem;color:#94A3B8;margin-top:.3rem}
.green{color:#34D399}.red{color:#F87171}.blue{color:#60A5FA}.amber{color:#FBBF24}
.chart-wrap{position:relative;height:200px}
.divider{border:none;border-top:1px solid #1E293B;margin:1.5rem 0}
.sec{font-size:.72rem;font-weight:600;letter-spacing:.07em;text-transform:uppercase;color:#64748B;margin:.5rem 0 .75rem}
.qcard{background:#1E293B;border-radius:12px;padding:1.1rem;border:1px solid #334155;margin-bottom:.75rem}
.qheader{display:flex;justify-content:space-between;align-items:flex-start;gap:.5rem;margin-bottom:.75rem}
.qtext{font-size:.9rem;font-weight:500;color:#F1F5F9;flex:1}
.qtag{font-size:.68rem;padding:.18rem .55rem;border-radius:10px;background:#1D4ED8;color:#BFDBFE;white-space:nowrap}
.agrid{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}
.abox{background:#0F172A;border-radius:8px;padding:.875rem;border:1px solid #334155}
.albl{font-size:.62rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:#64748B;margin-bottom:.4rem}
.atext{font-size:.78rem;color:#CBD5E1;line-height:1.6;max-height:110px;overflow-y:auto}
.chips{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.7rem}
.chip{background:#0F172A;border:1px solid #334155;border-radius:6px;padding:.2rem .55rem;font-size:.7rem}
.cl{color:#64748B}.cn{color:#F87171;font-weight:600}.co{color:#34D399;font-weight:600}
.imp{font-size:.68rem;padding:.1rem .45rem;border-radius:4px;margin-left:.35rem}
.good{background:#064E3B;color:#6EE7B7}.bad{background:#7F1D1D;color:#FCA5A5}
.badge-n{display:inline-block;font-size:.65rem;font-weight:600;padding:.15rem .5rem;border-radius:20px;background:#7F1D1D;color:#FCA5A5}
.badge-o{display:inline-block;font-size:.65rem;font-weight:600;padding:.15rem .5rem;border-radius:20px;background:#064E3B;color:#6EE7B7}
.stack-info{background:#1E293B;border-radius:8px;padding:.75rem 1rem;font-size:.78rem;color:#94A3B8;margin-bottom:1rem;border:1px solid #334155}
.stack-info span{color:#34D399;font-weight:500}
.no-data{color:#64748B;text-align:center;padding:4rem;font-size:.9rem}
</style>
</head>
<body>

<h1>RAG Benchmark Dashboard <span class="free-badge"></span></h1>
<div class="sub" id="ts">Loading...</div>

<div id="stack-info"></div>
<div id="app"><div class="no-data">Loading benchmark results...</div></div>

<script>
const avg = a => a.length ? a.reduce((x,y)=>x+y,0)/a.length : 0;
const pct = (n,o) => n > 0 ? ((o-n)/n*100).toFixed(1) : '0';

async function load(){
  const r = await fetch('/api/results');
  const d = await r.json();
  if(d.error){ document.getElementById('app').innerHTML='<div class="no-data">'+d.error+'<br><br>Run benchmark.py first.</div>'; return; }
  render(d);
}

function render(data){
  document.getElementById('ts').textContent =
    'Last run: '+(data.timestamp||'—')+' · '+data.results.length+' queries · LLM: '+(data.llm_model||'Groq');

  document.getElementById('stack-info').innerHTML = `
    <div class="stack-info">
      Stack: <span>Groq (${data.llm_model||'llama-3.3-70b'})</span> for LLM &nbsp;·&nbsp;
      <span>${data.embed_model||'nomic-embed-text'}</span> for embeddings (local) &nbsp;·&nbsp;
      <span>ChromaDB</span> vector store &nbsp;·&nbsp;
      <span>cross-encoder/ms-marco</span> reranker &nbsp;·&nbsp;
      Total cost: <span>$0.00</span>
    </div>`;

  const R = data.results;
  const nToks  = R.map(r=>r.naive.generate?.input_tokens||0);
  const oToks  = R.map(r=>r.optimised.generate?.input_tokens||0);
  const nLats  = R.map(r=>r.naive.total_latency||0);
  const oLats  = R.map(r=>r.optimised.total_latency||0);
  const nQuals = R.map(r=>r.naive.judge?.quality||0);
  const oQuals = R.map(r=>r.optimised.judge?.quality||0);
  const nRetrs = R.map(r=>r.naive.judge?.retrieval||0);
  const oRetrs = R.map(r=>r.optimised.judge?.retrieval||0);
  const nChnks = R.map(r=>r.naive.generate?.chunks_to_llm||0);
  const oChnks = R.map(r=>r.optimised.generate?.chunks_to_llm||0);

  const aNT=avg(nToks),aOT=avg(oToks);
  const aNL=avg(nLats),aOL=avg(oLats);
  const aNQ=avg(nQuals),aOQ=avg(oQuals);
  const aNR=avg(nRetrs),aOR=avg(oRetrs);

  const tokSav  = pct(aNT,aOT);
  const latSav  = pct(aNL,aOL);
  const qualGain= (aOQ-aNQ).toFixed(1);
  const retrGain= (aOR-aNR).toFixed(1);
  const labels  = R.map(r=>r.id);

  document.getElementById('app').innerHTML = `
    <div class="grid-4">
      <div class="card">
        <div class="card-title">Token reduction</div>
        <div class="stat-num green">${tokSav}%</div>
        <div class="stat-lbl">${Math.round(aNT).toLocaleString()} → ${Math.round(aOT).toLocaleString()} tokens avg</div>
      </div>
      <div class="card">
        <div class="card-title">Latency reduction</div>
        <div class="stat-num green">${latSav}%</div>
        <div class="stat-lbl">${aNL.toFixed(2)}s → ${aOL.toFixed(2)}s avg</div>
      </div>
      <div class="card">
        <div class="card-title">Answer quality gain</div>
        <div class="stat-num ${parseFloat(qualGain)>=0?'green':'red'}">${parseFloat(qualGain)>=0?'+':''}${qualGain}</div>
        <div class="stat-lbl">${aNQ.toFixed(1)} → ${aOQ.toFixed(1)} out of 10</div>
      </div>
      <div class="card">
        <div class="card-title">Retrieval accuracy gain</div>
        <div class="stat-num ${parseFloat(retrGain)>=0?'green':'red'}">${parseFloat(retrGain)>=0?'+':''}${retrGain}</div>
        <div class="stat-lbl">${aNR.toFixed(1)} → ${aOR.toFixed(1)} out of 10</div>
      </div>
    </div>

    <div class="grid-3">
      <div class="card">
        <div class="card-title">Input tokens per query</div>
        <div class="chart-wrap"><canvas id="tokChart"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Answer quality (1–10)</div>
        <div class="chart-wrap"><canvas id="qualChart"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Retrieval accuracy (1–10)</div>
        <div class="chart-wrap"><canvas id="retrChart"></canvas></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title">Latency per query (s)</div>
        <div class="chart-wrap"><canvas id="latChart"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Chunks sent to LLM</div>
        <div class="chart-wrap"><canvas id="chunkChart"></canvas></div>
      </div>
    </div>

    <div class="divider"></div>
    <div class="sec">Query-by-query breakdown</div>
    <div id="qcards"></div>
  `;

  const cOpts = {
    responsive:true, maintainAspectRatio:false,
    plugins:{
      legend:{display:true,labels:{color:'#94A3B8',font:{size:10},boxWidth:10}},
      tooltip:{callbacks:{label:c=>' '+c.raw}}
    },
    scales:{
      x:{ticks:{color:'#64748B',font:{size:10}},grid:{color:'rgba(51,65,85,0.5)'}},
      y:{ticks:{color:'#64748B',font:{size:10}},grid:{color:'rgba(51,65,85,0.5)'},beginAtZero:true}
    }
  };

  function bar(id, nd, od, fmt){
    new Chart(document.getElementById(id),{
      type:'bar',
      data:{labels,datasets:[
        {label:'Naive',    data:nd, backgroundColor:'rgba(248,113,113,0.8)', borderRadius:4},
        {label:'Optimised',data:od, backgroundColor:'rgba(52,211,153,0.8)',  borderRadius:4}
      ]},
      options:{...cOpts,plugins:{...cOpts.plugins,
        tooltip:{callbacks:{label:c=>` ${fmt?fmt(c.raw):c.raw}`}}}}
    });
  }

  bar('tokChart',  nToks, oToks);
  bar('qualChart', nQuals.map(v=>+v.toFixed(1)), oQuals.map(v=>+v.toFixed(1)));
  bar('retrChart', nRetrs.map(v=>+v.toFixed(1)), oRetrs.map(v=>+v.toFixed(1)));
  bar('latChart',  nLats.map(v=>+v.toFixed(2)),  oLats.map(v=>+v.toFixed(2)),  v=>v+'s');
  bar('chunkChart',nChnks, oChnks);

  // Query cards
  const qc = document.getElementById('qcards');
  R.forEach(r=>{
    const nT  = r.naive.generate?.input_tokens||0;
    const oT  = r.optimised.generate?.input_tokens||0;
    const nL  = r.naive.total_latency||0;
    const oL  = r.optimised.total_latency||0;
    const nQ  = r.naive.judge?.quality||0;
    const oQ  = r.optimised.judge?.quality||0;
    const nRt = r.naive.judge?.retrieval||0;
    const oRt = r.optimised.judge?.retrieval||0;
    const tP  = pct(nT,oT);
    const lP  = pct(nL,oL);

    qc.innerHTML += `
    <div class="qcard">
      <div class="qheader">
        <div class="qtext">${r.question}</div>
        <div class="qtag">${r.type||'general'}</div>
      </div>
      <div class="agrid">
        <div class="abox">
          <div class="albl"><span class="badge-n">Naive RAG</span></div>
          <div class="atext">${r.naive.answer||'—'}</div>
        </div>
        <div class="abox">
          <div class="albl"><span class="badge-o">Optimised RAG</span></div>
          <div class="atext">${r.optimised.answer||'—'}</div>
        </div>
      </div>
      <div class="chips">
        <div class="chip">
          <span class="cl">Tokens: </span>
          <span class="cn">${nT.toLocaleString()}</span> → <span class="co">${oT.toLocaleString()}</span>
          <span class="imp ${parseFloat(tP)<0?'good':'bad'}">${tP}%</span>
        </div>
        <div class="chip">
          <span class="cl">Latency: </span>
          <span class="cn">${nL.toFixed(2)}s</span> → <span class="co">${oL.toFixed(2)}s</span>
          <span class="imp ${parseFloat(lP)<0?'good':'bad'}">${lP}%</span>
        </div>
        <div class="chip">
          <span class="cl">Quality: </span>
          <span class="cn">${nQ}/10</span> → <span class="co">${oQ}/10</span>
        </div>
        <div class="chip">
          <span class="cl">Retrieval: </span>
          <span class="cn">${nRt}/10</span> → <span class="co">${oRt}/10</span>
        </div>
        <div class="chip" style="flex:1">
          <span class="cl">Judge: </span>
          <span style="color:#94A3B8;font-size:.68rem">${r.optimised.judge?.reason||''}</span>
        </div>
      </div>
    </div>`;
  });
}

load();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return HTML


@app.route("/api/results")
def results():
    if not Path(RESULTS_FILE).exists():
        return jsonify({"error": f"Run benchmark.py first to generate {RESULTS_FILE}"})
    with open(RESULTS_FILE) as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    print("\n  RAG Benchmark Dashboard")
    print("  ─────────────────────────────────────────")
    if not Path(RESULTS_FILE).exists():
        print(f"  [warn] {RESULTS_FILE} not found.")
        print("  Run benchmark.py first.")
    print("  Open → http://localhost:5000\n")
    app.run(debug=False, port=5000)
