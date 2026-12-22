from typing import Optional
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from chatbot_engine import CashPulseChatbot

app = FastAPI(title="CashPulse AI Chatbot v2 — Standalone Demo")
bot = CashPulseChatbot()

class ChatReq(BaseModel):
    message: str
    user_name: Optional[str] = None

HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>CashPulse AI Chatbot v2 — Standalone Test UI</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background:#f8fafc; margin:0; display:flex; justify-content:center; align-items:center; min-height:100vh; }
  .box { width:min(96%, 600px); height:86vh; background:#fff; border:1px solid #e2e8f0; border-radius:18px; display:flex; flex-direction:column; box-shadow:0 12px 30px rgba(15,23,42,.1); overflow:hidden; }
  .hd { background:linear-gradient(135deg,#6366f1,#4f46e5); color:#fff; padding:14px 18px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .hd h2 { margin:0; font-size:15px; } .hd p { margin:2px 0 0; font-size:11px; opacity:.9; }
  .user-box { display:flex; align-items:center; gap:6px; background:rgba(255,255,255,.15); padding:5px 10px; border-radius:10px; font-size:11px; }
  .user-box input { width:115px; border:none; border-radius:6px; padding:4px 7px; font-size:11px; color:#0f172a; }
  .msgs { flex:1; padding:16px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:86%; padding:10px 14px; border-radius:12px; font-size:13px; white-space:pre-line; line-height:1.45; }
  .u { align-self:flex-end; background:#4f46e5; color:#fff; }
  .b { align-self:flex-start; background:#f1f5f9; color:#0f172a; }
  .meta { font-size:10px; color:#64748b; margin-top:5px; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; padding:8px 12px 0; }
  .chip { background:#eef2ff; color:#4338ca; border:1px solid #c7d2fe; border-radius:999px; padding:4px 10px; font-size:11px; cursor:pointer; }
  .chip:hover { background:#e0e7ff; }
  .bar { display:flex; gap:8px; padding:12px; border-top:1px solid #e2e8f0; }
  .bar input { flex:1; padding:10px 12px; border:1px solid #cbd5e1; border-radius:10px; font-size:13px; }
  .bar button { background:#4f46e5; color:#fff; border:none; padding:10px 16px; border-radius:10px; font-weight:700; cursor:pointer; }
</style>
</head>
<body>
<div class="box">
  <div class="hd">
    <div><h2>CashPulse AI Financial Assistant (v2)</h2><p>Dynamic User · Hire/Remove Staff · Cost Cuts · Bilingual</p></div>
    <div class="user-box"><span>Logged in as:</span><input id="uname" placeholder="Enter your name"></div>
  </div>
  <div id="msgs" class="msgs">
    <div class="msg b">Hello! I'm your CashPulse AI Assistant. Type your name at the top right (simulating login), or ask me anything in English or Roman Urdu!</div>
  </div>
  <div class="chips">
    <button class="chip" onclick="quickAsk('agr em employe rmove kroo to')">Remove Employee</button>
    <button class="chip" onclick="quickAsk('If I hire 1 developer at 120k?')">Hire Developer</button>
    <button class="chip" onclick="quickAsk('Mera cash runway kitna hai?')">Cash Runway</button>
    <button class="chip" onclick="quickAsk('PDF report kaise download karun?')">Download Report</button>
    <button class="chip" onclick="quickAsk('What if I cut expenses by 15%?')">Cut Costs 15%</button>
  </div>
  <form class="bar" onsubmit="sendMsg(event)">
    <input id="inp" placeholder="Ask in English or Roman Urdu..." required>
    <button type="submit">Send</button>
  </form>
</div>
<script>
function quickAsk(text) {
  document.getElementById('inp').value = text;
  document.querySelector('form.bar').requestSubmit();
}
async function sendMsg(e) {
  e.preventDefault();
  const inp = document.getElementById('inp');
  const txt = inp.value.trim(); if (!txt) return;
  const uname = document.getElementById('uname').value.trim();
  const msgs = document.getElementById('msgs');
  msgs.innerHTML += `<div class="msg u">${txt.replace(/</g,'&lt;')}</div>`;
  inp.value = '';
  const res = await fetch('/chat', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({message:txt, user_name: uname || null})
  });
  const data = await res.json();
  msgs.innerHTML += `<div class="msg b">${data.reply.replace(/</g,'&lt;').replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>')}<div class="meta">Intent: ${data.intent} (${(data.confidence*100).toFixed(1)}%) · ${data.language}</div></div>`;
  msgs.scrollTop = msgs.scrollHeight;
}
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_UI

@app.post("/chat")
def chat(req: ChatReq):
    return bot.respond(req.message, user_name=req.user_name)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("standalone_chat_server:app", host="0.0.0.0", port=8001, reload=True)
