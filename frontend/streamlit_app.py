"""Streamlit UI: chat, live agent trace, approval inbox, memory explorer, metrics."""
import os
import time

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
TOKEN = os.environ.get("REVIEWER_TOKEN", "")
H = {"X-Reviewer-Token": TOKEN} if TOKEN else {}

st.set_page_config(page_title="Agent Orchestrator", page_icon="🤖", layout="wide")
client = httpx.Client(base_url=API, timeout=30)

CSS = """
<style>
html { font-size: 13.5px; }
.stApp { background: radial-gradient(1000px 520px at 80% -8%, #231d5c 0%, transparent 62%), radial-gradient(700px 400px at 0% 110%, #0f2a4a 0%, transparent 60%), #090c18; }
header[data-testid="stHeader"] { background: transparent; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 1rem !important; max-width: 1100px; }
[data-testid="stAppViewContainer"] > .main, [data-testid="stMain"] { padding-top:0; }
header[data-testid="stHeader"] { height:2.2rem; min-height:0; }
[data-testid="stSidebarHeader"] { padding:.6rem 1rem 0; height:auto; }
.ms { font-family:'Material Symbols Rounded'; font-weight:400; font-style:normal; line-height:1; vertical-align:middle; font-feature-settings:'liga'; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background:#0c1020; border-right:1px solid #1b2340; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top:.2rem; }
.brand { display:flex; align-items:center; gap:12px; padding-bottom:1.1rem; border-bottom:1px solid #1b2340; margin-bottom:.3rem; }
.brand .mark { width:34px; height:34px; border-radius:12px; display:grid; place-items:center; color:#fff; font-weight:700; font-size:.95rem;
  background:linear-gradient(135deg,#6366f1,#a855f7); box-shadow:0 8px 22px rgba(99,102,241,.45); }
.brand b { font-size:1.05rem; letter-spacing:-.01em; display:block; } .brand small { color:#7c86a6; font-size:.78rem; }
.sb-title { display:flex; justify-content:space-between; align-items:center; font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:#7c86a6; margin:.9rem 0 .4rem; font-weight:600; }
.sb-title .count { background:#1a2140; color:#aab3d3; border-radius:999px; padding:1px 8px; font-size:.7rem; letter-spacing:0; }
.avatar { width:32px; height:32px; border-radius:50%; display:grid; place-items:center; font-weight:700; font-size:.85rem; color:#fff; flex:none; }
.avatar.sm { width:30px; height:30px; font-size:.72rem; }
.cust { display:flex; align-items:center; gap:12px; padding:9px 12px; border:1px solid #232c4d; border-radius:14px; background:linear-gradient(180deg,#121936,#0f1530); }
.cust b { display:block; font-size:.95rem; } .cust span { color:#8a93b2; font-size:.8rem; }
.cust .dot { margin-left:auto; width:10px; height:10px; border-radius:50%; background:#34d399; box-shadow:0 0 10px #34d399; }

/* quick-switch cards */
section[data-testid="stSidebar"] [class*="st-key-demo_"] button { width:100%; justify-content:flex-start; text-align:left; align-items:flex-start;
  padding:8px 12px; min-height:0; border-radius:14px; background:#0f1530; border:1px solid #1d2646; }
section[data-testid="stSidebar"] [class*="st-key-demo_"] button p { text-align:left; line-height:1.45; margin:0; }
section[data-testid="stSidebar"] [class*="st-key-demo_"] button[kind="primary"] { background:linear-gradient(180deg,rgba(99,102,241,.22),rgba(99,102,241,.10));
  border:1.5px solid #6366f1; box-shadow:0 0 0 3px rgba(99,102,241,.18), 0 10px 26px rgba(79,70,229,.25); }
.st-key-new_conv button { background:linear-gradient(#0e1633,#0e1633) padding-box, linear-gradient(135deg,#06b6d4,#8b5cf6) border-box;
  border:1.5px solid transparent; border-radius:12px; height:40px; font-weight:600; color:#fff; }
.st-key-new_conv button:hover { box-shadow:0 0 22px rgba(139,92,246,.35); }
section[data-testid="stSidebar"] [data-testid="stCode"] { border:0; background:transparent; }
section[data-testid="stSidebar"] [data-testid="stCode"] pre { background:transparent; padding:0; }
.sb-foot { display:flex; align-items:center; gap:10px; padding-top:.9rem; margin-top:.4rem; border-top:1px solid #1b2340; font-size:.9rem; }

/* ---------- header ---------- */
.topbar { display:flex; justify-content:space-between; align-items:center; padding:.2rem 0 1.1rem; margin-bottom:.4rem; border-bottom:1px solid #1b2340; }
.topbar h1 { padding:0 !important; font-size:1.35rem; font-weight:700; letter-spacing:-.025em; margin:0; line-height:1.2; display:flex; align-items:center; gap:10px; }
.topbar h1 .ms { color:#a5b4fc; font-size:1.7rem; }
.topbar p { margin:.15rem 0 0 !important; color:#8a93b2; font-size:.9rem; }
.pill { display:inline-flex; align-items:center; gap:8px; padding:6px 15px; border-radius:999px; font-size:.82rem; font-weight:600; border:1px solid; text-transform:capitalize; }
.pill::before { content:""; width:8px; height:8px; border-radius:50%; background:currentColor; box-shadow:0 0 8px currentColor; }
.pill.idle { color:#34d399; border-color:#14532d; background:rgba(16,185,129,.1); }
.pill.running { color:#fbbf24; border-color:#713f12; background:rgba(245,158,11,.1); }
.pill.waiting_approval { color:#f472b6; border-color:#831843; background:rgba(236,72,153,.1); }

.stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid #1b2340; }
.stTabs [data-baseweb="tab"] { height:40px; padding:0 14px; color:#8a93b2; font-weight:500; }
.stTabs [aria-selected="true"] { color:#c7d2fe !important; }
.stTabs [data-baseweb="tab-highlight"] { background:linear-gradient(90deg,#6366f1,#8b5cf6); height:2px; }

/* ---------- chat ---------- */
.empty { text-align:center; padding:2.5rem 1rem 1rem; }
.empty h3 { margin:0; font-size:1.7rem; font-weight:700; letter-spacing:-.02em;
  background:linear-gradient(90deg,#60a5fa,#a78bfa 60%,#c084fc); -webkit-background-clip:text; background-clip:text; color:transparent; }
.empty h3 .ms { -webkit-text-fill-color:#7dd3fc; font-size:1.8rem; margin-right:8px; }
.empty p { color:#8a93b2; margin:.6rem 0 0; font-size:1.02rem; }
[class*="st-key-sug"] button { justify-content:flex-start; height:46px; border-radius:12px; background:#0f1530; border:1px solid #1f2850; padding:0 18px; }
[class*="st-key-sug"] button:hover { border-color:#6366f1; background:#141c3f; }
[data-testid="stChatMessage"] { background:#0f1530; border:1px solid #1b2340; border-radius:14px; padding:14px 18px; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background:#0f1530 !important; border-radius:18px; border-color:#222b4f; }
[data-testid="stChatInput"] { padding:4px 4px; box-shadow:0 10px 40px rgba(0,0,0,.35); }
[data-testid="stChatInput"] textarea { background:transparent !important; font-size:.98rem; }
[data-testid="stChatInputSubmitButton"] { background:linear-gradient(135deg,#6366f1,#8b5cf6) !important; border-radius:12px; color:#fff; width:44px; height:40px; }

/* ---------- shared ---------- */
[data-testid="stMetric"], div[data-testid="stVerticalBlockBorderWrapper"] { background:#0f1530; border:1px solid #1b2340; border-radius:14px; }
[data-testid="stMetric"] { padding:16px 18px; }
[data-testid="stMetricValue"] { font-weight:700; } [data-testid="stMetricLabel"] { color:#8a93b2; }
.stButton > button { border-radius:10px; border:1px solid #232b45; background:#121936; color:#dfe3f1; font-weight:500; transition:.15s; }
.stButton > button:hover { border-color:#6366f1; color:#fff; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, textarea { background:#0f1530 !important; border-color:#232b45 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def api(method: str, path: str, **kw):
    r = client.request(method, path, headers=H, **kw)
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text}")
        return None
    return r.json()


DEMO = {"alice": ("alice@example.com", "Large duplicate → needs approval", "orange", "Needs Approval", "#f59e0b"),
        "bob": ("bob@example.com", "Small duplicate → auto refund", "blue", "Auto Refund", "#3b82f6"),
        "carol": ("carol@example.com", "General support", "green", "Active Support", "#10b981")}
SUGGESTIONS = [("I was charged twice for my last order", ":material/credit_card:"),
               ("My app keeps crashing on login", ":material/bug_report:"),
               ("I want a refund for a duplicate charge", ":material/receipt_long:")]
AV = ["#6366f1", "#ec4899", "#14b8a6", "#f59e0b", "#3b82f6"]


def avatar(email, cls=""):
    n = email.split("@")[0] or "?"
    return f'<div class="avatar {cls}" style="background:{AV[sum(map(ord, n)) % len(AV)]}">{n[:2].upper()}</div>'


# ---------------------------------------------------------------- sidebar
if "email_in" not in st.session_state:
    st.session_state.email_in = "alice@example.com"


def pick(addr):
    st.session_state.email_in = addr


with st.sidebar:
    st.markdown('<div class="brand"><div class="mark">AO</div><div><b>Agent Orchestrator</b><small>Support Desk Console</small></div></div>', unsafe_allow_html=True)
    email = st.session_state.email_in
    st.markdown('<div class="sb-title">Customer</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="cust">{avatar(email)}<div><b>{email.split("@")[0].capitalize()}</b><span>{email}</span></div><div class="dot"></div></div>', unsafe_allow_html=True)
    with st.popover("Change customer", icon=":material/edit:", use_container_width=True):
        st.text_input("Customer email", key="email_in", placeholder="customer@example.com")
    email = st.session_state.email_in

    st.markdown(f'<div class="sb-title"><span>Quick switch</span><span class="count">{len(DEMO)}</span></div>', unsafe_allow_html=True)
    for name, (addr, hint, color, tag, _) in DEMO.items():
        st.button(f"**{name.capitalize()}** · {hint}  \n:{color}-badge[{tag}]", key=f"demo_{name}", icon=":material/group:", help=addr,
                  on_click=pick, args=(addr,), use_container_width=True, type="primary" if email == addr else "secondary")

    st.markdown('<div class="sb-title">Conversation</div>', unsafe_allow_html=True)
    new_conv = st.button("New Conversation", key="new_conv", icon=":material/add:", use_container_width=True)
    if new_conv or "thread" not in st.session_state or st.session_state.get("email") != email:
        st.session_state.update(thread=api("POST", "/threads", json={"email": email})["thread_id"], email=email, seen=0)
    tid = st.session_state.thread
    st.caption("Thread ID")
    st.code(tid[:8], language=None)
    st.markdown(f'<div class="sb-foot">{avatar(email, "sm")}<span>{email}</span></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- header
_status = (api("GET", f"/threads/{tid}") or {}).get("status", "idle")
_pending = len(api("GET", "/approvals", params={"status": "pending"}) or [])
st.markdown(f'<div class="topbar"><div><h1><span class="ms">support_agent</span>Support Console</h1><p>Chatting as {email} · supervisor routing with human-in-the-loop approvals</p></div>'
            f'<span class="pill {_status}">{_status.replace("_", " ")}</span></div>', unsafe_allow_html=True)

tab_chat, tab_trace, tab_inbox, tab_mem, tab_metrics = st.tabs(
    [":material/chat: Chat", ":material/account_tree: Agent trace",
     ":material/inbox: Approvals" + (f" :orange-badge[{_pending}]" if _pending else ""), ":material/psychology: Memory", ":material/monitoring: Metrics"])

# ------------------------------------------------------------------ chat
with tab_chat:
    data = api("GET", f"/threads/{tid}") or {"messages": [], "status": "idle"}
    if not data["messages"]:
        st.markdown('<div class="empty"><h3><span class="ms">smart_toy</span>How can we help today?</h3>'
                    '<p>Describe a problem below, or start with one of these common inquiries.</p></div>', unsafe_allow_html=True)
        sc = st.columns(len(SUGGESTIONS))
        for i, (sug, ico) in enumerate(SUGGESTIONS):
            if sc[i].button(sug, key=f"sug{i}", icon=ico, use_container_width=True):
                st.session_state.quick = sug
                st.rerun()
    for m in data["messages"]:
        with st.chat_message("user" if m["role"] == "user" else "assistant", avatar=":material/support_agent:" if m["role"] == "human" else (":material/person:" if m["role"] == "user" else ":material/smart_toy:")):
            st.write(("**Human agent:** " if m["role"] == "human" else "") + m["content"])
    if data["status"] == "waiting_approval":
        st.warning("⏸ Waiting for a human reviewer — open the Approval inbox tab.", icon="⏳")

    typed = st.chat_input("Describe your problem, paste an error, or ask an agent…", disabled=data["status"] in ("running", "waiting_approval"))
    if prompt := (typed or st.session_state.pop("quick", None)):
        api("POST", f"/threads/{tid}/messages", json={"content": prompt})
        with st.status("Agents working…", expanded=True) as status:
            after = 0
            for _ in range(240):
                for e in api("GET", f"/threads/{tid}/events", params={"after": after}) or []:
                    after = e["id"]
                    p = e["payload"]
                    if e["type"] == "supervisor":
                        st.write(f"🧭 supervisor → **{p['next']}** — {p['reason']}")
                    elif e["type"] == "agent_start":
                        st.write(f"🤖 {p['agent']} agent started")
                    elif e["type"] == "tool_call":
                        st.write(f"🔧 {p['agent']} called `{p['tool']}`")
                    elif e["type"] == "approval_requested":
                        st.write("⏸ approval requested")
                s = api("GET", f"/threads/{tid}", params={"include_trace": False})
                if s and s["status"] not in ("running",):
                    break
                time.sleep(0.5)
            status.update(label="Done", state="complete")
        st.rerun()

# ------------------------------------------------------------------ trace
with tab_trace:
    d = api("GET", f"/threads/{st.session_state.thread}")
    if d:
        c1, c2 = st.columns(2)
        c1.subheader("Agent runs")
        runs = pd.DataFrame(d["runs"])
        if not runs.empty:
            c1.dataframe(runs[["agent", "model", "tokens", "cost_usd", "latency_ms", "output"]], use_container_width=True)
        c2.subheader("Tool calls")
        for t in d["tool_calls"]:
            c2.markdown(f"**{t['agent']} → `{t['tool']}`** ({t['status']})")
            c2.json({"args": t["args"], "result": t["result"]}, expanded=False)
        st.subheader("Event timeline")
        st.dataframe(pd.DataFrame(api("GET", f"/threads/{st.session_state.thread}/events") or []), use_container_width=True)

# ------------------------------------------------------------------ inbox
with tab_inbox:
    reviewer = st.text_input("Reviewer name", "maya")
    st.button("Refresh", icon=":material/refresh:")
    pending = api("GET", "/approvals", params={"status": "pending"}) or []
    st.caption(f"{len(pending)} pending")
    for a in pending:
        with st.container(border=True):
            p = a["payload"]
            if a["kind"] == "refund_approval":
                st.markdown(f"**Refund approval #{a['id']}** — `{p['args'].get('charge_id')}` for **${p['args'].get('amount')}**")
                st.caption(f"Reason: {p['args'].get('reason')} · thread {a['thread_id'][:8]}")
                st.json(p["summary"], expanded=False)
                amt = st.number_input("Edit amount", value=float(p["args"].get("amount", 0)), key=f"amt{a['id']}")
                note = st.text_input("Note", key=f"note{a['id']}")
                c1, c2, c3 = st.columns(3)
                if c1.button("Approve", key=f"ap{a['id']}"):
                    api("POST", f"/approvals/{a['id']}/decision", json={"decision": "approve", "note": note, "reviewer": reviewer}); st.rerun()
                if c2.button("Edit & approve", key=f"ed{a['id']}"):
                    api("POST", f"/approvals/{a['id']}/decision", json={"decision": "edit", "edited_amount": amt, "note": note, "reviewer": reviewer}); st.rerun()
                if c3.button("Reject", key=f"rj{a['id']}"):
                    api("POST", f"/approvals/{a['id']}/decision", json={"decision": "reject", "note": note, "reviewer": reviewer}); st.rerun()
            else:
                st.markdown(f"**Escalation #{a['id']}** — {p['reason']}")
                st.caption(f"Customer said: “{p['last_user_message']}”")
                msg = st.text_area("Your reply to the customer", key=f"msg{a['id']}")
                if st.button("Send reply", key=f"rp{a['id']}") and msg:
                    api("POST", f"/approvals/{a['id']}/decision", json={"decision": "reply", "message": msg, "reviewer": reviewer}); st.rerun()
    with st.expander("History"):
        st.dataframe(pd.DataFrame(api("GET", "/approvals", params={"status": "all"}) or []).drop(columns=["payload"], errors="ignore"))

# ------------------------------------------------------------------ memory
with tab_mem:
    who = st.text_input("Customer", st.session_state.get("email", "alice@example.com"), key="memwho")
    mems = api("GET", f"/memory/{who}") or []
    st.dataframe(pd.DataFrame(mems), use_container_width=True) if mems else st.info("No memories yet.")

# ------------------------------------------------------------------ metrics
with tab_metrics:
    m = api("GET", "/metrics")
    if m:
        cols = st.columns(5)
        cols[0].metric("Threads", m["threads"])
        cols[1].metric("Escalation rate", f"{m['escalation_rate']:.0%}")
        cols[2].metric("Resolution rate", f"{m['resolution_rate']:.0%}")
        cols[3].metric("Avg step latency", f"{m['avg_latency_ms']:.0f} ms")
        cols[4].metric("LLM cost", f"${m['total_cost_usd']:.4f}")
        st.bar_chart(pd.Series(m["runs_by_agent"], name="runs"))
