import os
import sqlite3
import streamlit as st
import time
import tempfile
from pathlib import Path
from html import escape
from dotenv import load_dotenv
from utils.audio_preprocessor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
from utils.history_store import (
    get_saved_meeting,
    list_saved_meetings,
    save_meeting,
    update_saved_meeting,
)

load_dotenv()

SUPPORTED_MEDIA_TYPES = [
    "aac", "flac", "m4a", "mkv", "mov", "mp3", "mp4", "ogg", "wav", "webm"
]
MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024
PIPELINE_STEPS = [
    ("audio", "Audio Preprocessing"),
    ("transcript", "Transcription"),
    ("title", "Title & Topic Generation"),
    ("summary", "Summarisation"),
    ("extract", "Key Insights Extraction"),
    ("rag", "RAG Search Index"),
]

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-glow: #9f67ff;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --text-muted: #7070a0;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background: var(--bg) !important;
}

/* Animated grid background */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── Headings ── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

/* ── Hero Title ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}

.card:hover {
    border-color: var(--accent);
}

.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
}

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    font-size: 0.875rem;
    line-height: 1.7;
    color: var(--text);
}

/* ── Accent Badge ── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple { background: rgba(124,58,237,0.2); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.3); }
.badge-cyan   { background: rgba(6,182,212,0.15); color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.3); }
.badge-green  { background: rgba(16,185,129,0.15); color: var(--success);    border: 1px solid rgba(16,185,129,0.3); }

/* ── Input & Buttons ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
    text-transform: uppercase !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}

/* Secondary button */
.stButton > button[kind="secondary"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
}

/* ── Progress / Status ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    background: var(--surface-2);
    border-radius: 8px;
    margin: 0.4rem 0;
    border: 1px solid var(--border);
    font-size: 0.8rem;
}

.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active   { background: var(--accent-glow); box-shadow: 0 0 8px var(--accent-glow); animation: pulse 1.5s infinite; }
.dot-done     { background: var(--success); }
.dot-pending  { background: var(--border); }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}

/* ── Chat ── */
.chat-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    max-height: 420px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-msg {
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.chat-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.chat-bubble {
    display: inline-block;
    padding: 0.6rem 1rem;
    border-radius: 10px;
    font-size: 0.85rem;
    line-height: 1.6;
    max-width: 90%;
}

.user-label  { color: var(--accent-glow); }
.bot-label   { color: var(--accent-2); }

.user-bubble { background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.25); align-self: flex-end; }
.bot-bubble  { background: rgba(6,182,212,0.1);  border: 1px solid rgba(6,182,212,0.2);   align-self: flex-start; }

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    font-size: 0.82rem;
    line-height: 1.8;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Stale Streamlit elements ── */
.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
label { color: var(--text-muted) !important; font-size: 0.8rem !important; }

/* scrollbar */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --canvas: #FAF8F5;
  --paper: #FFFFFF;
  --line: #EBE6DC;
  --ink: #1F2328;
  --muted: #5C6166;
  --accent: #6B78E5;
  --accent-soft: #F0F1FF;
  --cream: #FFF6E5;
  --green: #10B981;
}

html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"] {
  background: var(--canvas) !important;
  color: var(--ink) !important;
  font-family: 'Inter', sans-serif !important;
}
.stApp::before { display: none !important; }
[data-testid="stHeader"] { background:transparent !important; }
[data-testid="stDeployButton"] { display:none !important; }
[data-testid="stSidebarCollapseButton"] { visibility:visible !important; opacity:1 !important; }
[data-testid="stSidebarCollapseButton"] button[aria-label="Collapse sidebar"],
button[aria-label="Expand sidebar"] {
  width:auto !important;
  min-width:126px !important;
  height:36px !important;
  padding:0 .7rem !important;
  display:inline-flex !important;
  align-items:center !important;
  justify-content:center !important;
  gap:.45rem !important;
  visibility:visible !important;
  opacity:1 !important;
  border:1px solid #DCD4C7 !important;
  border-radius:10px !important;
  background:#fff !important;
  color:var(--ink) !important;
  box-shadow:0 3px 12px rgba(63,49,28,.08) !important;
  font:600 .78rem 'Inter',sans-serif !important;
  white-space:nowrap !important;
  transition:background 200ms ease-out,border-color 200ms ease-out,box-shadow 200ms ease-out !important;
}
[data-testid="stSidebarCollapseButton"] button[aria-label="Collapse sidebar"]::after {
  content:"Hide sidebar";
}
button[aria-label="Expand sidebar"]::after {
  content:"Show sidebar";
}
[data-testid="stSidebarCollapseButton"] button[aria-label="Collapse sidebar"]:hover,
button[aria-label="Expand sidebar"]:hover {
  background:#F7F7FF !important;
  border-color:#C9CFFB !important;
  box-shadow:0 4px 12px rgba(107,120,229,.12) !important;
}
[data-testid="stSidebar"] {
  background: #fff !important;
  border-right: 1px solid var(--line) !important;
}
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stSidebar"] > div:first-child { padding: 1.25rem 1rem; }
.block-container { max-width: 1680px; padding: 1.5rem 1.5rem 3rem; }
h1, h2, h3, h4, p, label { color: var(--ink) !important; font-family: 'Inter', sans-serif !important; }
[data-testid="stMarkdownContainer"] p { color: var(--muted); }

.brand-lockup { display:flex; gap:.75rem; align-items:center; margin:.3rem 0 1.2rem; }
.brand-icon {
  width:40px;height:40px;border-radius:13px;background:var(--accent-soft);color:var(--accent);
  display:grid;place-items:center;font-weight:700;font-size:1.05rem;
}
.brand-name { font-weight:700;font-size:1.05rem;letter-spacing:-.03em; }
.brand-subtitle { color:var(--muted);font-size:.77rem;margin-top:.12rem; }
.section-eyebrow { color:var(--muted);font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase; }
.breadcrumb { color:var(--muted);font-size:.8rem;margin:.15rem 0 .45rem; }
.breadcrumb span { color:#AAA49A;padding:0 .35rem; }
.workspace-title { font-size:1.55rem;font-weight:700;letter-spacing:-.04em;margin:.2rem 0 1rem; }
.panel {
  background:var(--paper);border:1px solid var(--line);border-radius:16px;
  padding:1.2rem 1.25rem;box-shadow:0 6px 22px rgba(63,49,28,.035);
  transition:transform 200ms ease-out,box-shadow 200ms ease-out,border-color 200ms ease-out;
}
.panel:hover { border-color:#DCD4C7;box-shadow:0 10px 28px rgba(63,49,28,.06); }
.panel-heading { font-size:1rem;font-weight:700;letter-spacing:-.02em;margin:0 0 .2rem; }
.panel-caption { color:var(--muted);font-size:.82rem;margin:0 0 .9rem; }
.video-placeholder {
  min-height:270px;border:1px dashed #D9D3C9;border-radius:14px;background:#F7F5F1;
  display:flex;align-items:center;justify-content:center;text-align:center;padding:2rem;color:var(--muted);
}
.play-icon {
  display:grid;place-items:center;width:44px;height:44px;margin:0 auto .8rem;
  border-radius:50%;background:#fff;color:var(--accent);box-shadow:0 3px 12px rgba(63,49,28,.08);
}
.chapter-row { display:flex;align-items:center;gap:.45rem;flex-wrap:wrap;margin-top:.85rem; }
.chapter-note { color:var(--muted);font-size:.7rem; }
.warm-callout {
  background:var(--cream);border:1px solid #F3E8CD;border-radius:12px;padding:.85rem 1rem;
  color:#6B5A37;font-size:.86rem;margin-top:1rem;
}
.ready-badge {
  display:inline-flex;align-items:center;gap:.4rem;border-radius:999px;padding:.35rem .65rem;
  background:#E8F7F0;color:#087A52;font-size:.72rem;font-weight:600;white-space:nowrap;
}
.ready-badge.waiting { background:#F3F1ED;color:#6F716F; }
.ready-dot { width:7px;height:7px;border-radius:50%;background:var(--green); }
.assistant-heading { display:flex;align-items:center;justify-content:space-between;margin-bottom:1.2rem; }
.assistant-heading h3 { margin:0 0 .45rem;font-size:1.08rem; }
.assistant-avatar {
  display:grid;place-items:center;width:36px;height:36px;border-radius:12px;
  color:var(--accent);background:var(--accent-soft);font-size:1.2rem;
}
.chat-empty {
  min-height:170px;display:grid;place-items:center;text-align:center;padding:1.5rem;
  border:1px dashed var(--line);border-radius:13px;background:#FBFAF8;
  color:var(--muted);font-size:.82rem;line-height:1.55;
}
.chapter-pill {
  display:inline-block;padding:.35rem .7rem;border-radius:999px;margin:.2rem .25rem .2rem 0;
  font-size:.75rem;font-weight:600;border:1px solid transparent;
}
.chapter-cream { background:#FEF3C7;color:#806114;border-color:#F5E6AE; }
.chapter-lavender { background:#EDE9FE;color:#5B4BA3;border-color:#DDD5FB; }
.chapter-blue { background:#E0F2FE;color:#286282;border-color:#CBE8F8; }
.pipeline-step { display:flex;gap:.7rem;align-items:center;padding:.5rem .15rem; }
.step-circle {
  width:27px;height:27px;flex:0 0 27px;border-radius:50%;display:grid;place-items:center;
  border:1px solid var(--line);background:#FAF8F5;color:#8A8D90;font-size:.72rem;font-weight:700;
}
.step-circle.active { background:var(--accent-soft);border-color:#D9DCFF;color:var(--accent);animation:softPulse 1.5s ease-in-out infinite; }
.step-circle.done { background:#E8F7F0;border-color:#BDEBD8;color:#087A52;animation:checkIn 220ms ease-out; }
.step-label { font-size:.79rem;font-weight:600;line-height:1.25; }
.step-state { color:var(--muted);font-size:.68rem;margin-top:.12rem; }
.chat-bubble {
  padding:.7rem .85rem;border-radius:14px;margin:.25rem 0 .75rem;max-width:95%;
  font-size:.85rem;line-height:1.55;animation:slideIn 220ms ease-out;
}
.chat-bubble.user { background:var(--accent-soft);color:#343F9A;margin-left:auto;border-bottom-right-radius:5px; }
.chat-bubble.assistant { background:#F5F3EF;border:1px solid var(--line);color:var(--ink);border-bottom-left-radius:5px; }
.chat-meta { color:var(--muted);font-size:.68rem;margin:.1rem 0 .25rem; }
.suggestion-chip button {
  background:#F7F5F1 !important;border:1px solid var(--line) !important;border-radius:999px !important;
  color:#41464C !important;font-size:.72rem !important;padding:.32rem .55rem !important;
  white-space:normal !important;min-height:2.5rem !important;
}
.suggestion-chip button:hover { background:var(--accent-soft) !important;border-color:#D9DCFF !important;color:#454FB0 !important; }
.stButton > button, .stDownloadButton > button {
  background:#fff !important;color:var(--ink) !important;border:1px solid var(--line) !important;
  border-radius:10px !important;font-family:'Inter',sans-serif !important;font-weight:600 !important;
  letter-spacing:0 !important;text-transform:none !important;box-shadow:none !important;
  padding:.55rem .65rem !important;transition:all 200ms ease-out !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:#C9CFFB !important;background:#F7F7FF !important;transform:translateY(-1px) !important;
}
.stButton > button[kind="primary"] {
  background:var(--accent) !important;color:#fff !important;border-color:var(--accent) !important;
}
.stButton > button[kind="primary"]:hover { background:#5967D7 !important; }
.stButton > button[kind="secondary"] {
  background:#fff !important;color:var(--ink) !important;border-color:var(--line) !important;
}
.stButton > button:disabled, .stDownloadButton > button:disabled {
  background:#F7F5F1 !important;color:#8A8D90 !important;border-color:var(--line) !important;
  opacity:1 !important;cursor:not-allowed !important;
}
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background:#fff !important;color:var(--ink) !important;border:1px solid var(--line) !important;
  border-radius:10px !important;font-family:'Inter',sans-serif !important;
}
.stTextInput > div > div > input,
.stSelectbox > div > div {
  background:#fff !important;color:var(--ink) !important;border:1px solid var(--line) !important;
  border-radius:10px !important;font-family:'Inter',sans-serif !important;
}
.stTextInput > div > div > input:focus {
  outline:none !important;border-color:#B8BFF5 !important;
  box-shadow:0 0 0 2px rgba(107,120,229,.12) !important;
}
input::placeholder, textarea::placeholder { color:#9A968F !important;opacity:1 !important; }
label { color:var(--muted) !important;font-family:'Inter',sans-serif !important; }
[data-testid="stSidebar"] * { color:var(--ink) !important; }
[data-testid="stMarkdownContainer"] p { color:var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] {
  background:#FBFAF8 !important;border:1px dashed #D8D1C6 !important;border-radius:13px !important;
}
[data-testid="stFileUploaderDropzone"] * { color:var(--muted) !important; }
[data-testid="stFileUploader"] button {
  background:#fff !important;color:var(--ink) !important;border:1px solid var(--line) !important;
  border-radius:9px !important;
}
[data-testid="stFileUploader"] button:hover { background:#F7F7FF !important; }
[data-testid="stVerticalBlockBorderWrapper"] {
  background:#fff !important;border-color:var(--line) !important;border-radius:16px !important;
}
[role="tablist"] { gap:1.3rem;border-bottom:1px solid var(--line) !important; }
[role="tab"] {
  background:transparent !important;color:var(--muted) !important;padding:.65rem .1rem !important;
  border-color:transparent transparent var(--line) !important;
  transition:color 200ms ease-out,border-color 200ms ease-out !important;
}
[role="tab"][aria-selected="true"] {
  color:var(--accent) !important;border-color:transparent transparent var(--accent) !important;
}
[role="tab"]::after { background:var(--line) !important; }
[role="tab"][aria-selected="true"]::after { background:var(--accent) !important; }
[role="tab"] .react-aria-SelectionIndicator { background:var(--accent) !important; }
[data-testid="stVerticalBlock"] { border-color:var(--line) !important;border-radius:16px !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  background:var(--cream) !important;border-color:#F3E8CD !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) * {
  color:#6B5A37 !important;
}
.stProgress > div > div > div { background:var(--accent) !important; }
.stSpinner > div { border-top-color:var(--accent) !important; }
hr { border-color:var(--line) !important; }
[data-testid="stChatMessage"] {
  background:#FBFAF8;border:1px solid var(--line);border-radius:14px;padding:.7rem;
}
::-webkit-scrollbar { width:6px;height:6px; }
::-webkit-scrollbar-track { background:var(--canvas); }
::-webkit-scrollbar-thumb { background:#DCD6CC;border-radius:8px; }
.empty-copy { color:var(--muted);font-size:.84rem;line-height:1.6; }
.fade-in { animation:slideIn 240ms ease-out; }
@keyframes softPulse { 0%,100% { box-shadow:0 0 0 0 rgba(107,120,229,.13); } 50% { box-shadow:0 0 0 5px rgba(107,120,229,.05); } }
@keyframes checkIn { from { transform:scale(.75);opacity:.5; } to { transform:scale(1);opacity:1; } }
@keyframes slideIn { from { opacity:0;transform:translateY(6px); } to { opacity:1;transform:translateY(0); } }
@media (max-width: 900px) { .block-container { padding:1rem .7rem 2rem; } .workspace-title { font-size:1.3rem; } }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* ═════════ Polish layer (additive, loads last so it wins) ═════════ */

/* Text selection + smooth scrolling */
::selection { background: rgba(107,120,229,.22); color: var(--ink); }
html { scroll-behavior: smooth; }

/* Sidebar: softer shadow, tighter rhythm */
[data-testid="stSidebar"] {
  box-shadow: 4px 0 24px rgba(63,49,28,.04) !important;
}
.brand-icon {
  background: linear-gradient(135deg, #F0F1FF 0%, #E3E6FF 100%) !important;
  box-shadow: 0 4px 12px rgba(107,120,229,.18);
  letter-spacing: -.02em;
}
.section-eyebrow { margin-bottom: .35rem; }

/* Primary button: subtle gradient + lift */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button {
  background: linear-gradient(135deg, #7A86EC 0%, #6B78E5 55%, #5F6CDB 100%) !important;
  color: #fff !important;
  border: 1px solid #6370DE !important;
  box-shadow: 0 6px 16px rgba(107,120,229,.28) !important;
  border-radius: 11px !important;
  font-weight: 600 !important;
  transition: transform 200ms ease-out, box-shadow 200ms ease-out, filter 200ms ease-out !important;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 10px 22px rgba(107,120,229,.36) !important;
  filter: brightness(1.04);
}
.stButton > button:active,
.stFormSubmitButton > button:active { transform: translateY(0) scale(.99) !important; }
.stButton > button[kind="primary"]:disabled,
.stFormSubmitButton > button:disabled {
  background: #F3F1ED !important;
  color: #9A9DA0 !important;
  border-color: var(--line) !important;
  box-shadow: none !important;
  filter: none;
}
.stButton > button[kind="primary"] *,
.stFormSubmitButton > button * { color: #fff !important; }
.stButton > button[kind="primary"]:disabled *,
.stFormSubmitButton > button:disabled * { color: #9A9DA0 !important; }

/* Secondary / suggestion buttons */
.stButton > button[kind="secondary"] {
  text-align: left !important;
  justify-content: flex-start !important;
  border-radius: 11px !important;
  color: #41464C !important;
}
.stButton > button[kind="secondary"]:hover {
  box-shadow: 0 4px 12px rgba(107,120,229,.10) !important;
}

/* Keyboard focus rings (accessibility) */
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
[role="tab"]:focus-visible {
  outline: 2px solid #B8BFF5 !important;
  outline-offset: 2px !important;
}

/* Inputs */
.stTextInput input, .stTextArea textarea { transition: border-color 200ms ease-out, box-shadow 200ms ease-out !important; }
.stTextInput input:hover, .stTextArea textarea:hover { border-color: #D6CFC2 !important; }
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: #B8BFF5 !important;
  box-shadow: 0 0 0 3px rgba(107,120,229,.14) !important;
  outline: none !important;
}

/* Bordered containers (cards) */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] h3),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] h4) {
  box-shadow: 0 6px 22px rgba(63,49,28,.04) !important;
  transition: box-shadow 200ms ease-out, border-color 200ms ease-out;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] h3):hover,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] h4):hover {
  border-color: #DCD4C7 !important;
  box-shadow: 0 10px 28px rgba(63,49,28,.065) !important;
}
[data-testid="stVerticalBlockBorderWrapper"] h4,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] h4) h4 {
  font-size: 1rem !important;
  font-weight: 700 !important;
  letter-spacing: -.02em !important;
  margin-bottom: .4rem !important;
}

/* Video / audio / media */
[data-testid="stVideo"] video, [data-testid="stVideo"] iframe, video, iframe {
  border-radius: 14px !important;
}
audio { width: 100%; border-radius: 12px; }
.video-placeholder { transition: background 200ms ease-out, border-color 200ms ease-out; }
.video-placeholder:hover { background: #F4F2EC; border-color: #C9CFFB; }
.play-icon { box-shadow: 0 6px 18px rgba(107,120,229,.18); color: var(--accent); }

/* Chapter pills */
.chapter-pill { transition: transform 160ms ease-out, box-shadow 160ms ease-out; cursor: default; }
.chapter-pill:hover { transform: translateY(-1px); box-shadow: 0 4px 10px rgba(63,49,28,.08); }

/* Tabs */
[role="tablist"] { gap: 1.5rem !important; }
[role="tab"] { font-weight: 600 !important; font-size: .86rem !important; }
[role="tab"]:hover { color: var(--ink) !important; }
[role="tab"][aria-selected="true"]:hover { color: var(--accent) !important; }

/* Tip callout */
.tip-callout {
  background: linear-gradient(135deg, #FFF8E8 0%, #FFF3DC 100%);
  border: 1px solid #F3E8CD;
  border-left: 3px solid #E9B949;
  border-radius: 12px;
  padding: .85rem 1rem;
  margin-top: 1rem;
  color: #6B5A37;
  font-size: .84rem;
  line-height: 1.55;
}
.tip-callout strong { color: #5A4A28; }

/* Alerts / info boxes */
[data-testid="stAlertContainer"] { border-radius: 12px !important; }

/* Summary markdown readability */
[data-testid="stMarkdownContainer"] { line-height: 1.65; }
[data-testid="stMarkdownContainer"] ul, [data-testid="stMarkdownContainer"] ol { padding-left: 1.2rem; }
[data-testid="stMarkdownContainer"] li { color: var(--muted); margin-bottom: .25rem; }
[data-testid="stMarkdownContainer"] strong { color: var(--ink); }
[data-testid="stMarkdownContainer"] code {
  background: #F3F1ED; color: #4A4F8F; border-radius: 6px; padding: .1rem .35rem; font-size: .82em;
}

/* Expander (transcript) */
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  background: #FBFAF8 !important;
  overflow: hidden;
}
[data-testid="stExpander"] summary:hover { background: #F7F5F1 !important; }
[data-testid="stExpander"] summary p { color: var(--ink) !important; font-weight: 600; }
.transcript-text {
  color:#000 !important;font-size:.84rem;line-height:1.7;
  white-space:pre-wrap;word-break:break-word;opacity:1 !important;
}
.transcript-text * { color:#000 !important;opacity:1 !important; }

/* Chat */
[data-testid="stChatMessage"] {
  box-shadow: 0 2px 8px rgba(63,49,28,.03);
  animation: slideIn 220ms ease-out;
  margin-bottom: .5rem;
}
.chat-empty {
  background: linear-gradient(180deg, #FBFAF8 0%, #F7F5F1 100%) !important;
  border-radius: 14px !important;
}
.ready-badge { box-shadow: 0 1px 2px rgba(8,122,82,.08); }
.ready-dot { box-shadow: 0 0 0 3px rgba(16,185,129,.18); }
.assistant-avatar { box-shadow: 0 4px 12px rgba(107,120,229,.15); }

/* Chat form: remove the default form box so the input sits cleanly */
[data-testid="stForm"] {
  border: none !important;
  padding: 0 !important;
  background: transparent !important;
}

/* Pipeline steps */
.pipeline-step { border-radius: 10px; padding: .45rem .35rem; transition: background 200ms ease-out; }
.pipeline-step:hover { background: #F7F5F1; }
.step-circle.done { box-shadow: 0 2px 6px rgba(16,185,129,.18); }

/* Download button matches other buttons */
.stDownloadButton > button { border-radius: 11px !important; }

/* File uploader hover */
[data-testid="stFileUploaderDropzone"] { transition: border-color 200ms ease-out, background 200ms ease-out; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: #B8BFF5 !important; background: #F7F7FF !important; }

/* Breadcrumb + title */
.breadcrumb { font-weight: 500; }
.breadcrumb span { color: #C4BEB3; }

@media (max-width: 1100px) {
  [role="tablist"] { gap: 1rem !important; }
}

/* Respect reduced-motion preferences */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
}
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
    "session_title": "New meeting",
    "notes": "",
    "chat_input": "",
    "seek_to": 0,
    "history_selection": "",
    "history_notice": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Helpers ────────────────────────────────────────────────────────────────────


def render_step_bar(label: str, key: str, index: int) -> str:
    state = st.session_state.pipeline_steps.get(key, "pending")
    marker = "✓" if state == "done" else str(index + 1)
    state_label = {"active": "In progress", "done": "Complete"}.get(state, "Waiting")
    return f"""
    <div class="pipeline-step">
      <div class="step-circle {state}">{marker}</div>
      <div>
        <div class="step-label">{escape(label)}</div>
        <div class="step-state">{state_label}</div>
      </div>
    </div>"""


def set_chat_prompt(prompt: str) -> None:
    st.session_state.chat_input = prompt


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    if st.session_state.history_notice:
        st.success(st.session_state.history_notice)
        st.session_state.history_notice = ""

    st.markdown("""
    <div class="brand-lockup">
      <div class="brand-icon">VB</div>
      <div><div class="brand-name">VideoBuddy</div>
      <div class="brand-subtitle">AI Video Assistant</div></div>
    </div>
    <div class="section-eyebrow">New meeting</div>
    """, unsafe_allow_html=True)
    source_url = st.text_input(
        "YouTube URL", placeholder="https://www.youtube.com/watch?v=..."
    )
    uploaded_file = st.file_uploader(
        "Or upload an audio/video file",
        type=SUPPORTED_MEDIA_TYPES,
    )

    language = st.selectbox("Language", ["english", "hinglish"], index=0)

    run_btn = st.button(
        "Analyze Video & Meet Your Assistant",
        type="primary",
        use_container_width=True,
    )

    st.markdown('<div class="section-eyebrow" style="margin-top:1.2rem">Pipeline status</div>',
                unsafe_allow_html=True)
    pipeline_slots = {}
    for index, (key, label) in enumerate(PIPELINE_STEPS):
        pipeline_slots[key] = st.empty()
        pipeline_slots[key].markdown(
            render_step_bar(label, key, index), unsafe_allow_html=True
        )

    st.markdown('<div class="section-eyebrow" style="margin-top:1.2rem">History</div>',
                unsafe_allow_html=True)
    st.caption("Saved analyses stay on this device, including their transcripts.")
    try:
        history_entries = list_saved_meetings()
    except (OSError, sqlite3.Error) as error:
        st.error(f"Could not read local history: {error}")
    else:
        if history_entries:
            history_by_id = {
                str(entry["id"]): entry for entry in history_entries
            }

            def format_history_choice(choice: str) -> str:
                if not choice:
                    return "Select a saved meeting"
                entry = history_by_id[choice]
                title = str(entry["title"])
                if len(title) > 42:
                    title = f"{title[:39]}..."
                saved_at = str(entry["saved_at"])[:16].replace("T", " ")
                return f"{title} · {saved_at} UTC"

            selected_history = st.selectbox(
                "Saved meetings",
                options=["", *history_by_id],
                format_func=format_history_choice,
                key="history_selection",
                label_visibility="collapsed",
            )
            open_history = st.button(
                "Open saved meeting",
                use_container_width=True,
                disabled=not selected_history,
            )
            if open_history:
                try:
                    saved = get_saved_meeting(int(selected_history))
                except (OSError, sqlite3.Error) as error:
                    st.error(f"Could not open this saved meeting: {error}")
                else:
                    if saved is None:
                        st.error("This saved meeting is no longer available.")
                    else:
                        saved_id = int(saved["id"])
                        st.session_state.result = {
                            "title": str(saved["title"]),
                            "source_url": None,
                            "uploaded_media": None,
                            "media_kind": None,
                            "transcript": str(saved["transcript"]),
                            "summary": str(saved["summary"]),
                            "action_items": str(saved["action_items"]),
                            "key_decisions": str(saved["key_decisions"]),
                            "open_questions": str(saved["open_questions"]),
                            "rag_chain": None,
                            "history_id": saved_id,
                            "from_history": True,
                        }
                        st.session_state.session_title = str(saved["title"])
                        st.session_state.notes = str(saved["notes"])
                        st.session_state.chat_history = []
                        st.session_state.seek_to = 0
                        st.session_state.pipeline_done = True
                        st.session_state.pipeline_steps = {
                            key: ("pending" if key == "rag" else "done")
                            for key, _ in PIPELINE_STEPS
                        }
                        st.session_state.history_notice = "Opened saved meeting."
                        st.rerun()
        else:
            st.caption("No saved meetings yet.")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    has_url = bool(source_url.strip())
    has_upload = uploaded_file is not None
    if has_url and has_upload:
        st.error("Choose either a YouTube URL or an uploaded file, not both.")
    elif not has_url and not has_upload:
        st.error("Enter a YouTube URL or upload an audio/video file.")
    elif has_url and not source_url.strip().lower().startswith("https://"):
        st.error("YouTube URLs must use HTTPS.")
    elif not os.getenv("GROQ_API_KEY"):
        st.error(
            "GROQ_API_KEY is missing. Add your key to the project-root .env file "
            "and restart the app."
        )
    elif language == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        st.error(
            "SARVAM_API_KEY is missing. Add your key to the project-root .env file "
            "and restart the app."
        )
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}
        st.session_state.notes = ""
        st.session_state.seek_to = 0

        progress_placeholder = st.empty()

        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state
            index = next(
                i for i, (step_key, _) in enumerate(PIPELINE_STEPS)
                if step_key == key
            )
            label = PIPELINE_STEPS[index][1]
            pipeline_slots[key].markdown(
                render_step_bar(label, key, index), unsafe_allow_html=True
            )

        for index, (key, label) in enumerate(PIPELINE_STEPS):
            pipeline_slots[key].markdown(
                render_step_bar(label, key, index), unsafe_allow_html=True
            )

        upload_temp_dir = None
        try:
            media_bytes = None
            media_kind = None
            if uploaded_file is not None:
                suffix = Path(uploaded_file.name).suffix.lower()
                if suffix not in {
                    f".{media_type}" for media_type in SUPPORTED_MEDIA_TYPES
                }:
                    raise ValueError("Unsupported audio/video file type.")
                if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:
                    raise ValueError("Uploaded files must be 200 MB or smaller.")

                upload_temp_dir = tempfile.TemporaryDirectory(
                    prefix="video-assistant-upload-"
                )
                input_path = Path(upload_temp_dir.name) / f"upload{suffix}"
                media_bytes = uploaded_file.getvalue()
                media_kind = (
                    "audio"
                    if suffix in {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav"}
                    else "video"
                )
                input_path.write_bytes(media_bytes)
                source = str(input_path)
            else:
                source = source_url.strip()

            with progress_placeholder.container():
                st.info("⚙️ Pipeline running — see sidebar for live status…")

            update_step("audio", "active")
            chunks = process_input(source)
            update_step("audio", "done")

            update_step("transcript", "active")
            transcript = transcribe_all(chunks, language)
            update_step("transcript", "done")

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items = extract_action_items(transcript)
            decisions = extract_key_decisions(transcript)
            questions = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "source_url": source_url.strip() if uploaded_file is None else None,
                "uploaded_media": uploaded_file,
                "media_kind": media_kind,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
                "history_id": None,
                "from_history": False,
            }
            st.session_state.session_title = title
            st.session_state.pipeline_done = True
            progress_placeholder.success("✅ Analysis complete!")
            time.sleep(0.5)
            progress_placeholder.empty()
            st.rerun()

        except Exception as e:
            for key, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(key) == "active":
                    update_step(key, "pending")
            progress_placeholder.error(f"❌ Error: {e}")
        finally:
            if upload_temp_dir is not None:
                upload_temp_dir.cleanup()

# ── Three-column workspace ───────────────────────────────────────────────────────
r = st.session_state.result
summary_text = str(r["summary"]) if r else ""
export_notes = ""
if r:
    export_notes = (
        f"# {st.session_state.session_title}\n\n"
        f"## Summary\n{summary_text}\n\n"
        f"## Action items\n{r['action_items']}\n\n"
        f"## Key decisions\n{r['key_decisions']}\n\n"
        f"## Open questions\n{r['open_questions']}\n\n"
        f"## My notes\n{st.session_state.notes}\n"
    )

center_col, assistant_col = st.columns([1.75, 1], gap="large")

with center_col:
    st.markdown(
        '<div class="breadcrumb">Meetings <span>›</span> Technical Deep Dives</div>',
        unsafe_allow_html=True,
    )
    st.text_input(
        "Session title",
        key="session_title",
        label_visibility="collapsed",
        placeholder="Name this meeting",
    )
    share_col, export_col, history_col, deploy_col = st.columns(
        [1, 1.25, 1.35, 1], gap="small"
    )
    with share_col:
        share_clicked = st.button(
            "Share", use_container_width=True, disabled=not r
        )
    with export_col:
        st.download_button(
            "Export Notes",
            data=export_notes,
            file_name="video-notes.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=not r,
        )
    with history_col:
        history_label = (
            "Save changes" if r and r.get("history_id") else "Save to History"
        )
        save_history = st.button(
            history_label,
            use_container_width=True,
            disabled=not r,
            help="Saves this analysis and transcript locally on this device.",
        )
    with deploy_col:
        st.button(
            "Deploy",
            use_container_width=True,
            disabled=True,
            help="Deployment is not configured in this local app.",
        )
    if share_clicked:
        st.info("Sharing is not configured yet; this meeting remains local.")
    if save_history and r:
        record = {
            "title": st.session_state.session_title.strip() or "Untitled meeting",
            "summary": str(r["summary"]),
            "action_items": str(r["action_items"]),
            "key_decisions": str(r["key_decisions"]),
            "open_questions": str(r["open_questions"]),
            "transcript": str(r["transcript"]),
            "notes": st.session_state.notes,
        }
        try:
            if r.get("history_id"):
                updated = update_saved_meeting(int(r["history_id"]), record)
                if not updated:
                    st.error("This saved meeting is no longer available to update.")
                else:
                    st.session_state.history_notice = "Saved changes to local history."
                    st.rerun()
            else:
                r["history_id"] = save_meeting(record)
                st.session_state.history_notice = "Saved meeting to local history."
                st.rerun()
        except (OSError, sqlite3.Error) as error:
            st.error(f"Could not save this meeting to local history: {error}")

    with st.container(border=True):
        st.markdown("#### Meeting video")
        if r and r.get("source_url"):
            st.video(r["source_url"], start_time=st.session_state.seek_to)
        elif r and r.get("uploaded_media") and r.get("media_kind") == "video":
            st.video(r["uploaded_media"], start_time=st.session_state.seek_to)
        elif r and r.get("uploaded_media"):
            st.audio(r["uploaded_media"])
        elif r and r.get("from_history"):
            st.info("History saves analysis and transcript text, not the original media.")
        else:
            st.markdown(
                '<div class="video-placeholder"><div class="play-icon">▶</div>'
                '<div><strong>Your meeting preview</strong><br>'
                '<span>Upload or link a meeting to see it here.</span></div></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="chapter-row"><span class="chapter-pill chapter-cream">Boot</span>'
            '<span class="chapter-pill chapter-lavender">Scheduling</span>'
            '<span class="chapter-pill chapter-blue">Kernel</span>'
            '<span class="chapter-note">Example markers · timestamp navigation not available yet</span></div>',
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("#### Smart Summary & Takeaways")
        summary_tab, chapters_tab, action_tab, notes_tab = st.tabs(
            ["AI Summary", "Chapters", "Action Items", "Notes"]
        )
        with summary_tab:
            if r:
                st.markdown(summary_text)
                st.markdown(
                    '<div class="tip-callout"><strong>Quick tip</strong><br>'
                    'Use the assistant to clarify decisions, owners, or details from '
                    'the transcript.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Analyze a meeting to see its summary and takeaways here.")
        with chapters_tab:
            st.info(
                "Timestamped chapters are not generated by the current analysis "
                "pipeline, so no chapter times or seek links are shown."
            )
        with action_tab:
            if r:
                st.markdown("**Action items**")
                st.markdown(str(r["action_items"]))
                st.markdown("**Key decisions**")
                st.markdown(str(r["key_decisions"]))
                st.markdown("**Open questions**")
                st.markdown(str(r["open_questions"]))
            else:
                st.info("Action items and decisions will appear after analysis.")
        with notes_tab:
            st.text_area("Private meeting notes", key="notes", height=180)
            if r:
                with st.expander("View full transcript"):
                    st.markdown(
                        f'<div class="transcript-text">{escape(str(r["transcript"]))}</div>',
                        unsafe_allow_html=True,
                    )

with assistant_col:
    with st.container(border=True):
        chat_ready = bool(r and r.get("rag_chain"))
        if chat_ready:
            ready_label = "Indexed & Ready"
        elif r:
            ready_label = "Saved for review"
        else:
            ready_label = "Waiting for a meeting"
        ready_class = "ready" if chat_ready else "waiting"
        ready_dot = '<span class="ready-dot"></span>' if chat_ready else ""
        st.markdown(
            f'<div class="assistant-heading"><div><h3>AI Assistant</h3>'
            f'<span class="ready-badge {ready_class}">'
            f'{ready_dot}{ready_label}'
            '</span></div>'
            '<div class="assistant-avatar">✦</div></div>',
            unsafe_allow_html=True,
        )
        if r and not chat_ready:
            st.info(
                "This saved analysis is available to review, but its chat index "
                "is not stored in history."
            )

        if st.session_state.chat_history:
            for index, message in enumerate(st.session_state.chat_history):
                with st.chat_message(message["role"]):
                    st.markdown(str(message["content"]))
                    for marker_index, marker in enumerate(message.get("timestamps", [])):
                        if st.button(
                            f"Watch segment → [{marker['label']}]",
                            key=f"timestamp_{index}_{marker_index}",
                        ):
                            st.session_state.seek_to = int(marker["seconds"])
                            st.rerun()
        else:
            st.markdown(
                '<div class="chat-empty">Ask about decisions, key ideas, or '
                'anything mentioned in the meeting.</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-eyebrow">Suggested questions</div>',
                    unsafe_allow_html=True)
        suggestions = [
            "Summarize action items",
            "Generate key timestamps",
            "Explain OS boot sequence",
        ]
        for index, question in enumerate(suggestions):
            st.button(
                question,
                key=f"suggestion_{index}",
                use_container_width=True,
                disabled=not chat_ready,
                on_click=set_chat_prompt,
                args=(question,),
            )

        with st.form("assistant_chat_form", clear_on_submit=True):
            user_input = st.text_input(
                "Ask your meeting",
                key="chat_input",
                placeholder="Ask a question...",
                label_visibility="collapsed",
                disabled=not chat_ready,
            )
            send_btn = st.form_submit_button(
                "Send",
                type="primary",
                use_container_width=True,
                disabled=not chat_ready,
            )

        if send_btn and user_input.strip() and chat_ready:
            question = user_input.strip()
            st.session_state.chat_history.append(
                {"role": "user", "content": question}
            )
            try:
                with st.spinner("Thinking..."):
                    answer = ask_question(r["rag_chain"], question)
            except Exception as error:
                st.error(f"Could not get an answer: {error}")
            else:
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )
                st.rerun()

        if st.session_state.chat_history and st.button(
            "Clear conversation", use_container_width=True
        ):
            st.session_state.chat_history = []
            st.rerun()
