import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from graph.memory import get_chat_history_store

st.set_page_config(page_title="Chat History", page_icon="📜", layout="wide")
st.title("📜 NovaMart — Chat History")
st.caption("All past customer conversations")

store = get_chat_history_store()
sessions = store.get_all_sessions()

INTENT_COLORS = {
    "ORDER_QUERY": "🟦", "RETURN_REFUND": "🟨",
    "PRODUCT_FAQ": "🟩", "COMPLAINT": "🟥",
    "ESCALATION": "🟥", "GENERAL_CHAT": "⬜",
}

if not sessions:
    st.info("No conversations yet. Chat in the main app first!")
else:
    st.markdown(f"### {len(sessions)} total conversation(s)")
    st.divider()
    for session in sessions:
        session_id = session["session_id"]
        started_at = session["started_at"]
        msg_count  = session["message_count"]
        last_intent = session.get("last_intent") or "GENERAL_CHAT"
        icon = INTENT_COLORS.get(last_intent, "⬜")
        with st.expander(f"{icon} Session `{session_id}` — {started_at} — {msg_count} messages"):
            messages = store.get_session_messages(session_id)
            for msg in messages:
                role    = msg["role"]
                content = msg["content"]
                intent  = msg.get("intent")
                lat     = msg.get("latency_ms")
                if role == "user":
                    st.markdown(
                        f'<div style="background:#EBF5FB;border-left:4px solid #2E86C1;'
                        f'padding:8px 12px;border-radius:4px;margin:4px 0;">'
                        f'<b>👤 Customer:</b> {content}</div>',
                        unsafe_allow_html=True)
                else:
                    extra = ""
                    if intent:
                        extra += f" | {INTENT_COLORS.get(intent,'⬜')} {intent}"
                    if lat:
                        extra += f" | ⏱ {lat/1000:.1f}s"
                    st.markdown(
                        f'<div style="background:#EAFAF1;border-left:4px solid #1E8449;'
                        f'padding:8px 12px;border-radius:4px;margin:4px 0;">'
                        f'<b>🤖 Nova:</b> {content[:400]}{"..." if len(content)>400 else ""}'
                        f'<br><small style="color:#888;">{extra}</small></div>',
                        unsafe_allow_html=True)
        st.markdown("")

st.divider()
if st.button("🗑️ Clear All History"):
    import sqlite3
    from dotenv import load_dotenv
    load_dotenv()
    db_path = os.getenv("MEMORY_DB_PATH", "./data/memory.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chat_messages")
    st.success("Cleared!")
    st.rerun()