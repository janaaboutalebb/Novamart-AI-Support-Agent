"""
graph/memory.py
===============
Memory system for the LangGraph agent.

SHORT-TERM MEMORY: LangGraph's built-in MemorySaver (in-memory checkpointing).
  - Maintains the full conversation history within a session via thread_id.
  - Standard LangGraph pattern: compile(checkpointer=memory) and pass
    config={"configurable": {"thread_id": session_id}} to each invoke.
  - WHY: The add_messages reducer in SupportState automatically accumulates
    messages, so MemorySaver checkpoints this accumulation between turns.

LONG-TERM MEMORY: SQLite-backed customer profile store.
  - Persists customer preferences, past order IDs, unresolved issues, and
    complaint history across sessions.
  - WHY SQLite: Zero config, file-based, native Python, queryable by customer_id.
    Alternative would be Redis but adds infrastructure.
  - On session start, the customer's profile is loaded into SupportState.
  - On session end, the CustomerMemoryStore.update() method extracts and saves
    new facts from the conversation.
"""

import os
import json
import sqlite3
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langgraph.checkpoint.memory import MemorySaver
from loguru import logger

MEMORY_DB_PATH = os.getenv("MEMORY_DB_PATH", "./data/memory.db")


# ── Short-term memory (LangGraph built-in) ────────────────────────────────────
def get_short_term_memory() -> MemorySaver:
    """
    Returns a MemorySaver instance for LangGraph graph checkpointing.
    Maintains full conversation context within a session (thread_id).
    """
    return MemorySaver()


# ── Long-term memory (SQLite) ─────────────────────────────────────────────────
class CustomerMemoryStore:
    """
    Persistent store for customer profiles, past orders, preferences, and complaints.

    Schema:
      customers(customer_id, customer_name, email, preferences_json, created_at, updated_at)
      order_history(customer_id, order_id, order_date, status, total, recorded_at)
      complaints(customer_id, complaint_text, session_id, resolved, created_at)
    """

    def __init__(self, db_path: str = MEMORY_DB_PATH):
        self.db_path = db_path
        self._init_db()
        logger.info(f"CustomerMemoryStore initialized at {db_path}")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id      TEXT PRIMARY KEY,
                    customer_name    TEXT,
                    email            TEXT,
                    preferences_json TEXT DEFAULT '{}',
                    created_at       TEXT DEFAULT (datetime('now')),
                    updated_at       TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS order_history (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id  TEXT NOT NULL,
                    order_id     TEXT NOT NULL,
                    order_date   TEXT,
                    status       TEXT,
                    total        REAL,
                    recorded_at  TEXT DEFAULT (datetime('now')),
                    UNIQUE(customer_id, order_id)
                );

                CREATE TABLE IF NOT EXISTS complaints (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id    TEXT NOT NULL,
                    complaint_text TEXT,
                    session_id     TEXT,
                    resolved       INTEGER DEFAULT 0,
                    created_at     TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS unresolved_issues (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id  TEXT NOT NULL,
                    issue_text   TEXT,
                    session_id   TEXT,
                    created_at   TEXT DEFAULT (datetime('now'))
                );
            """)

    # ── Read operations ───────────────────────────────────────────────────────

    def get_customer_profile(self, customer_id: str) -> Optional[Dict[str, Any]]:
        """Load a customer's full profile including order history and complaints."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
            ).fetchone()

            if not row:
                return None

            orders = conn.execute(
                "SELECT order_id, order_date, status, total FROM order_history "
                "WHERE customer_id = ? ORDER BY order_date DESC LIMIT 10",
                (customer_id,),
            ).fetchall()

            complaints = conn.execute(
                "SELECT complaint_text, resolved, created_at FROM complaints "
                "WHERE customer_id = ? ORDER BY created_at DESC LIMIT 5",
                (customer_id,),
            ).fetchall()

            unresolved = conn.execute(
                "SELECT issue_text, created_at FROM unresolved_issues "
                "WHERE customer_id = ? ORDER BY created_at DESC LIMIT 3",
                (customer_id,),
            ).fetchall()

            return {
                "customer_id":   row["customer_id"],
                "customer_name": row["customer_name"],
                "email":         row["email"],
                "preferences":   json.loads(row["preferences_json"] or "{}"),
                "order_history": [dict(o) for o in orders],
                "complaints":    [dict(c) for c in complaints],
                "unresolved_issues": [dict(u) for u in unresolved],
                "updated_at":    row["updated_at"],
            }

    def profile_as_context_string(self, customer_id: str) -> str:
        """
        Return a natural-language summary of the customer's profile for injection
        into the system prompt of the LLM agents.
        """
        profile = self.get_customer_profile(customer_id)
        if not profile:
            return ""

        lines = [f"Returning customer: {profile['customer_name']}"]

        if profile["order_history"]:
            recent = profile["order_history"][0]
            lines.append(
                f"Most recent order: {recent['order_id']} ({recent['status']}, "
                f"${recent['total']:.2f})"
            )

        if profile["unresolved_issues"]:
            issues = "; ".join(u["issue_text"] for u in profile["unresolved_issues"])
            lines.append(f"Unresolved issues: {issues}")

        if profile["complaints"]:
            unresolved_complaints = [c for c in profile["complaints"] if not c["resolved"]]
            if unresolved_complaints:
                lines.append(f"Has {len(unresolved_complaints)} unresolved complaint(s)")

        prefs = profile.get("preferences", {})
        if prefs:
            lines.append(f"Preferences: {json.dumps(prefs)}")

        return " | ".join(lines)

    # ── Write operations ──────────────────────────────────────────────────────

    def upsert_customer(self, customer_id: str, name: str = "", email: str = ""):
        """Create or update a customer record."""
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO customers (customer_id, customer_name, email, updated_at)
                VALUES (?, ?, ?, datetime('now'))
                ON CONFLICT(customer_id) DO UPDATE SET
                    customer_name = excluded.customer_name,
                    email         = excluded.email,
                    updated_at    = datetime('now')
            """, (customer_id, name, email))

    def record_order(self, customer_id: str, order_id: str, order_date: str = "",
                     status: str = "", total: float = 0.0):
        """Record an order interaction in the customer's history."""
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO order_history
                    (customer_id, order_id, order_date, status, total)
                VALUES (?, ?, ?, ?, ?)
            """, (customer_id, order_id, order_date, status, total))

    def record_complaint(self, customer_id: str, complaint_text: str, session_id: str = ""):
        """Record a customer complaint."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO complaints (customer_id, complaint_text, session_id) VALUES (?, ?, ?)",
                (customer_id, complaint_text, session_id),
            )

    def record_unresolved_issue(self, customer_id: str, issue_text: str, session_id: str = ""):
        """Record an unresolved issue for follow-up."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO unresolved_issues (customer_id, issue_text, session_id) VALUES (?, ?, ?)",
                (customer_id, issue_text, session_id),
            )

    def update_preferences(self, customer_id: str, preferences: Dict[str, Any]):
        """Merge new preferences into existing customer preferences."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT preferences_json FROM customers WHERE customer_id = ?", (customer_id,)
            ).fetchone()

            existing = json.loads(row["preferences_json"]) if row else {}
            existing.update(preferences)

            conn.execute(
                "UPDATE customers SET preferences_json = ?, updated_at = datetime('now') "
                "WHERE customer_id = ?",
                (json.dumps(existing), customer_id),
            )

    def extract_and_save_session_facts(
        self,
        customer_id: str,
        session_id: str,
        state: Dict[str, Any],
    ):
        """
        Post-session: extract relevant facts from the conversation state and persist them.
        Called at end of each support session.
        """
        if not customer_id:
            return

        # Record any order interactions
        if state.get("order_result"):
            import re
            order_ids = re.findall(r'NM-\d{6}-\d{5}', state["order_result"])
            for oid in order_ids:
                self.record_order(customer_id, oid, session_id=session_id)

        # Record complaints if escalated
        if state.get("escalated") and state.get("messages"):
            messages = state["messages"]
            for msg in messages:
                if hasattr(msg, "type") and msg.type == "human":
                    self.record_complaint(customer_id, msg.content[:500], session_id)
                    break

        # Record unresolved issues
        if state.get("escalated"):
            summary = state.get("escalation_result", "")
            if summary:
                self.record_unresolved_issue(customer_id, summary[:300], session_id)

        logger.info(f"[Memory] Session facts saved for customer {customer_id}")


# ── Module-level singletons ───────────────────────────────────────────────────
_memory_store: Optional[CustomerMemoryStore] = None

def get_memory_store() -> CustomerMemoryStore:
    global _memory_store
    if _memory_store is None:
        _memory_store = CustomerMemoryStore()
    return _memory_store

# ── Chat History Store ────────────────────────────────────────────────────────

class ChatHistoryStore:
    def __init__(self, db_path: str = MEMORY_DB_PATH):
        self.db_path = db_path
        self._init_table()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_table(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT NOT NULL,
                    role        TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    intent      TEXT,
                    mood        TEXT,
                    latency_ms  REAL,
                    created_at  TEXT DEFAULT (datetime('now'))
                )
            """)

    def save_message(self, session_id, role, content,
                     intent=None, mood=None, latency_ms=None):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_messages "
                "(session_id, role, content, intent, mood, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, role, content, intent, mood, latency_ms)
            )

    def get_all_sessions(self):
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT session_id,
                       MIN(created_at) as started_at,
                       COUNT(*) as message_count,
                       MAX(intent) as last_intent,
                       MAX(mood) as mood
                FROM chat_messages
                GROUP BY session_id
                ORDER BY started_at DESC
            """).fetchall()
            return [dict(r) for r in rows]

    def get_session_messages(self, session_id):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, intent, mood, latency_ms, created_at "
                "FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,)
            ).fetchall()
            return [dict(r) for r in rows]


_chat_history_store = None

def get_chat_history_store():
    global _chat_history_store
    if _chat_history_store is None:
        _chat_history_store = ChatHistoryStore()
    return _chat_history_store