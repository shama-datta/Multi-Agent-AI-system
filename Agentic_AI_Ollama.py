#!/usr/bin/env python
# coding: utf-8

# ## Multi-Agent AI system
# This code builds a small multi-agent AI system that runs entirely on your own machine using Ollama. The idea is to split one writing task across three specialized "personas," then loop until the output passes quality control. Here's the breakdown.
# 
# ### The setup
# 
# It points the OpenAI client at a local Ollama server (localhost:11434) instead of OpenAI's real API. The api_key="ollama" is just a placeholder since local Ollama doesn't check it. The model is llama3.2:3b, a small 3-billion-parameter Llama model.
# 
# call_llm() is a helper that wraps every model call. You pass it a system prompt (the persona/instructions) and a user prompt (the actual request), and it returns the text response. Temperature is 0.7, so responses are moderately creative rather than deterministic.
# 
# ### The three agents
# 
# Each agent is just call_llm() with a different system prompt, giving it a distinct role:
# 
# Planner takes a vague goal and turns it into a numbered list of two actionable steps. Its system prompt forces it to output only the list.
# Executor takes those steps and writes an actual paragraph based on them.
# Critic reviews the draft. It's instructed to reply with either exactly APPROVED or REJECTED: [reason]. This structured output is what makes the automation possible, since the code can check for those keywords.
# 
# ### The orchestrator
# 
# run_agentic_system() is where it all comes together, and it's the genuinely "agentic" part. The flow:
# 
# - Planner creates a roadmap from the goal.
# - Executor drafts content from that roadmap.
# - Then a loop (up to max_retries=3 times) sends the draft to the Critic.
# 
# Inside the loop, if the feedback contains "APPROVED", it returns the draft and stops. Otherwise it prints the rejection reason, builds a rewrite prompt that includes both the critic's feedback and the original draft, and sends it back to the model to produce a revised version. That revised draft goes into the next loop iteration for another review.
# 
# If it burns through all three attempts without approval, it returns whatever the last draft was anyway.
# 
# ### The core concept
# 
# The interesting bit is the self-correction loop. Rather than trusting a single model output, the system critiques its own work and feeds the criticism back in to improve. That plan → execute → critique → revise cycle is the basic pattern behind a lot of agent frameworks.

# In[1]:


import json
from openai import OpenAI


# In[2]:


from openai import OpenAI

# --- SETUP: Local Ollama ---
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL_NAME = "llama3.2:3b" 

# --- THE AGENTS (Personas) ---
def call_llm(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content

# Agent 1: The Planner
def planner_agent(goal):
    prompt = f"Break down this high-level goal into 2 distinct, actionable steps for a writer: {goal}"
    return call_llm("You are a strategic project manager. Output ONLY a numbered list of steps. No extra text.", prompt)

# Agent 2: The Executor
def executor_agent(steps):
    prompt = f"Write a short, engaging paragraph executing these steps:\n{steps}"
    return call_llm("You are a creative writer. Write the content based on the instructions.", prompt)

# Agent 3: The Critic (The "Agentic" Self-Correction)
def critic_agent(draft):
    prompt = f"Review this draft. If it is perfect, reply with exactly 'APPROVED'. If it needs work, reply with 'REJECTED: [reason]'.\n\nDraft: {draft}"
    return call_llm("You are a strict quality assurance editor. Be highly critical.", prompt)

# --- THE ORCHESTRATOR (The Agentic Workflow) ---
def run_agentic_system(high_level_goal, max_retries=3):
    print(f"🎯 High-Level Goal Received: {high_level_goal}\n")
    print("-" * 50)
    
    print("🧠 [Planner Agent]: Creating roadmap...")
    plan = planner_agent(high_level_goal)
    print(f"Plan:\n{plan}\n")
    
    print("✍️ [Executor Agent]: Drafting content...")
    draft = executor_agent(plan)
    print(f"Draft:\n{draft}\n")
    
    # The Agentic Loop: Critic reviews and forces self-correction
    for attempt in range(1, max_retries + 1):
        print(f"🧐 [Critic Agent]: Reviewing draft (Attempt {attempt})...")
        feedback = critic_agent(draft)
        
        if "APPROVED" in feedback:
            print("✅ [Critic Agent]: APPROVED! Workflow complete.\n")
            return draft
        else:
            print(f"❌ [Critic Agent]: {feedback}")
            print("🔄 [System]: Routing back to Executor for self-correction...\n")
            
            rewrite_prompt = f"Rewrite the following draft based on this feedback:\nFeedback: {feedback}\nOriginal Draft: {draft}"
            draft = call_llm("You are a creative writer. Improve your work based on strict feedback.", rewrite_prompt)
            print(f"Revised Draft:\n{draft}\n")
            
    return draft


# In[3]:


# --- DEMONSTRATION ---
run_agentic_system("Write a catchy social media post about why students should learn Python, but make it sound like an astronuat.")



# ## Improved Version

# In[ ]:


"""
Local multi-agent writing system (Planner -> Executor -> Critic loop).
Runs against a local Ollama server via the OpenAI-compatible API.

Improvements over the naive version:
  - Robust APPROVED / REJECTED parsing (not a loose substring match)
  - Retry/backoff + error handling around every network call
  - Guards against empty or malformed model output
  - Clear, structured result returned by the orchestrator
"""

import re
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI
from openai import APIConnectionError, APIError, RateLimitError

# --- CONFIG ---
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"          # placeholder; local Ollama ignores it
MODEL_NAME = "llama3.2:3b"
TEMPERATURE = 0.7
CALL_RETRIES = 3            # network-level retries per LLM call
CALL_BACKOFF = 1.5         # seconds, multiplied each retry
LOOP_RETRIES = 3           # critic->executor revision rounds

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("agents")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# --- LOW-LEVEL LLM CALL WITH RETRIES ---
def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Call the model with retry + backoff. Raises RuntimeError if all attempts fail."""
    last_err: Optional[Exception] = None
    delay = CALL_BACKOFF

    for attempt in range(1, CALL_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=TEMPERATURE,
            )
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("Model returned an empty response.")
            return content

        except (APIConnectionError, RateLimitError, APIError, ValueError) as err:
            last_err = err
            log.warning(f"   ⚠️  LLM call failed (attempt {attempt}/{CALL_RETRIES}): {err}")
            if attempt < CALL_RETRIES:
                time.sleep(delay)
                delay *= 2  # exponential backoff

    raise RuntimeError(
        f"LLM call failed after {CALL_RETRIES} attempts. "
        f"Is Ollama running at {BASE_URL}? Last error: {last_err}"
    )


# --- AGENTS ---
def planner_agent(goal: str) -> str:
    prompt = f"Break down this high-level goal into 2 distinct, actionable steps for a writer: {goal}"
    return call_llm(
        "You are a strategic project manager. Output ONLY a numbered list of steps. No extra text.",
        prompt,
    )


def executor_agent(steps: str) -> str:
    prompt = f"Write a short, engaging paragraph executing these steps:\n{steps}"
    return call_llm(
        "You are a creative writer. Write the content based on the instructions.",
        prompt,
    )


def critic_agent(draft: str) -> str:
    prompt = (
        "Review this draft. If it is perfect, reply with exactly 'APPROVED'. "
        "If it needs work, reply with 'REJECTED: [reason]'.\n\n"
        f"Draft: {draft}"
    )
    return call_llm(
        "You are a strict quality assurance editor. Be highly critical. "
        "Your reply MUST start with either APPROVED or REJECTED.",
        prompt,
    )


# --- ROBUST VERDICT PARSING ---
@dataclass
class Verdict:
    approved: bool
    reason: str = ""
    raw: str = ""


def parse_verdict(feedback: str) -> Verdict:
    """
    Parse the critic's reply reliably instead of matching a bare 'APPROVED' substring.
    Rules:
      - Look only at the first non-empty line.
      - It must START with the verdict keyword (case-insensitive).
      - Anything ambiguous is treated as REJECTED (fail closed).
    """
    raw = (feedback or "").strip()
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")

    if re.match(r"^\s*approved\b", first_line, re.IGNORECASE):
        return Verdict(approved=True, raw=raw)

    m = re.match(r"^\s*rejected\b[:\-\s]*(.*)", first_line, re.IGNORECASE)
    if m:
        return Verdict(approved=False, reason=m.group(1).strip() or "no reason given", raw=raw)

    # Malformed verdict -> fail closed so we don't ship unreviewed work.
    return Verdict(approved=False, reason=f"unparseable critic reply: {first_line!r}", raw=raw)


# --- RESULT OBJECT ---
@dataclass
class RunResult:
    draft: str
    approved: bool
    rounds: int
    history: list = field(default_factory=list)  # list of (round, verdict) tuples
    error: Optional[str] = None


# --- ORCHESTRATOR ---
def run_agentic_system(high_level_goal: str, max_retries: int = LOOP_RETRIES) -> RunResult:
    log.info(f"🎯 High-Level Goal Received: {high_level_goal}\n" + "-" * 50)

    try:
        log.info("🧠 [Planner Agent]: Creating roadmap...")
        plan = planner_agent(high_level_goal)
        log.info(f"Plan:\n{plan}\n")

        log.info("✍️  [Executor Agent]: Drafting content...")
        draft = executor_agent(plan)
        log.info(f"Draft:\n{draft}\n")
    except RuntimeError as err:
        log.error(f"💥 Aborting before review: {err}")
        return RunResult(draft="", approved=False, rounds=0, error=str(err))

    history = []

    for attempt in range(1, max_retries + 1):
        log.info(f"🧐 [Critic Agent]: Reviewing draft (Attempt {attempt}/{max_retries})...")
        try:
            feedback = critic_agent(draft)
        except RuntimeError as err:
            log.error(f"💥 Critic unavailable: {err}")
            return RunResult(draft=draft, approved=False, rounds=attempt - 1,
                             history=history, error=str(err))

        verdict = parse_verdict(feedback)
        history.append((attempt, verdict))

        if verdict.approved:
            log.info("✅ [Critic Agent]: APPROVED! Workflow complete.\n")
            return RunResult(draft=draft, approved=True, rounds=attempt, history=history)

        log.info(f"❌ [Critic Agent]: REJECTED — {verdict.reason}")

        # Don't waste a rewrite on the last round; we've hit the ceiling.
        if attempt == max_retries:
            log.info("🛑 [System]: Max revision rounds reached. Returning best effort.\n")
            break

        log.info("🔄 [System]: Routing back to Executor for self-correction...\n")
        rewrite_prompt = (
            "Rewrite the following draft based on this feedback.\n"
            f"Feedback: {verdict.reason}\n"
            f"Original Draft: {draft}"
        )
        try:
            draft = call_llm(
                "You are a creative writer. Improve your work based on strict feedback.",
                rewrite_prompt,
            )
        except RuntimeError as err:
            log.error(f"💥 Rewrite failed: {err}")
            return RunResult(draft=draft, approved=False, rounds=attempt,
                             history=history, error=str(err))
        log.info(f"Revised Draft:\n{draft}\n")

    return RunResult(draft=draft, approved=False, rounds=max_retries, history=history)


if __name__ == "__main__":
    result = run_agentic_system("Write a punchy intro about why local LLMs matter.")
    print("=" * 50)
    print(f"Approved: {result.approved} | Rounds used: {result.rounds}")
    if result.error:
        print(f"Error: {result.error}")
    print("Final draft:\n", result.draft)


# ## Text to sql agent 
It's a complete, runnable Text-to-SQL agent — no external database needed, since it builds a small sample sales warehouse in memory. Everything ties back to your SQL and BI skills.

What it does, end to end

You ask a plain-English question. The agent pulls the real schema, hands it to Nemotron Nano, gets back a SQL query, checks it's safe, runs it, and shows the result. If the SQL errors, it feeds the database's own error message back to the model and lets it try again — up to three times. That feedback loop is the agentic piece, same idea as the critic loop from earlier, but here the "critic" is the actual database.

The parts worth studying, since you're learning this

The schema injection matters most. An LLM can't guess your column names — so get_schema() pulls the CREATE TABLE statements and drops them into the prompt. This one trick is 80% of what makes Text-to-SQL work in practice.

The safety guard (is_safe) is non-negotiable for anything real. It blocks stacked queries and any write/DDL keyword, so the agent can only SELECT. I put a "Delete all orders" question in the demo on purpose — watch it get blocked before it ever touches the data. When you point this at a real database later, keep this guard and also connect with a read-only user.

The self-correction loop uses temperature=0.0 deliberately. You want correct SQL, not creative SQL — so generation is deterministic, and the only thing that changes between attempts is the error hint.

The CSV export is your bridge to the tools you already know. Any result drops to a file you can open in Excel or load straight into Power BI.

To run it

Install the client (pip install openai), get Nemotron Nano running — easiest via Ollama locally, or point it at NVIDIA's API — and set MODEL_NAME to whatever tag your endpoint uses. The env-var comments at the top spell out both options. Everything else works out of the box.
# In[ ]:


"""
Text-to-SQL Agent — starter project
====================================

Ask questions in plain English -> the agent writes SQL, runs it against a
sample sales database, self-corrects if the query errors, and shows you the
result (plus an optional CSV export for Excel / Power BI).

WHY THIS SHAPE:
  - SQLite so it runs anywhere with zero setup (no server, no install).
  - The schema is fed to the model, so it knows the real column names.
  - A SELECT-only guard means the agent physically cannot damage your data.
  - A self-correction loop: if the SQL errors, the DB error is handed back
    to the model to fix — this is the "agentic" part.

RUNNING IT:
  pip install openai
  # Point at a local Ollama server running Nemotron Nano, OR NVIDIA's API.
  python text_to_sql_agent.py

MODEL ENDPOINT — pick ONE (set via env vars, defaults to local Ollama):
  Local Ollama:   BASE_URL=http://localhost:11434/v1  API_KEY=ollama
  NVIDIA build:   BASE_URL=https://integrate.api.nvidia.com/v1  API_KEY=<your key>
  Set MODEL_NAME to whatever your endpoint exposes for Nemotron Nano.
"""

import os
import re
import csv
import sqlite3
from openai import OpenAI

# --- CONFIG (override with environment variables) ---
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
# NOTE: set this to the exact tag your endpoint uses for Nemotron Nano.
# e.g. an Ollama tag, or "nvidia/nvidia-nemotron-nano-..." on the NVIDIA API.
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:3b")
MAX_FIX_ATTEMPTS = 3

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# ---------------------------------------------------------------------------
# 1. SAMPLE DATABASE  (in-memory sales data — like a mini data warehouse)
# ---------------------------------------------------------------------------
def build_sample_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE customers (
            customer_id   INTEGER PRIMARY KEY,
            name          TEXT,
            region        TEXT,       -- North, South, East, West
            segment       TEXT        -- Consumer, Corporate, SMB
        );

        CREATE TABLE products (
            product_id    INTEGER PRIMARY KEY,
            product_name  TEXT,
            category      TEXT,       -- Electronics, Furniture, Office
            unit_price    REAL
        );

        CREATE TABLE orders (
            order_id      INTEGER PRIMARY KEY,
            customer_id   INTEGER,
            product_id    INTEGER,
            quantity      INTEGER,
            order_date    TEXT,       -- YYYY-MM-DD
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (product_id)  REFERENCES products(product_id)
        );
    """)

    customers = [
        (1, "Aarav Sharma",  "North", "Consumer"),
        (2, "Priya Nair",    "South", "Corporate"),
        (3, "Rohan Gupta",   "East",  "SMB"),
        (4, "Meera Iyer",    "West",  "Consumer"),
        (5, "Karan Malhotra","North", "Corporate"),
    ]
    products = [
        (1, "Laptop Pro 15",   "Electronics", 1200.0),
        (2, "Office Chair",    "Furniture",    180.0),
        (3, "Wireless Mouse",  "Electronics",   25.0),
        (4, "Standing Desk",   "Furniture",    450.0),
        (5, "Notebook Pack",   "Office",         8.0),
    ]
    orders = [
        (1, 1, 1, 1, "2026-01-05"),
        (2, 1, 3, 2, "2026-01-05"),
        (3, 2, 4, 3, "2026-02-11"),
        (4, 3, 2, 5, "2026-02-18"),
        (5, 4, 1, 1, "2026-03-02"),
        (6, 5, 4, 2, "2026-03-09"),
        (7, 2, 5, 40, "2026-03-15"),
        (8, 3, 3, 10, "2026-04-01"),
        (9, 4, 2, 1, "2026-04-07"),
        (10, 5, 1, 2, "2026-04-20"),
    ]
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    cur.executemany("INSERT INTO products  VALUES (?,?,?,?)", products)
    cur.executemany("INSERT INTO orders    VALUES (?,?,?,?,?)", orders)
    conn.commit()
    return conn


def get_schema(conn: sqlite3.Connection) -> str:
    """Pull the CREATE statements so the model sees exact table/column names."""
    cur = conn.cursor()
    cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")
    return "\n\n".join(row[0] for row in cur.fetchall())


# ---------------------------------------------------------------------------
# 2. SAFETY GUARD  — the agent may only READ, never write
# ---------------------------------------------------------------------------
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|PRAGMA)\b",
    re.IGNORECASE,
)

def is_safe(sql: str) -> tuple[bool, str]:
    stripped = sql.strip().rstrip(";").strip()
    if ";" in stripped:  # block stacked queries like "SELECT ...; DELETE ..."
        return False, "multiple statements are not allowed"
    if not re.match(r"^\s*(SELECT|WITH)\b", stripped, re.IGNORECASE):
        return False, "only SELECT / WITH queries are allowed"
    if _FORBIDDEN.search(stripped):
        return False, "query contains a forbidden write/DDL keyword"
    return True, ""


# ---------------------------------------------------------------------------
# 3. THE LLM CALL  — ask Nemotron Nano to write SQL
# ---------------------------------------------------------------------------
def generate_sql(schema: str, question: str, error_hint: str = "") -> str:
    system = (
        "You are a precise SQLite expert. Given a schema and a question, "
        "return ONE valid SQLite SELECT query and nothing else. "
        "No explanation, no markdown fences, no trailing text."
    )
    user = f"Schema:\n{schema}\n\nQuestion: {question}"
    if error_hint:
        user += f"\n\nYour previous query failed with this error, fix it:\n{error_hint}"

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=0.0,   # deterministic — we want correct SQL, not creative SQL
    )
    return _clean_sql(resp.choices[0].message.content or "")


def _clean_sql(text: str) -> str:
    """Strip markdown fences / stray prose the model sometimes adds."""
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE).strip("` \n")
    # If the model rambled, keep from the first SELECT/WITH onward.
    m = re.search(r"(SELECT|WITH)\b", text, re.IGNORECASE)
    return text[m.start():].strip() if m else text.strip()


# ---------------------------------------------------------------------------
# 4. THE AGENT LOOP  — generate -> guard -> run -> self-correct
# ---------------------------------------------------------------------------
def ask(conn: sqlite3.Connection, schema: str, question: str):
    error_hint = ""
    for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
        sql = generate_sql(schema, question, error_hint)
        print(f"\n[Attempt {attempt}] SQL:\n  {sql}")

        safe, reason = is_safe(sql)
        if not safe:
            print(f"  🚫 Blocked by guard: {reason}")
            error_hint = f"The query was rejected because {reason}. Write a read-only SELECT."
            continue

        try:
            cur = conn.cursor()
            cur.execute(sql)
            columns = [d[0] for d in cur.description]
            rows = cur.fetchall()
            print("  ✅ Executed successfully.")
            return columns, rows, sql
        except sqlite3.Error as e:
            print(f"  ❌ SQL error: {e}")
            error_hint = str(e)   # hand the DB's own error back to the model

    print("  🛑 Gave up after max attempts.")
    return None, None, None


# ---------------------------------------------------------------------------
# 5. OUTPUT  — pretty print + CSV export (for Excel / Power BI)
# ---------------------------------------------------------------------------
def show(columns, rows):
    if not columns:
        return
    print("\n  " + " | ".join(columns))
    print("  " + "-" * (len(" | ".join(columns))))
    for r in rows:
        print("  " + " | ".join(str(v) for v in r))
    print(f"  ({len(rows)} row{'s' if len(rows) != 1 else ''})")


def export_csv(columns, rows, path="query_result.csv"):
    if not columns:
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    print(f"  💾 Exported to {path} — open in Excel or load into Power BI.")


# ---------------------------------------------------------------------------
# 6. DEMO
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    conn = build_sample_db()
    schema = get_schema(conn)

    demo_questions = [
        "What is the total revenue per product category?",
        "Which region has the highest total sales value?",
        "List the top 3 customers by total amount spent.",
        # A safety test — the guard should block this before it ever runs:
        "Delete all orders from the East region.",
    ]

    for q in demo_questions:
        print("\n" + "=" * 60)
        print(f"❓ {q}")
        cols, rows, sql = ask(conn, schema, q)
        show(cols, rows)

    # Export the last successful result as an example
    if cols:
        export_csv(cols, rows)

    conn.close()


# In[ ]:




