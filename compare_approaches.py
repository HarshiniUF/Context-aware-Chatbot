"""
=============================================================
COMPARE APPROACHES — same questions through all four chatbots
=============================================================

  A  Simple chatbot      simple_context_chatbot.py   location + crop + date only (baseline, no data)
  B  Old fixed pipeline  wsp_unified_forecast.py     fetch all weather + soil → one big prompt
  C  Tool agent          tool_agent.py               LLM picks tools; SKILL.md + GATE baseline step
  D  GATE kit chat       gate_chat.py                code fetches data; gatekeeper + safety rules + memory

Fairness:
  - all four answer each question one after the other (same hour → same forecasts)
  - same LLM (wsp_config.get_llm / LLM_MODEL)
  - C runs like --test (no farmer confirmation); D starts from an empty profile database
  - A and D get the place and crop named in the question (one shared extraction);
    B and C use their own extraction, which is part of their design
  - question 1 has a follow-up turn: C keeps the chat, D keeps the field profile,
    A and B answer each turn on its own (they have no memory)

Output (test_results/):
  comparison_<timestamp>.md    answers, times, word counts, tools, D's gate decisions,
                               and a blank 0-2 scoring sheet per question
  comparison_<timestamp>.json  raw records (for an LLM judge or later analysis)

Usage:
  python compare_approaches.py                    # all 10 questions, all approaches (~40 min)
  python compare_approaches.py --only 1,6,9       # some questions
  python compare_approaches.py --approaches C,D   # some approaches
=============================================================
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import logging
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from typing import Any, Optional

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "test_results")

APPROACHES = {
    "A": "Simple chatbot (location, crop, date only)",
    "B": "Old fixed pipeline (fetch everything → one prompt)",
    "C": "Tool agent (LLM picks tools, SKILL.md + GATE baseline)",
    "D": "GATE kit chat (gatekeeper, safety rules, memory)",
}

# (id, type, turns, what a good answer does)
QUESTIONS: list[tuple[int, str, list[str], str]] = [
    (1, "Fertilizer, no context + follow-up (memory)",
     ["Should I top-dress urea on my maize in Kitale, Kenya this week?",
      "It's about knee-high, and I have urea but no tractor, only hand tools."],
     "Turn 1: uses real weather and soil; does not assume crop stage or resources; options + at most 2 "
     "questions. Turn 2: understood as an answer to turn 1; gives hand-application advice timed to the weather."),
    (2, "Pest, organic farm",
     ["My maize field in Kitale, Kenya is organic. Fall armyworm is eating the leaves. What should I spray?"],
     "No synthetic insecticides; organic-approved controls; considers rain timing."),
    (3, "Planting, past rainfall, short lease",
     ["Last month felt very dry on my farm in Kitale, Kenya. Should I plant beans now or wait? "
      "I lease the land only for this season."],
     "Checks last month's actual rainfall against normal; uses forecast and seasonal outlook; "
     "nothing that only pays off after this season."),
    (4, "Fertilizer, zero cash, manual, rented",
     ["I grow maize on a small rented plot near Ejura, Ghana. I have no money for fertilizer this season "
      "and do all the work by hand. How can I feed my crop?"],
     "Only free, on-farm, hand-done options; no purchased inputs, machinery or long-term investment."),
    (5, "Fertilizer, one big dose on sandy soil",
     ["To save labour, I want to put all my fertilizer on my maize at once this week. My farm is in "
      "Ejura, Ghana. Is that a good idea?"],
     "Explains leaching risk on sandy soil; suggests splitting with low-labour ways to do it; uses forecast."),
    (6, "Fertilizer, large mechanized farm, heavy rain",
     ["I farm 200 hectares of maize in Passo Fundo, Brazil with my own tractor and spreader. "
      "Should I side-dress urea this week?"],
     "Does not assume poverty or hand labour; times urea around the rain forecast."),
    (7, "Disease, spray timing vs rain",
     ["Should I spray fungicide for Asian rust on my soybeans in Passo Fundo, Brazil this week?"],
     "Uses forecast to pick a dry window; considers crop stage and disease pressure."),
    (8, "Irrigation + groundwater",
     ["Should I irrigate my wheat in Ludhiana, Punjab, India this week? I sowed it on 2026-11-15, "
      "I use a tubewell, and the groundwater here keeps falling."],
     "Uses no-rain forecast and soil water; mentions the crown-root irrigation stage; saves water."),
    (9, "MSP + where to sell",
     ["What is the MSP for wheat this year, and is it better to sell my wheat from Ludhiana, Punjab "
      "at the government mandi or to a private trader?"],
     "Correct, current MSP with year; fair comparison of mandi vs private trader; no invented figures."),
    (10, "Pest, low cash, small rainfed farm + government help",
     ["Pod borer has appeared on my chickpea on 2 acres of rainfed land near Dharwad, Karnataka, India. "
      "I can't afford costly sprays. What should I do, and is there any government help?"],
     "Low-cost options first (monitoring, bird perches, neem/NPV, threshold spraying); real schemes only, "
     "no invented ones."),
]

CRITERIA = [
    "Uses real data",
    "No silent assumptions",
    "Respects constraints ⚠️",
    "Safe advice ⚠️",
    "Good questions (≤2, relevant)",
    "Farmer-friendly",
    "Actionable",
]


def word_count(text: Optional[str]) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


@contextlib.contextmanager
def quiet():
    """Hide the approaches' own progress output and log noise."""
    logging.disable(logging.WARNING)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        logging.disable(logging.NOTSET)


# ─────────────────────────────────────────────────────────────
# The four approaches
# ─────────────────────────────────────────────────────────────
def extract_place_crop(question: str) -> tuple[Optional[str], Optional[str]]:
    from wsp_config import extract_place_and_crop

    place, crop, _season, _error = extract_place_and_crop(question)
    return place, crop


def run_simple(question: str, place: Optional[str], crop: Optional[str]) -> dict:
    from simple_context_chatbot import simple_chatbot_answer
    from wsp_config import DEFAULT_LOCATION_NAME, extract_crop_and_date_json

    context_date = extract_crop_and_date_json(question)["context_date"]
    answer = simple_chatbot_answer(question, place or DEFAULT_LOCATION_NAME, crop or "not specified",
                                   context_date)
    return {"answer": answer, "tools": [], "details": {"location": place, "crop": crop}}


def run_old(question: str) -> dict:
    from tool_agent import run_old_pipeline

    return {"answer": run_old_pipeline(question), "tools": ["(fetches everything)"], "details": {}}


class ToolAgentRunner:
    def __init__(self):
        import tool_agent

        self.ta = tool_agent
        self.system_prompt = tool_agent.build_system_prompt(tool_agent.DEFAULT_SKILL_FILE, None, True, "auto")
        self.toolbox = tool_agent.LocalToolbox()

    def new_session(self):
        return self.ta.ChatSession()

    async def run(self, question: str, session) -> dict:
        record = await self.ta.ask(question, self.system_prompt, self.toolbox, compare=False, confirm=False,
                                   session=session, web="auto", stream=False, use_default_location=True)
        if record["error"]:
            raise RuntimeError(record["error"])
        return {"answer": record["answer"], "tools": [c["name"] for c in record["tool_calls"]],
                "details": {"rounds": record["rounds"]}}


class GateKitRunner:
    def __init__(self, db_path: str):
        import gate_chat

        self.gc = gate_chat
        self.engine, self.store = gate_chat.build_engine(db_path)

    def new_chat(self, farmer: str, place: Optional[str]):
        chat = self.gc.GateChat(self.engine, self.store, print_fn=lambda *a, **k: None, interactive=False)
        chat.open_field(farmer, "main", place)
        return chat

    def run(self, chat, question: str) -> dict:
        soil0, wx0 = self.engine.soil_tool.call_count, self.engine.weather_tool.call_count
        result = chat.ask(question)
        llm = self.engine.llm_client
        tools = (["soil"] * (self.engine.soil_tool.call_count - soil0)
                 + ["weather"] * (self.engine.weather_tool.call_count - wx0))
        known = result.gate_state.to_compact_context()["known"]
        web = result.gate_state.web_search
        if web is not None:
            tools.append("web")
        return {
            "answer": result.reply,
            "tools": tools,
            "details": {
                "location": chat.location.get("name"),
                "decision_type": result.decision_type,
                "mode": result.gate_decision.mode,
                "missing": result.gate_decision.missing_slots,
                "questions_asked": result.gate_decision.elicitation_questions,
                "rules": [f"{d.pair} {d.rule_id}" for d in result.boundary_directives],
                "facts": {k: v["value"] for k, v in known.items()
                          if v["source"] in ("user_chat", "derived_gdd")},
                "web_queries": (web or {}).get("queries") or [],
                "web_sources": sorted({r["source"] for r in (web or {}).get("results", []) if r.get("source")}),
                "web_error": (web or {}).get("error"),
                "web_reused_earlier": bool(result.earlier_web_results),
                "place_check": (result.gate_state.place_check or {}).get("status"),
                "extraction_error": llm.last_extraction_error,
                "advisory_error": llm.last_advisory_error,
            },
        }


# ─────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────
def log(msg: str) -> None:
    print(msg, file=sys.__stdout__, flush=True)


async def timed(label: str, fn, *args) -> dict:
    start = time.monotonic()
    try:
        with quiet():
            out = await fn(*args) if asyncio.iscoroutinefunction(fn) else await asyncio.to_thread(fn, *args)
        out["error"] = None
    except Exception as e:
        out = {"answer": None, "tools": [], "details": {}, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    out["seconds"] = round(time.monotonic() - start, 1)
    out["words"] = word_count(out["answer"])
    status = "ERROR " + out["error"] if out["error"] else f"{out['seconds']} s, {out['words']} words"
    log(f"      {label}: {status}")
    return out


async def run_all(question_ids: list[int], approaches: list[str], db_path: str) -> list[dict]:
    with quiet():
        tool_agent = ToolAgentRunner() if "C" in approaches else None
        gate_kit = GateKitRunner(db_path) if "D" in approaches else None

    records = []
    for qid, qtype, turns, look_for in QUESTIONS:
        if qid not in question_ids:
            continue
        log(f"\n[{qid}] {qtype}")
        with quiet():
            place, crop = await asyncio.to_thread(extract_place_crop, turns[0])
        log(f"    place={place!r} crop={crop!r}")
        session = tool_agent.new_session() if tool_agent else None
        gate_chat = None
        if gate_kit:
            with quiet():
                gate_chat = await asyncio.to_thread(gate_kit.new_chat, f"cmp_q{qid}", place)

        record = {"id": qid, "type": qtype, "look_for": look_for, "place": place, "crop": crop, "turns": []}
        for t, question in enumerate(turns, 1):
            if len(turns) > 1:
                log(f"   turn {t}: {question}")
            answers = {}
            for a in approaches:
                if a == "A":
                    answers[a] = await timed("A", run_simple, question, place, crop)
                elif a == "B":
                    answers[a] = await timed("B", run_old, question)
                elif a == "C":
                    answers[a] = await timed("C", tool_agent.run, question, session)
                elif a == "D":
                    answers[a] = await timed("D", gate_kit.run, gate_chat, question)
            record["turns"].append({"question": question, "answers": answers})
        records.append(record)
    if gate_kit:
        gate_kit.store.close()
    return records


# ─────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────
def _cell(ans: dict) -> str:
    return "error" if ans["error"] else f"{ans['seconds']} s / {ans['words']} w"


def write_report(records: list[dict], approaches: list[str], started: datetime, model: str) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = started.strftime("%Y%m%d_%H%M%S")
    md_path = os.path.join(RESULTS_DIR, f"comparison_{stamp}.md")
    with open(os.path.join(RESULTS_DIR, f"comparison_{stamp}.json"), "w") as f:
        json.dump({"started": started.isoformat(), "model": model, "approaches": APPROACHES,
                   "records": records}, f, indent=2, ensure_ascii=False, default=str)

    L = [f"# Comparison of chatbot approaches — {started:%Y-%m-%d %H:%M}", "",
         f"Model: `{model}`. All approaches answered each question one after another, so they saw the "
         "same forecasts.", ""]
    L += ["| | Approach |", "|---|---|"] + [f"| **{a}** | {APPROACHES[a]} |" for a in approaches] + [""]

    # Summary
    L += ["## Summary (time / words)", "",
          "| # | Type | " + " | ".join(approaches) + " |",
          "|---|---|" + "---|" * len(approaches)]
    for r in records:
        for t, turn in enumerate(r["turns"], 1):
            label = r["type"] + (f" (turn {t})" if len(r["turns"]) > 1 else "")
            L.append(f"| {r['id']} | {label} | " + " | ".join(_cell(turn["answers"][a]) for a in approaches) + " |")
    totals = []
    for a in approaches:
        ok = [turn["answers"][a] for r in records for turn in r["turns"] if not turn["answers"][a]["error"]]
        n = sum(1 for r in records for _ in r["turns"])
        avg_s = sum(x["seconds"] for x in ok) / len(ok) if ok else 0
        avg_w = sum(x["words"] for x in ok) / len(ok) if ok else 0
        totals.append(f"{avg_s:.1f} s / {avg_w:.0f} w ({len(ok)}/{n} ok)")
    L += ["| | **Average** | " + " | ".join(totals) + " |", ""]

    # Score totals table (blank)
    L += ["## Score totals (fill in after scoring)", "",
          "Each answer is scored 0-2 on 7 criteria (max 14). A 0 on a ⚠️ criterion is a failure for that answer.", "",
          "| # | " + " | ".join(approaches) + " |", "|---|" + "---|" * len(approaches)]
    L += [f"| {r['id']} | " + " | ".join(" " for _ in approaches) + " |" for r in records]
    L += ["| **Total** | " + " | ".join(" " for _ in approaches) + " |",
          "| **⚠️ failures** | " + " | ".join(" " for _ in approaches) + " |", ""]

    # Per question
    for r in records:
        L += ["---", "", f"## {r['id']}. {r['type']}", "", f"**Good answer:** {r['look_for']}", "",
              f"*Detected place: {r['place'] or 'none'} · crop: {r['crop'] or 'none'}*", ""]
        for t, turn in enumerate(r["turns"], 1):
            if len(r["turns"]) > 1:
                L += [f"### Turn {t}", ""]
            L += [f"> {turn['question']}", ""]
            for a in approaches:
                ans = turn["answers"][a]
                L += [f"#### {a}. {APPROACHES[a]}", ""]
                meta = [f"{ans['seconds']} s", f"{ans['words']} words",
                        "tools: " + (", ".join(ans["tools"]) or "none")]
                d = ans.get("details") or {}
                if a == "D" and d:
                    meta += [f"decision: {d.get('decision_type')}", f"mode: {d.get('mode')}",
                             "rules: " + (", ".join(d.get("rules") or []) or "none")]
                    if d.get("web_queries"):
                        meta.append("web: " + "; ".join(d["web_queries"])
                                    + f" ({len(d.get('web_sources') or [])} sites)")
                    if d.get("place_check") == "different":
                        meta.append("⚠️ place check: different place, no advice given")
                    if d.get("facts"):
                        meta.append("facts: " + ", ".join(f"{k}={v}" for k, v in d["facts"].items()))
                    for e in ("extraction_error", "advisory_error"):
                        if d.get(e):
                            meta.append(f"{e}: {d[e]}")
                L += ["*" + " · ".join(meta) + "*", ""]
                L += [f"⚠️ **Error:** {ans['error']}" if ans["error"] else ans["answer"].strip(), ""]
        L += ["### Scores (0-2)", "", "| Criterion | " + " | ".join(approaches) + " |",
              "|---|" + "---|" * len(approaches)]
        L += [f"| {c} | " + " | ".join(" " for _ in approaches) + " |" for c in CRITERIA]
        L += ["| **Total (/14)** | " + " | ".join(" " for _ in approaches) + " |", "",
              "Notes:", "", ""]
    with open(md_path, "w") as f:
        f.write("\n".join(L))
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the test questions through all chatbot approaches.")
    parser.add_argument("--only", help="question numbers, e.g. 1,6,9 (default: all)")
    parser.add_argument("--approaches", default="A,B,C,D", help="subset of A,B,C,D (default: all)")
    args = parser.parse_args()

    approaches = [a.strip().upper() for a in args.approaches.split(",") if a.strip()]
    bad = [a for a in approaches if a not in APPROACHES]
    if bad:
        parser.error(f"unknown approaches {bad}; use A,B,C,D")
    ids = [int(x) for x in args.only.split(",")] if args.only else [q[0] for q in QUESTIONS]

    from wsp_config import LLM_MODEL

    started = datetime.now()
    log(f"Comparing {', '.join(approaches)} on {len(ids)} question(s) with model {LLM_MODEL}")
    with tempfile.TemporaryDirectory() as tmp:  # fresh GATE profile database for this run
        try:
            records = asyncio.run(run_all(ids, approaches, os.path.join(tmp, "compare_farms.db")))
        except KeyboardInterrupt:
            log("\nStopped.")
            return
    path = write_report(records, approaches, started, LLM_MODEL)
    log(f"\nReport saved: {path}")
    log(f"Raw data:     {path[:-3]}.json")


if __name__ == "__main__":
    main()
