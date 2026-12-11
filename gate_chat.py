"""
=============================================================
GATE CHAT — the chatbot routed through the Contextual GATE kit
=============================================================

Every farmer message goes through GateOrchestrator.handle_turn()
(contextual_gate_kit/gate/orchestrator.py):

  load farmer / field profile → LLM extracts facts → soil + weather tools
  (only when missing or expired) → gatekeeper (tailored answer, or options +
  at most 2 questions) → cross-domain safety rules → LLM writes the answer
  → new facts and the turn are saved.

Real tools: SoilAdapter (soil_tool.py), WeatherAdapter (weather_forecast_tool.py,
seasonal_forecast_tool.py, historical_weather_tool.py), NaviGatorLLM (wsp_config.get_llm)
with the farmer-facing ANSWER_FORMAT from tool_agent.py.

Profiles and conversation are kept in a local SQLite file (default farm_profiles.db,
gitignored: it holds farmer data). Each farmer's fields are separate; an extension
worker can switch between farmers with /switch.

tool_agent.py is unchanged, so both chatbots can be compared on the same questions.

Usage:
  python gate_chat.py                                   # interactive chat
  python gate_chat.py --farmer ama --field north --place "Techiman, Ghana"
  python gate_chat.py -q "Should I put fertilizer on my maize this week?"
  python gate_chat.py -q "first question" -q "follow-up answer"   # scripted turns
  python gate_chat.py --debug                           # show mode, rules, missing facts

Chat commands: /profile (what the bot knows), /switch (other farmer or field),
/debug (toggle details), quit
=============================================================
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Optional

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
KIT_DIR = os.path.join(PROJECT_DIR, "contextual_gate_kit")
if KIT_DIR not in sys.path:
    sys.path.insert(0, KIT_DIR)

from gate.adapters import NaviGatorLLM, SoilAdapter, WeatherAdapter  # noqa: E402
from gate.orchestrator import GateOrchestrator, TurnResult  # noqa: E402
from gate.store import FarmProfileStore  # noqa: E402

DEFAULT_DB = os.path.join(PROJECT_DIR, "farm_profiles.db")
QUIT_WORDS = ("quit", "exit", "q")

# Added to tool_agent.ANSWER_FORMAT: the kit sends its context as JSON with internal
# names, which must not leak into the farmer's answer.
GATE_CHAT_FORMAT = """# Using the Farm Context

- The JSON you receive is internal. Never mention farmer, field or region IDs, field
  names like "soil_texture", the mode, rules, or JSON.
- Describe crop stages in plain words ("the plants are tasseling and starting to silk"),
  never codes like VT_R1 or V6, and never mention degree days.
- Keep the whole answer under about 200 words.
- When you give options, write each as one short paragraph that starts with when it
  fits ("If you have no money for inputs right now, ...").
- End with the follow-up questions you were given, asked as plain questions."""


def slug(text: str) -> str:
    """'Ama Mensah' -> 'ama_mensah'."""
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_") or "unknown"


def make_field_id(farmer_id: str, field_name: str) -> str:
    """Field ids are global in the store, so prefix the farmer: two farmers can both
    have a field called 'north' without one being refused access to the other's."""
    return f"{slug(farmer_id)}__{slug(field_name)}"


def region_id_for(location: dict[str, Any]) -> str:
    """Region for shared regional data: admin area + country, else a 1° grid cell."""
    parts = [p for p in (location.get("admin1"), location.get("country")) if p]
    if parts:
        return slug("_".join(reversed(parts)))
    return f"grid_{round(location['latitude'])}_{round(location['longitude'])}"


def default_farm() -> dict[str, Any]:
    from wsp_config import DEFAULT_LATITUDE, DEFAULT_LOCATION_NAME, DEFAULT_LONGITUDE

    country = DEFAULT_LOCATION_NAME.split(",")[-1].strip() if "," in DEFAULT_LOCATION_NAME else None
    return {"name": DEFAULT_LOCATION_NAME, "latitude": DEFAULT_LATITUDE,
            "longitude": DEFAULT_LONGITUDE, "country": country, "admin1": None}


def build_engine(db_path: str) -> tuple[GateOrchestrator, FarmProfileStore]:
    from tool_agent import ANSWER_FORMAT  # farmer-facing language rules, shared with tool_agent

    store = FarmProfileStore(db_path)
    engine = GateOrchestrator(
        store=store,
        soil_tool=SoilAdapter(),
        weather_tool=WeatherAdapter(),
        llm_client=NaviGatorLLM(extra_instructions=ANSWER_FORMAT + "\n\n" + GATE_CHAT_FORMAT),
    )
    return engine, store


class GateChat:
    """Terminal chat around one GateOrchestrator. input/print/resolve are injectable for tests."""

    def __init__(
        self,
        engine: GateOrchestrator,
        store: FarmProfileStore,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[..., None] = print,
        resolve_fn: Optional[Callable[..., dict]] = None,
        interactive: bool = True,
        debug: bool = False,
    ):
        self.engine, self.store = engine, store
        self.input, self.print = input_fn, print_fn
        self._resolve_fn = resolve_fn
        self.interactive = interactive
        self.debug = debug
        self.farmer_id: Optional[str] = None
        self.field_id: Optional[str] = None
        self.location: Optional[dict[str, Any]] = None
        self.region_id: Optional[str] = None

    # -- setup -------------------------------------------------------------
    def _ask(self, prompt: str, default: str) -> str:
        if not self.interactive:
            return default
        answer = self.input(f"{prompt} [{default}]: ").strip()
        return answer or default

    def _resolve(self, place: str) -> dict:
        if self._resolve_fn is None:
            from location_resolver import resolve_location

            self._resolve_fn = resolve_location
        return self._resolve_fn(place)

    def choose_location(self, place: Optional[str] = None) -> dict[str, Any]:
        """Place name or 'lat, lon' -> location; Enter (or non-interactive) = default farm."""
        while True:
            if place is None:
                place = self._ask("Where is this field? Place name or 'lat, lon'", "default farm")
            if place in ("", "default farm"):
                return default_farm()
            result = self._resolve(place)
            if not result.get("found"):
                self.print(f"Could not find that place: {result.get('error')}")
                if not self.interactive:
                    self.print("Using the default farm location instead.")
                    return default_farm()
                place = None
                continue
            candidates = result.get("candidates") or []
            if result.get("ambiguous") and self.interactive:
                self.print("Several places match:")
                for i, c in enumerate(candidates, 1):
                    self.print(f"  {i}. {c['name']}")
                pick = self._ask("Which one? Number", "1")
                if pick.isdigit() and 1 <= int(pick) <= len(candidates):
                    return candidates[int(pick) - 1]
            return result

    def open_field(self, farmer: str, field: str, place: Optional[str] = None) -> bool:
        farmer_id, field_id = slug(farmer), make_field_id(farmer, field)
        stored = self.store.find_field(field_id)
        if stored is not None:
            if stored.farmer_id != farmer_id:  # cannot happen with prefixed ids; kept as a guard
                self.print("That field belongs to another farmer.")
                return False
            self.location = {"name": f"saved field ({stored.lat:.3f}, {stored.lon:.3f})",
                             "latitude": stored.lat, "longitude": stored.lon}
            self.region_id = stored.region_id
            self.print(f"Welcome back. Using the saved location of field '{field}'.")
        else:
            self.location = self.choose_location(place)
            self.region_id = region_id_for(self.location)
            self.print(f"New field '{field}' at {self.location['name']} "
                       f"({self.location['latitude']:.3f}, {self.location['longitude']:.3f}).")
        self.farmer_id, self.field_id = farmer_id, field_id
        return True

    def setup(self, farmer: Optional[str] = None, field: Optional[str] = None,
              place: Optional[str] = None) -> bool:
        farmer = farmer or self._ask("Farmer name or ID", "farmer1")
        field = field or self._ask("Field name", "main")
        return self.open_field(farmer, field, place)

    # -- turns -------------------------------------------------------------
    def ask(self, message: str) -> TurnResult:
        started = time.monotonic()
        result = self.engine.handle_turn(
            farmer_id=self.farmer_id,
            field_id=self.field_id,
            region_id=self.region_id,
            lat=self.location["latitude"],
            lon=self.location["longitude"],
            user_message=message,
        )
        self.print(f"\n{result.reply}\n")
        if self.debug:
            self.print_debug(result, time.monotonic() - started)
        return result

    def print_debug(self, result: TurnResult, seconds: float) -> None:
        gd = result.gate_decision
        self.print(f"  [debug] decision={result.decision_type} mode={gd.mode} time={seconds:.1f}s")
        self.print(f"  [debug] missing={gd.missing_slots or '-'}")
        rules = [f"{d.pair} {d.rule_id} ({d.severity})" for d in result.boundary_directives]
        self.print(f"  [debug] rules={rules or '-'}")
        llm = self.engine.llm_client
        for name in ("last_extraction_error", "last_advisory_error"):
            if getattr(llm, name, None):
                self.print(f"  [debug] {name}={getattr(llm, name)}")
        self.print("")

    def show_profile(self) -> None:
        region = self.store.load_region(self.region_id)
        farmer = self.store.load_farmer(self.farmer_id)
        field = self.store.load_field(self.farmer_id, self.field_id, self.region_id,
                                      self.location["latitude"], self.location["longitude"])
        context = self.store.merge_to_gate_state(region, farmer, field).to_compact_context()
        if not context["known"]:
            self.print("Nothing is known about this field yet.")
            return
        self.print("What I know about this farm (value, source):")
        for name, slot in context["known"].items():
            value = slot["value"]
            if isinstance(value, str) and len(value) > 90:
                value = value[:90] + "..."
            self.print(f"  {name}: {value}  ({slot['source']})")

    def run(self) -> None:
        self.print("Type your question. Commands: /profile, /switch, /debug, quit\n")
        while True:
            try:
                message = self.input("Farmer: ").strip()
            except (EOFError, KeyboardInterrupt):
                self.print("")
                return
            if not message:
                continue
            if message.lower() in QUIT_WORDS:
                return
            if message == "/profile":
                self.show_profile()
            elif message == "/switch":
                self.setup()
            elif message == "/debug":
                self.debug = not self.debug
                self.print(f"Debug {'on' if self.debug else 'off'}.")
            else:
                self.ask(message)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chatbot routed through the Contextual GATE kit.")
    parser.add_argument("--farmer", help="farmer name or ID")
    parser.add_argument("--field", help="field name")
    parser.add_argument("--place", help="field location for a new field: place name or 'lat, lon'")
    parser.add_argument("-q", "--question", action="append",
                        help="ask without the interactive chat (repeat for a scripted conversation)")
    parser.add_argument("--db", default=DEFAULT_DB, help=f"profile database (default {DEFAULT_DB})")
    parser.add_argument("--debug", action="store_true", help="show mode, missing facts and safety rules")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="  [warning] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    engine, store = build_engine(args.db)
    chat = GateChat(engine, store, interactive=not args.question, debug=args.debug)
    try:
        if not chat.setup(args.farmer, args.field, args.place):
            return
        if args.question:
            for q in args.question:
                chat.print(f"Farmer: {q}")
                chat.ask(q)
        else:
            chat.run()
    finally:
        store.close()


if __name__ == "__main__":
    main()
