"""
=============================================================
GATE TOOL — usual farm management practices for a crop × location
=============================================================

Runs the context part of the Contextual GATE framework (SKILL.md, sections
I-II: Levels 1-4) as a standalone step and returns the BASELINE MANAGEMENT
PROFILE: what ordinary farmers growing this crop at this location usually do
(land preparation and power source, sowing method, water, fertilizer, ...).

This is a regional prior, not a description of one farm: the chatbot shows it
to the farmer, who confirms or corrects it before any advice is given.

One LLM call per new crop × location (results are cached for the month), so
the same baseline is reused for follow-up questions and by other callers
(tool_agent.py, mcp_server.py, simulation scripts).

Usage:
  python gate_tool.py "Wheat" "Dang, Nepal"
=============================================================
"""

import json
import os
import sys
import threading
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_FILE = os.path.join(PROJECT_DIR, "SKILL.md")
# The part of SKILL.md this tool applies: context initialization + evidence discipline
SECTION_START = "# I. Hierarchical Context Initialization"
SECTION_END = "# III. The Four GATE Domains"


class Practice(BaseModel):
    topic: str = Field(description="Short practice name, e.g. 'Land preparation', 'Sowing', "
                                   "'Irrigation', 'Fertilizer', 'Weed control'.")
    usual_practice: str = Field(description="What most ordinary farmers here actually do, in plain words "
                                            "a farmer understands (at most ~20 words). Include the power "
                                            "source where it matters (own tractor, hired tractor, "
                                            "animals, hand labour).")
    common_alternative: Optional[str] = Field(
        default=None, description="Second common practice when a large share of farmers do it "
                                  "differently; otherwise null.")
    extension_advice: Optional[str] = Field(
        default=None, description="The official/extension recommendation, ONLY when it differs from "
                                  "the usual practice; otherwise null.")
    confidence: Literal["high", "medium", "low"] = Field(
        description="How sure you are that this is the usual practice in this specific area.")


class ManagementBaseline(BaseModel):
    production_system: str = Field(description="One sentence: the dominant production system for this "
                                               "crop here (water regime, rotation, farm type, input level).")
    season: str = Field(description="The growing season these practices are for (the season asked about, or "
                                    "else the next/current one for today's date) and its usual planting window.")
    practices: List[Practice] = Field(description="5-8 baseline practices, most decision-relevant first.")
    confirm_with_farmer: List["Assumption"] = Field(
        description="3-5 assumptions to show the farmer for a quick yes/no check: the practices most "
                    "likely to differ on an individual farm AND most likely to change advice. Always "
                    "include land preparation (power source) and sowing method.")


class Assumption(BaseModel):
    topic: str = Field(description="One or two words, e.g. 'Land preparation', 'Sowing', 'Water'.")
    assumption: str = Field(description="The usual practice in at most 8 plain words, e.g. "
                                        "'hired tractor, 2-3 passes' or 'broadcast by hand'.")


ManagementBaseline.model_rebuild()


INSTRUCTIONS = """You are the baseline module of the Contextual GATE framework for agricultural advisory.

Apply the framework sections below (Levels 1-4 and the evidence discipline) to build the
BASELINE MANAGEMENT PROFILE for the given crop and location: the production system and the
management practices of ORDINARY farmers who grow this crop there.

Rules:
- Describe common farmer practice (category 1 in Level 4), not extension recommendations or
  research-station / technically optimal practice. Put extension advice only in extension_advice.
- Use the dominant production system for this crop in this specific area, not the national
  average and not a high-performing farm. Do not default to high-input or to low-input assumptions.
- Always cover: land preparation and its power source (own tractor, hired tractor service,
  animals or hand labour), sowing or planting method, water (rainfed or irrigation source),
  and fertilizer/manure. Add the 1-4 other practices that matter most for this crop here
  (e.g. seed source/variety, weed control, pest and disease control, harvesting).
- Write usual_practice in plain words for a farmer. Do not cite sources, websites or statistics
  you are not sure of. Give ranges and rounded numbers only when you are fairly confident.
- If the crop or location is not specified, describe the dominant system for what is known and
  lower the confidence accordingly.
- If farmer details are given, they are facts about this farm: the baseline must agree with them.
- If a season is asked about (e.g. Kharif), describe practices for THAT season, not the one implied
  by today's date. Unless a year is given, it means the next time that season comes, counted from
  today's date (asked in December, 'Kharif' means next year's Kharif). Only when no season is given, use the current or next season for today's date.
- Practices are what farmers here usually do. Never state the current state of this farm or crop
  (e.g. not 'just transplanted' or 'crop is at tillering'); that is unknown.

# Contextual GATE framework (context sections)

"""

_cache: dict = {}
_cache_lock = threading.Lock()
_skill_text: Optional[str] = None


def _gate_sections() -> str:
    """SKILL.md sections I-II (context initialization); the whole file if the headings changed."""
    global _skill_text
    if _skill_text is None:
        with open(SKILL_FILE, encoding="utf-8") as f:
            text = f.read()
        start, end = text.find(SECTION_START), text.find(SECTION_END)
        _skill_text = text[start:end].strip() if 0 <= start < end else text
    return _skill_text


def _repair(args: dict) -> dict:
    """
    Fix tool arguments where the model sent JSON as a string, e.g. the whole answer stuffed
    into one field: {"practices": '{"production_system": ..., "practices": [...]}'}.
    """
    args = dict(args)
    for key, value in list(args.items()):
        if not (isinstance(value, str) and value.strip()[:1] in "{["):
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            continue
        if isinstance(parsed, dict) and set(parsed) & set(ManagementBaseline.model_fields):
            args.update(parsed)  # the whole object was nested inside this field
        else:
            args[key] = parsed
    return args


def _parse(response: dict) -> ManagementBaseline:
    """Structured output from an include_raw=True call, repairing malformed arguments."""
    if response.get("parsed") is not None:
        return response["parsed"]
    calls = getattr(response.get("raw"), "tool_calls", None) or []
    if not calls:
        raise ValueError(f"the model returned no baseline ({response.get('parsing_error')})")
    return ManagementBaseline.model_validate(_repair(calls[0]["args"]))


def get_management_baseline(crop: Optional[str], location: Optional[str],
                            latitude: Optional[float] = None, longitude: Optional[float] = None,
                            farmer_details: Optional[str] = None, season: Optional[str] = None) -> dict:
    """
    Usual management practices for crop × location from the Contextual GATE framework.
    Returns {"ok": True, "crop", "location", "production_system", "season", "practices": [...],
             "confirm_with_farmer": [{"topic", "assumption"}], "status", "cached"} or {"ok": False, "error"}.
    """
    from wsp_config import get_llm  # imported here so `import gate_tool` stays cheap

    crop = (crop or "").strip() or "not specified"
    location = (location or "").strip() or "not specified"
    today = datetime.now()
    key = (crop.lower(), location.lower(),
           None if latitude is None else round(latitude, 2),
           None if longitude is None else round(longitude, 2),
           (farmer_details or "").strip().lower(), (season or "").strip().lower(), f"{today:%Y-%m}")
    with _cache_lock:
        if key in _cache:
            return {**_cache[key], "cached": True}

    coords = (f" (lat {latitude}, lon {longitude})" if latitude is not None and longitude is not None else "")
    request = (f"Crop: {crop}\nLocation: {location}{coords}\n"
               f"Season asked about: {season.strip() if season else 'not specified'}\n"
               f"Today's date: {today:%Y-%m-%d}\n"
               f"Farmer details: {farmer_details.strip() if farmer_details else 'none given'}\n\n"
               "Build the baseline management profile.")
    llm = get_llm().with_structured_output(ManagementBaseline, method="function_calling", include_raw=True)
    messages = [("system", INSTRUCTIONS + _gate_sections()), ("human", request)]
    error = None
    for _ in range(2):  # one retry: the model occasionally returns malformed arguments
        try:
            result = _parse(llm.invoke(messages))
            break
        except Exception as e:
            error = e
    else:
        return {"ok": False, "error": f"GATE baseline failed: {type(error).__name__}: {str(error)[:300]}"}

    out = {"ok": True, "crop": crop, "location": location, "season_asked": season, **result.model_dump(),
           "status": "inferred regional prior (Contextual GATE Levels 1-4), not yet confirmed for this farm"}
    with _cache_lock:
        _cache[key] = out
    return {**out, "cached": False}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('usage: python gate_tool.py CROP "PLACE, COUNTRY"')
    print(json.dumps(get_management_baseline(sys.argv[1], sys.argv[2]), indent=2, ensure_ascii=False))
