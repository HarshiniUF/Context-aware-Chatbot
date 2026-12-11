"""Adapter interfaces to plug in your existing soil, weather, market, and LLM tools.

Replace the mock adapters below with thin wrappers around your actual tool functions
without rewriting your existing tool modules.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from gate.schema import StrictTurnExtraction, TurnExtraction

logger = logging.getLogger(__name__)

# Project root (Context-aware-Chatbot/), where soil_tool.py and the other real tools live
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SoilToolAdapter(Protocol):
    def get_soil_profile(self, lat: float, lon: float) -> dict[str, Any]:
        """Return normalized keys: texture, awc_mm_per_m, organic_matter_pct."""
        ...


class WeatherToolAdapter(Protocol):
    def get_seasonal_weather(
        self, lat: float, lon: float, planting_date: str | None = None
    ) -> dict[str, Any]:
        """Return normalized keys: seasonal_summary, next_7d_precip_mm, accumulated_gdd."""
        ...


class MarketToolAdapter(Protocol):
    def get_regional_prices(self, region_id: str) -> dict[str, Any]:
        """Return normalized regional input price summary."""
        ...


class LLMClientAdapter(Protocol):
    def extract_turn(
        self,
        system_prompt: str,
        user_message: str,
        conversation: list[dict[str, Any]] | None = None,
    ) -> TurnExtraction:
        """Pass 1: Structured JSON extraction of decision_type and newly stated facts.

        CHANGED (bug 2 fix): `conversation` holds the recent turns for this farmer x field
        (oldest first, keys: decision_type, mode, user_message, reply)."""
        ...

    def generate_advisory(self, system_prompt: str, user_payload: str) -> str:
        """Pass 2: Generate final advice strictly obeying locked mode and directives."""
        ...


# ---------------------------------------------------------------------------
# Mock / Reference Adapters (runnable out-of-the-box; swap with your real tools)
# ---------------------------------------------------------------------------


class MockSoilTool:
    """Reference soil tool adapter that counts calls to verify TTL caching."""

    def __init__(self, profiles_by_coord: dict[tuple[float, float], dict[str, Any]] | None = None):
        self.call_count = 0
        self.profiles_by_coord = profiles_by_coord or {}

    def get_soil_profile(self, lat: float, lon: float) -> dict[str, Any]:
        self.call_count += 1
        key = (round(lat, 2), round(lon, 2))
        if key in self.profiles_by_coord:
            return self.profiles_by_coord[key]
        # Default sandy soil profile for demo
        return {
            "texture": "loamy_sand",
            "awc_mm_per_m": 85.0,
            "organic_matter_pct": 1.2,
        }


class MockWeatherTool:
    """Reference seasonal weather tool adapter."""

    def __init__(self, next_7d_precip_mm: float = 42.0, accumulated_gdd: float = 680.0):
        self.call_count = 0
        self.next_7d_precip_mm = next_7d_precip_mm
        self.accumulated_gdd = accumulated_gdd

    def get_seasonal_weather(
        self, lat: float, lon: float, planting_date: str | None = None
    ) -> dict[str, Any]:
        self.call_count += 1
        return {
            "seasonal_summary": "Above-normal rainfall expected over next 30 days; warm nights.",
            "next_7d_precip_mm": self.next_7d_precip_mm,
            "accumulated_gdd": self.accumulated_gdd if planting_date else None,
        }


class MockMarketTool:
    """Reference regional market/input price adapter."""

    def __init__(self) -> None:
        self.call_count = 0

    def get_regional_prices(self, region_id: str) -> dict[str, Any]:
        self.call_count += 1
        return {
            "urea_status": "elevated_price",
            "compost_local_supply": "available",
            "region_id": region_id,
        }


class RuleBasedMockLLM:
    """Deterministic local LLM stub so the package & tests run with zero API keys.

    In production, replace with a 20-line wrapper calling Gemini / OpenAI / Anthropic
    with Structured Outputs (response_schema=TurnExtraction) for Pass 1.
    """

    def extract_turn(
        self,
        system_prompt: str,
        user_message: str,
        conversation: list[dict[str, Any]] | None = None,
    ) -> TurnExtraction:
        msg = user_message.lower()
        decision_type = "general_agronomy"
        if any(k in msg for k in ("nitrogen", "fertiliz", "urea", "side-dress", "nutrient", "compost")):
            decision_type = "nutrient_management"
        elif any(k in msg for k in ("irrigat", "water", "drip", "drought")):
            decision_type = "irrigation_scheduling"
        elif any(k in msg for k in ("plant", "sow", "seed", "variety", "cultivar")):
            decision_type = "planting_decision"
        elif any(k in msg for k in ("pest", "weed", "fung", "spray", "insect")):
            decision_type = "pest_management"
        elif any(k in msg for k in ("buy", "invest", "sensor", "equipment", "terrace", "agroforestry")):
            decision_type = "technology_adoption"

        extracted: dict[str, Any] = {}
        if "organic" in msg:
            extracted["production_regime"] = "organic"
        elif "conventional" in msg:
            extracted["production_regime"] = "conventional"
        if "corn" in msg or "maize" in msg:
            extracted["crop_species"] = "maize"
        elif "rice" in msg:
            extracted["crop_species"] = "rice"
        if "lease" in msg or "rent" in msg:
            extracted["land_tenure"] = "annual_lease"
        elif "own the land" in msg or "owned" in msg:
            extracted["land_tenure"] = "owned"
        if "landlord" in msg:
            extracted["decision_authority"] = "landlord_required"
        if "manual" in msg or "hand" in msg:
            extracted["equipment_access"] = "manual_only"
        elif "broadcast" in msg:
            extracted["equipment_access"] = "broadcast_only"
        elif "split-application" in msg or "side-dress rig" in msg:
            extracted["equipment_access"] = "owned_full"
        if "no cash" in msg or "zero cash" in msg or "cannot afford" in msg:
            extracted["cash_and_credit_access"] = "zero_cash_only"
        if "drudgery" in msg or "no extra weeding" in msg or "limited labor" in msg:
            extracted["labor_and_time_budget"] = "high_drudgery_sensitive"
        if "groundwater" in msg or "leach" in msg:
            extracted["stewardship_priority"] = "groundwater_protection"
        if "v6" in msg or "knee-high" in msg:
            extracted["crop_growth_stage"] = "V6_vegetative"

        # CHANGED (bug 2 fix): a statement (no "?") right after the assistant asked
        # follow-up questions is an answer, not a new question: keep the decision type
        last = (conversation or [])[-1:] or None
        if last and last[0].get("mode") == "stratify_and_elicit" and "?" not in msg:
            decision_type = last[0]["decision_type"]

        date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", msg)
        if date_match:
            extracted["planting_date"] = date_match.group(1)

        return TurnExtraction(
            decision_type=decision_type,
            decision_horizon="operational" if "this week" in msg or "today" in msg else "tactical",
            extracted_fields=extracted,
        )

    def generate_advisory(self, system_prompt: str, user_payload: str) -> str:
        payload = json.loads(user_payload)
        mode = payload["mode"]
        directives = payload["boundary_directives"]
        missing = payload["missing_slots"]
        known = payload["gate_context"]["known"]

        lines = [f"[MODE: {mode}]"]
        soil = known.get("soil_texture", {}).get("value", "unknown")
        rain = known.get("short_term_rain_mm", {}).get("value", "unknown")
        lines.append(f"Hydrated Ground & Temporal Context: soil={soil}, 7d_rain_mm={rain}.")

        if directives:
            lines.append("Enforced Cross-Domain Boundaries:")
            for d in directives:
                lines.append(f"- ({d['pair']}) {d['directive']}")

        if mode == "stratify_and_elicit":
            lines.append("Stratified Pathways (avoiding generic defaults):")
            lines.append("- Option A (Low-cash / low-labor pathway): Use split micro-dosing or locally available organic amendment timed after heavy rain.")
            lines.append("- Option B (Mechanized / capital-available pathway): Use precision split application or stabilized release source once field is trafficable.")
            if payload.get("elicitation_questions"):
                lines.append("Quick follow-up (max 2):")
                for q in payload["elicitation_questions"]:
                    lines.append(f"- {q}")
        else:
            regime = known.get("production_regime", {}).get("value", "standard")
            equip = known.get("equipment_access", {}).get("value", "available")
            lines.append(
                f"Tailored Recommendation for regime={regime}, equipment={equip}: "
                "Align timing after the forecast rain window and match application method to your operational capacity."
            )

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Real Adapters (wrap the project's existing tools)
# ---------------------------------------------------------------------------


def normalize_texture(texture: Any) -> str | None:
    """USDA texture name from the soil tool -> the kit's slug format.

    "Sandy Loam" -> "sandy_loam", "Loamy sand" -> "loamy_sand". The boundary rules
    (gate/boundaries.py) compare exact slugs, so un-normalized names would silently
    skip the G×T leaching rule.
    """
    if not isinstance(texture, str) or not texture.strip():
        return None
    return re.sub(r"[\s\-]+", "_", texture.strip().lower())


def estimate_awc_mm_per_m(
    sand_pct: float | None, clay_pct: float | None, organic_matter_pct: float | None
) -> float | None:
    """Available water capacity from texture + organic matter (Saxton & Rawls 2006).

    Used when the soil source has no measured water limits (iSDAsoil). Without a value
    the hydrator would treat available_water_cap as missing and call the soil tool on
    every turn.
    """
    if sand_pct is None or clay_pct is None or organic_matter_pct is None:
        return None
    s, c, om = sand_pct / 100.0, clay_pct / 100.0, organic_matter_pct
    wp_t = -0.024 * s + 0.487 * c + 0.006 * om + 0.005 * s * om - 0.013 * c * om + 0.068 * s * c + 0.031
    wilting_point = wp_t + (0.14 * wp_t - 0.02)
    fc_t = -0.251 * s + 0.195 * c + 0.011 * om + 0.006 * s * om - 0.027 * c * om + 0.452 * s * c + 0.299
    field_capacity = fc_t + (1.283 * fc_t**2 - 0.374 * fc_t - 0.015)
    awc = (field_capacity - wilting_point) * 1000.0
    return round(awc, 1) if awc > 0 else None


def _load_project_function(module_name: str, function_name: str) -> Callable[..., dict[str, Any]]:
    """Import a tool function from the project root (lazy, so the kit and its mock tests
    run without the project's tool dependencies installed)."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    module = __import__(module_name)
    return getattr(module, function_name)


def _load_project_soil_tool() -> Callable[..., dict[str, Any]]:
    return _load_project_function("soil_tool", "get_soil_profile")


class SoilAdapter:
    """Thin wrapper around the project's soil_tool.get_soil_profile.

    Sources: iSDAsoil in Africa (30 m), eGHR global profiles elsewhere (~10 km).
    Returns the kit's normalized keys (texture, awc_mm_per_m, organic_matter_pct) plus
    provenance keys (provider, awc_source, error) for logging. Never raises: on failure
    the values are None, so the slots stay unknown and the gatekeeper treats them as
    missing.
    """

    DEPTH = "0-20"  # topsoil: where fertilizer and early root uptake happen
    PROPERTIES = ["texture", "sand", "silt", "clay", "organic_carbon"]

    def __init__(self, soil_fn: Callable[..., dict[str, Any]] | None = None):
        # soil_fn is injectable for offline tests; default is the real soil tool
        self._soil_fn = soil_fn
        self.call_count = 0

    def get_soil_profile(self, lat: float, lon: float) -> dict[str, Any]:
        self.call_count += 1
        empty = {
            "texture": None,
            "awc_mm_per_m": None,
            "organic_matter_pct": None,
            "provider": None,
            "awc_source": None,
            "error": None,
        }
        try:
            soil_fn = self._soil_fn or _load_project_soil_tool()
            result = soil_fn(
                lat,
                lon,
                depths=[self.DEPTH],
                properties=self.PROPERTIES,
                include_soil_type=False,  # WRB soil type is slow (10-30 s) and unused by the kit
            )
        except Exception as e:  # import error, unexpected tool failure
            logger.warning("Soil tool failed at (%s, %s): %s", lat, lon, e)
            return {**empty, "error": f"soil tool failed: {e}"}

        if not result.get("ok"):
            logger.warning("Soil tool returned no data at (%s, %s): %s", lat, lon, result.get("error"))
            return {**empty, "error": result.get("error")}

        layer = (result.get("by_depth") or {}).get(self.DEPTH, {})
        organic_matter = layer.get("organic_matter_pct_est")

        awc = layer.get("available_water_mm_per_m")  # measured limits (eGHR only)
        awc_source = "soil_tool" if awc is not None else None
        if awc is None:
            awc = estimate_awc_mm_per_m(layer.get("sand_pct"), layer.get("clay_pct"), organic_matter)
            awc_source = "estimated_saxton_rawls_2006" if awc is not None else None

        return {
            "texture": normalize_texture(layer.get("texture_class")),
            "awc_mm_per_m": round(awc, 1) if awc is not None else None,
            "organic_matter_pct": organic_matter,
            "provider": (result.get("metadata") or {}).get("provider"),
            "awc_source": awc_source,
            "error": None,
        }


def daily_gdd(t_max: float, t_min: float, base_c: float = 10.0, cap_c: float = 30.0) -> float:
    """Growing degree days for one day, modified 10/30 °C method (standard for maize):
    temperatures are clipped to [base, cap] before averaging, so heat above 30 °C or
    cold nights below 10 °C don't count."""
    t_max_c = min(max(t_max, base_c), cap_c)
    t_min_c = min(max(t_min, base_c), cap_c)
    return max(0.0, (t_max_c + t_min_c) / 2.0 - base_c)


def summarize_seasonal(seasonal: dict[str, Any]) -> str | None:
    """One farmer-readable line from seasonal_forecast_tool output."""
    months = seasonal.get("months") or []
    if not months:
        return None
    parts = []
    for m in months:
        rain = m.get("precipitation", {})
        temp = m.get("temperature", {})
        pct = rain.get("percent_of_normal")
        rain_text = f"rain {rain.get('category')}" + (f" ({pct}% of normal)" if pct is not None else "")
        parts.append(f"{m.get('month_name')}: {rain_text}, temperature {temp.get('category')}")
    summary = "; ".join(parts)
    total = seasonal.get("season_total") or {}
    if total.get("category"):
        summary += f". Season rainfall overall: {total['category']}"
    return summary + " (ECMWF SEAS5, regional ~110 km outlook)."


class WeatherAdapter:
    """Thin wrapper combining the project's three weather tools:

    - next_7d_precip_mm: weather_forecast_tool.get_weather_forecast (7-day rain total)
    - seasonal_summary:  seasonal_forecast_tool.get_seasonal_forecast (3-month outlook)
    - accumulated_gdd:   historical_weather_tool.get_historical_weather, daily max/min
                         temperature from planting_date to yesterday (only when
                         planting_date is known)

    Never raises: a failed part comes back as None (its slot stays unknown) and the
    reason is listed in "errors".
    """

    HISTORY_CHUNK_DAYS = 62  # the historical tool returns daily values only up to 62 days
    MAX_SEASON_DAYS = 366

    def __init__(
        self,
        forecast_fn: Callable[..., dict[str, Any]] | None = None,
        seasonal_fn: Callable[..., dict[str, Any]] | None = None,
        history_fn: Callable[..., dict[str, Any]] | None = None,
        today_fn: Callable[[], date] | None = None,
        gdd_base_c: float = 10.0,
        gdd_cap_c: float = 30.0,
    ):
        # All tool functions are injectable for offline tests; defaults are the real tools
        self._forecast_fn = forecast_fn
        self._seasonal_fn = seasonal_fn
        self._history_fn = history_fn
        self._today_fn = today_fn or (lambda: datetime.now(timezone.utc).date())
        self.gdd_base_c = gdd_base_c
        self.gdd_cap_c = gdd_cap_c
        self.call_count = 0

    def get_seasonal_weather(
        self, lat: float, lon: float, planting_date: str | None = None
    ) -> dict[str, Any]:
        self.call_count += 1
        errors: dict[str, str] = {}
        rain = self._next_7d_rain(lat, lon, errors)
        seasonal = self._seasonal_summary(lat, lon, errors)
        gdd, gdd_info = self._accumulated_gdd(lat, lon, planting_date, errors)
        if errors:
            logger.warning("Weather data incomplete at (%s, %s): %s", lat, lon, errors)
        return {
            "seasonal_summary": seasonal,
            "next_7d_precip_mm": rain,
            "accumulated_gdd": gdd,
            "gdd_info": gdd_info,
            "errors": errors,
        }

    # -- 7-day rain ---------------------------------------------------------
    def _next_7d_rain(self, lat: float, lon: float, errors: dict[str, str]) -> float | None:
        try:
            fn = self._forecast_fn or _load_project_function("weather_forecast_tool", "get_weather_forecast")
            result = fn(lat, lon, horizon_days=7, variables=["precipitation"])
        except Exception as e:
            errors["next_7d_precip_mm"] = f"forecast tool failed: {e}"
            return None
        if not result.get("ok"):
            errors["next_7d_precip_mm"] = str(result.get("error"))
            return None
        total = ((result.get("summary") or {}).get("precipitation") or {}).get("total")
        if total is None:
            errors["next_7d_precip_mm"] = "forecast has no precipitation data"
            return None
        return round(float(total), 1)

    # -- seasonal outlook ---------------------------------------------------
    def _seasonal_summary(self, lat: float, lon: float, errors: dict[str, str]) -> str | None:
        try:
            fn = self._seasonal_fn or _load_project_function("seasonal_forecast_tool", "get_seasonal_forecast")
            result = fn(lat, lon, months_ahead=3)
        except Exception as e:
            errors["seasonal_summary"] = f"seasonal tool failed: {e}"
            return None
        if not result.get("ok"):
            errors["seasonal_summary"] = str(result.get("error"))
            return None
        summary = summarize_seasonal(result)
        if summary is None:
            errors["seasonal_summary"] = "seasonal forecast has no months"
        return summary

    # -- growing degree days ------------------------------------------------
    def _accumulated_gdd(
        self, lat: float, lon: float, planting_date: str | None, errors: dict[str, str]
    ) -> tuple[float | None, dict[str, Any] | None]:
        if not planting_date:
            return None, None
        try:
            planted = datetime.strptime(str(planting_date), "%Y-%m-%d").date()
        except ValueError:
            errors["accumulated_gdd"] = f"planting_date '{planting_date}' is not YYYY-MM-DD"
            return None, None
        today = self._today_fn()
        if planted > today:
            errors["accumulated_gdd"] = f"planting_date {planted} is in the future"
            return None, None
        if (today - planted).days > self.MAX_SEASON_DAYS:
            errors["accumulated_gdd"] = f"planting_date {planted} is more than a season ago"
            return None, None
        yesterday = today - timedelta(days=1)
        if planted > yesterday:  # planted today: nothing accumulated yet
            return 0.0, {"from": str(planted), "to": str(planted), "days_used": 0, "days_missing": 0}

        try:
            fn = self._history_fn or _load_project_function("historical_weather_tool", "get_historical_weather")
        except Exception as e:
            errors["accumulated_gdd"] = f"historical weather tool failed: {e}"
            return None, None

        total, used, missing = 0.0, 0, 0
        chunk_start = planted
        while chunk_start <= yesterday:
            chunk_end = min(chunk_start + timedelta(days=self.HISTORY_CHUNK_DAYS - 1), yesterday)
            try:
                result = fn(
                    lat,
                    lon,
                    chunk_start.isoformat(),
                    chunk_end.isoformat(),
                    variables=["temperature_max", "temperature_min"],
                    compare_to_normal=False,
                )
            except Exception as e:
                errors["accumulated_gdd"] = f"historical weather tool failed: {e}"
                return None, None
            if not result.get("ok"):
                errors["accumulated_gdd"] = str(result.get("error"))
                return None, None
            for row in result.get("daily") or []:
                t_max, t_min = row.get("temperature_max"), row.get("temperature_min")
                if t_max is None or t_min is None:
                    missing += 1
                    continue
                total += daily_gdd(t_max, t_min, self.gdd_base_c, self.gdd_cap_c)
                used += 1
            chunk_start = chunk_end + timedelta(days=1)

        expected = (yesterday - planted).days + 1
        missing += max(0, expected - used - missing)
        if used == 0 or missing > 0.1 * expected:  # too many gaps -> stage would be wrong
            errors["accumulated_gdd"] = f"temperature missing on {missing} of {expected} days"
            return None, None
        # Fill the few missing days with the average so the sum isn't biased low
        total += missing * (total / used)
        info = {
            "from": str(planted),
            "to": str(yesterday),
            "days_used": used,
            "days_missing": missing,
            "method": f"modified {self.gdd_base_c:g}/{self.gdd_cap_c:g} °C, ERA5 reanalysis",
        }
        return round(total, 1), info


def _format_conversation(conversation: list[dict[str, Any]] | None, max_reply_chars: int = 600) -> str:
    if not conversation:
        return "(no earlier turns)"
    lines = []
    for t in conversation:
        reply = t.get("reply") or ""
        if len(reply) > max_reply_chars:
            reply = reply[:max_reply_chars] + " ..."
        lines.append(
            f"[decision_type={t.get('decision_type')}, mode={t.get('mode')}]\n"
            f"Farmer: {t.get('user_message')}\nAssistant: {reply}"
        )
    return "\n\n".join(lines)


class NaviGatorLLM:
    """Thin wrapper around the project's LLM client (wsp_config.get_llm: NaviGator,
    OpenAI-compatible, model from LLM_MODEL).

    Pass 1 uses structured output with StrictTurnExtraction (fixed vocabularies), the same
    function-calling approach as gate_tool.py, with one retry. If extraction still fails it
    returns no facts and keeps the previous decision type: nothing is guessed.
    Pass 2 is a plain chat call; `extra_instructions` (e.g. the farmer-facing answer format
    from tool_agent.py) is appended to the kit's synthesis prompt.
    """

    FALLBACK_REPLY = (
        "Sorry, I could not prepare advice right now because the AI service did not respond. "
        "Please try again in a moment."
    )

    def __init__(
        self,
        llm: Any | None = None,
        extra_instructions: str | None = None,
        today_fn: Callable[[], date] | None = None,
        retries: int = 1,
    ):
        # llm is injectable for offline tests; default is wsp_config.get_llm()
        self._llm = llm
        self.extra_instructions = extra_instructions
        self._today_fn = today_fn or (lambda: datetime.now(timezone.utc).date())
        self.retries = retries
        self.last_extraction_error: str | None = None
        self.last_advisory_error: str | None = None

    def _base_llm(self) -> Any:
        if self._llm is None:
            self._llm = _load_project_function("wsp_config", "get_llm")()
        return self._llm

    # -- Pass 1 ---------------------------------------------------------------
    def extract_turn(
        self,
        system_prompt: str,
        user_message: str,
        conversation: list[dict[str, Any]] | None = None,
    ) -> TurnExtraction:
        previous_type = conversation[-1]["decision_type"] if conversation else None
        human = (
            f"Today's date: {self._today_fn().isoformat()}\n\n"
            f"Recent conversation (oldest first):\n{_format_conversation(conversation)}\n\n"
            f"Previous decision_type: {previous_type or 'none'}\n\n"
            f"CURRENT message from the farmer:\n{user_message}"
        )
        messages = [("system", system_prompt), ("human", human)]
        self.last_extraction_error = None
        error: Exception | None = None
        for _ in range(1 + self.retries):
            try:
                structured = self._base_llm().with_structured_output(
                    StrictTurnExtraction, method="function_calling", include_raw=True
                )
                response = structured.invoke(messages)
                parsed = response.get("parsed")
                if parsed is None:
                    raise ValueError(f"no valid extraction: {response.get('parsing_error')}")
                return parsed.to_turn_extraction()
            except Exception as e:  # invalid value, network, malformed tool call
                error = e
        self.last_extraction_error = f"{type(error).__name__}: {str(error)[:300]}"
        logger.warning("Extraction failed, no facts extracted this turn: %s", self.last_extraction_error)
        return TurnExtraction(decision_type=previous_type or "general_agronomy", extracted_fields={})

    # -- Pass 2 ---------------------------------------------------------------
    def generate_advisory(self, system_prompt: str, user_payload: str) -> str:
        system = system_prompt + (f"\n\n{self.extra_instructions}" if self.extra_instructions else "")
        messages = [("system", system), ("human", user_payload)]
        self.last_advisory_error = None
        error: Exception | None = None
        for _ in range(1 + self.retries):
            try:
                content = self._base_llm().invoke(messages).content
                if isinstance(content, list):  # some providers return content blocks
                    content = "".join(
                        b.get("text", "") if isinstance(b, dict) else str(b) for b in content
                    )
                if content and content.strip():
                    return content.strip()
                raise ValueError("empty reply")
            except Exception as e:
                error = e
        self.last_advisory_error = f"{type(error).__name__}: {str(error)[:300]}"
        logger.warning("Advisory generation failed: %s", self.last_advisory_error)
        return self.FALLBACK_REPLY
