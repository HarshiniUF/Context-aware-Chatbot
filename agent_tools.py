"""
=============================================================
AGENT TOOLS — single definition of the agro-context tools
=============================================================

Each tool is a plain function whose signature (types + Field descriptions)
IS the input schema, and whose TOOL_DESCRIPTIONS entry is what the LLM reads.
Both consumers build from this file, so they always match:

  mcp_server.py  → registers them on an MCP server (MCPServer.add_tool)
  tool_agent.py  → binds them to the LLM as LangChain tools (local mode)

get_management_baseline (the Contextual GATE tool) is different: tool_agent.py
calls it itself before EVERY question instead of offering it to the LLM, so it
can never be skipped. It is still registered here so the MCP server and other
apps can reuse it.

All tools return a JSON-serializable dict and never raise on bad data
(they return {"ok": False, "error": ...} / {"found": False, "error": ...}).
=============================================================
"""

from datetime import datetime
from typing import Annotated, Any, List, Literal, Optional, get_args
from zoneinfo import ZoneInfo

from pydantic import Field

from historical_weather_tool import get_historical_weather as _get_historical_weather
from gate_tool import get_management_baseline as _get_management_baseline
from location_resolver import resolve_location as _resolve_location
from seasonal_forecast_tool import get_seasonal_forecast as _get_seasonal_forecast
from soil_tool import get_soil_profile as _get_soil_profile
from weather_forecast_tool import get_weather_forecast as _get_weather_forecast
from web_search_tool import DEFAULT_MAX_RESULTS, MAX_QUERIES, web_search_many as _web_search_many

WeatherVariable = Literal[
    "precipitation", "precipitation_probability", "precipitation_hours",
    "temperature_max", "temperature_min", "temperature_mean", "et0",
    "relative_humidity_mean", "wind_speed_max", "wind_gusts_max",
    "solar_radiation", "sunshine_duration", "soil_moisture_0_7cm",
]
HistoricalVariable = Literal[
    "precipitation", "precipitation_hours", "temperature_max", "temperature_min",
    "temperature_mean", "et0", "relative_humidity_mean", "wind_speed_max", "wind_gusts_max",
    "solar_radiation", "sunshine_duration", "soil_moisture_0_7cm",
]
SoilProperty = Literal[
    "organic_carbon", "total_carbon", "nitrogen", "ph", "sand", "silt", "clay",
    "texture", "cec", "bulk_density", "stone_content", "bedrock_depth",
    "phosphorus", "potassium", "calcium", "magnesium", "sulphur", "zinc",
    "iron", "aluminium", "fertility_constraints", "slope",
]
SoilDepth = Literal["0-20", "20-50"]

Latitude = Annotated[float, Field(ge=-90, le=90, description="Latitude in decimal degrees.")]
Longitude = Annotated[float, Field(ge=-180, le=180, description="Longitude in decimal degrees.")]


def local_today(timezone: Optional[str]) -> Optional[dict]:
    """Today's date, weekday and time at a location, so 'today'/'tomorrow' match the farm's calendar."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:  # missing or unknown timezone name
        return None
    return {"date": f"{now:%Y-%m-%d}", "weekday": f"{now:%A}", "time": f"{now:%H:%M}", "timezone": timezone}


# ─────────────────────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────────────────────
def resolve_location(
    place: Annotated[Optional[str], Field(
        description="Place name, e.g. 'Kitale, Kenya' or 'Kaolack, Senegal'. "
                    "Add region/country after commas to narrow the match.")] = None,
    latitude: Annotated[Optional[float], Field(
        ge=-90, le=90, description="Latitude, only if the farmer gave coordinates.")] = None,
    longitude: Annotated[Optional[float], Field(
        ge=-180, le=180, description="Longitude, only if the farmer gave coordinates.")] = None,
) -> dict[str, Any]:
    result = _resolve_location(place, latitude, longitude)
    if result.get("found") and local_today(result.get("timezone")):
        result["local_today"] = local_today(result["timezone"])
    return result


def get_weather_forecast(
    latitude: Latitude,
    longitude: Longitude,
    horizon_days: Annotated[int, Field(ge=1, le=16, description="Number of days to return (1-16).")] = 7,
    variables: Annotated[Optional[List[WeatherVariable]], Field(
        description="Daily variables to return. Default: precipitation, precipitation_probability, "
                    "temperature_max, temperature_min, et0.")] = None,
    start_date: Annotated[Optional[str], Field(
        description="First day as YYYY-MM-DD. Default: today at the location. "
                    "For what the weather was on past days, use get_historical_weather.")] = None,
) -> dict[str, Any]:
    return _get_weather_forecast(latitude, longitude, horizon_days=horizon_days,
                                 variables=variables, start_date=start_date)


def get_historical_weather(
    latitude: Latitude,
    longitude: Longitude,
    start_date: Annotated[str, Field(description="First day as YYYY-MM-DD (1940-01-02 or later).")],
    end_date: Annotated[Optional[str], Field(
        description="Last day as YYYY-MM-DD, before today. Default: start_date (a single day). "
                    "Up to ~10 years per call.")] = None,
    variables: Annotated[Optional[List[HistoricalVariable]], Field(
        description="Daily variables to return. Default: precipitation, temperature_max, "
                    "temperature_min, et0.")] = None,
    compare_to_normal: Annotated[bool, Field(
        description="Compare the period's rain and temperature with the 1991-2020 normal for the same "
                    "calendar days (periods up to 366 days).")] = True,
) -> dict[str, Any]:
    return _get_historical_weather(latitude, longitude, start_date, end_date=end_date,
                                   variables=variables, compare_to_normal=compare_to_normal)


def get_seasonal_forecast(
    latitude: Latitude,
    longitude: Longitude,
    months_ahead: Annotated[int, Field(
        ge=1, le=6, description="Number of months to return, starting with the current month (1-6).")] = 3,
) -> dict[str, Any]:
    return _get_seasonal_forecast(latitude, longitude, months_ahead=months_ahead)


def get_soil_profile(
    latitude: Latitude,
    longitude: Longitude,
    depths: Annotated[Optional[List[SoilDepth]], Field(
        description="Soil depths in cm. Only '0-20' and '20-50' exist. Default: ['0-20'].")] = None,
    # Plain strings, not the SoilProperty Literal: one unsupported name (e.g. "drainage") must not
    # fail schema validation for the whole call; soil_tool reports it in property_errors instead
    properties: Annotated[Optional[List[str]], Field(
        description="Soil properties to return, from: " + ", ".join(get_args(SoilProperty)) + ". "
                    "Default: texture, sand, silt, clay, organic_carbon, fertility_constraints. "
                    "Other names are not available and come back in property_errors.")] = None,
) -> dict[str, Any]:
    # The SoilGrids WRB soil-type lookup is slow (10-60 s) and often times out, so it is skipped here
    return _get_soil_profile(latitude, longitude, depths=depths, properties=properties,
                             include_soil_type=False)


def web_search(
    queries: Annotated[List[str], Field(
        min_length=1, max_length=MAX_QUERIES,
        description=f"1-{MAX_QUERIES} search queries, run in parallel. Put every query the question "
                    "needs in this one call (e.g. price + outlook, or two wordings of the same topic) "
                    "instead of searching again later. Each query in plain words, specific about crop, "
                    "place and topic, e.g. 'maize wholesale price Techiman Ghana November 2026'. Use "
                    "general terms only: never include the farmer's name, phone number or other "
                    "personal details.")],
    max_results: Annotated[int, Field(ge=1, le=8, description="Web results per query (1-8).")] = DEFAULT_MAX_RESULTS,
    recency_days: Annotated[Optional[int], Field(
        ge=1, le=3650, description="Only return pages from roughly the last N days. Use it for "
                                   "prices, news and outbreaks (e.g. 30); leave empty for stable "
                                   "agronomy guidance.")] = None,
) -> dict[str, Any]:
    return _web_search_many(queries, max_results=max_results, recency_days=recency_days)


def get_management_baseline(
    crop: Annotated[Optional[str], Field(
        description="Crop or cropping system, e.g. 'Wheat'. Empty if not known.")] = None,
    location: Annotated[Optional[str], Field(
        description="Place name, as specific as known, e.g. 'Dang, Lumbini Province, Nepal'.")] = None,
    latitude: Annotated[Optional[float], Field(ge=-90, le=90, description="Latitude, if known.")] = None,
    longitude: Annotated[Optional[float], Field(ge=-180, le=180, description="Longitude, if known.")] = None,
    farmer_details: Annotated[Optional[str], Field(
        description="What the farmer already said about their own farm (e.g. 'broadcasts seed, hires "
                    "a tractor'); the baseline is made to agree with it.")] = None,
    season: Annotated[Optional[str], Field(
        description="The season the farmer asked about, e.g. 'Kharif' or 'next June'. Empty to use the "
                    "current or next season for today's date.")] = None,
) -> dict[str, Any]:
    return _get_management_baseline(crop, location, latitude=latitude, longitude=longitude,
                                    farmer_details=farmer_details, season=season)


# ─────────────────────────────────────────────────────────────
# DESCRIPTIONS (what the LLM reads when deciding which tool to call)
# ─────────────────────────────────────────────────────────────
TOOL_DESCRIPTIONS = {
    "resolve_location":
        "Convert a place name or farm coordinates into latitude, longitude, timezone and location "
        "precision (country / state / district / town / exact point). Reports when a name is "
        "ambiguous and lists the candidate places. local_today gives today's date and weekday at "
        "that place.",
    "get_weather_forecast":
        "Daily weather forecast for a location from Open-Meteo: today and up to 16 days ahead. "
        "Variables include rain, rain probability, temperature, reference evapotranspiration (ET0), "
        "humidity, wind, solar radiation and topsoil moisture. Returns daily values, units and a "
        "per-variable summary. Covers only the next 16 days; for later periods it has no data. For past "
        "days (what the weather was) use get_historical_weather.",
    "get_historical_weather":
        "Observed past weather for a location (ERA5 reanalysis via Open-Meteo), any period from 1940 "
        "up to yesterday: rain, temperature, ET0, humidity, wind, solar radiation, topsoil moisture. "
        "Periods up to 62 days return daily values, longer ones monthly totals. Also compares the "
        "period's rain and temperature with the 1991-2020 normal for the same calendar days (percent "
        "of normal, wetter/drier/near-normal, how many of the 30 years were drier). Use it for 'how "
        "much rain fell', 'was this season dry', 'what is normal rainfall here in October', and to "
        "check recent rain before advice on planting, fertilizer or spraying.",
    "get_seasonal_forecast":
        "Seasonal outlook from ECMWF SEAS5: monthly rainfall and temperature for the coming months "
        "(up to about 5-6), each compared with the normal climate for that month (percent of normal "
        "rainfall, temperature anomaly, and a wetter/drier/near-normal category). Coarse 1° (~110 km) "
        "regional outlook. It covers ONLY the current month and about the next 4 months (the result's "
        "covers_months says which): it says nothing about later months, so do not call it for a season "
        "that starts after that (e.g. asked in December about June planting). The first call after a "
        "new monthly forecast may take about a minute.",
    "get_soil_profile":
        "Soil properties for any location, at 0-20 and/or 20-50 cm. The farmer's 'soil type' is the "
        "texture class (e.g. sandy loam, clay). In Africa from iSDAsoil (30 m "
        "resolution): texture, sand/silt/clay, organic carbon, pH, nitrogen, extractable nutrients (P, "
        "K, Ca, Mg, S, Zn, Fe, Al), CEC, bulk density, stoniness, bedrock depth, slope and fertility "
        "constraints, with 90% uncertainty ranges. Outside Africa (or where iSDAsoil has no data) it "
        "falls back to GHR global soil profiles (~10 km): texture, sand/silt/clay, organic carbon, pH, "
        "nitrogen, CEC, bulk density, plus wilting point, field capacity and available water; the "
        "nutrients, bedrock depth, slope and fertility constraints are not available there "
        "(property_errors). metadata.provider says which source answered. These are static soil "
        "properties; for current soil moisture use get_weather_forecast or get_historical_weather (soil_moisture_0_7cm).",
    "web_search":
        "Search the internet with one or more queries at once and return the top pages (query, "
        "title, URL, publication date when known, and page text). Use it for information the other tools do not have: crop and input "
        "prices, pest and disease outbreaks, recommended varieties, local fertilizer and planting "
        "guidance from extension services, government programs and subsidies, and recent news "
        "(floods, shortages, policy). Do NOT use it for weather or soil values; the weather, "
        "seasonal and soil tools are the source for those. Not needed for greetings or questions "
        "you can answer well from general agronomy knowledge.",
    "get_management_baseline":
        "Contextual GATE baseline: the usual management practices of ordinary farmers for a crop at a "
        "location (production system, season, land preparation and power source such as own or hired "
        "tractor, sowing method, water, fertilizer, and other key practices), each with a common "
        "alternative, the extension advice when it differs, and a confidence level, plus 3-5 short "
        "assumptions to confirm with the farmer (confirm_with_farmer). It is a regional prior, not facts about one farm: confirm "
        "it with the farmer before advising. Cached per crop × location for the month.",
}

TOOL_FUNCTIONS = {
    "resolve_location": resolve_location,
    "get_weather_forecast": get_weather_forecast,
    "get_historical_weather": get_historical_weather,
    "get_seasonal_forecast": get_seasonal_forecast,
    "get_soil_profile": get_soil_profile,
    "web_search": web_search,
    "get_management_baseline": get_management_baseline,
}

# Called by tool_agent.py before every question, never offered to the LLM
GATE_TOOL = "get_management_baseline"
