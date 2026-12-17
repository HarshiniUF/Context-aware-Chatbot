# WSP Contextual Agricultural Chatbot

A context-driven agricultural advisory system. It synthesizes weather, soil, and farmer
context to answer farmer questions — but the design principle is that all that context is
used to *calibrate* the advice, never *cited* in it. The farmer gets expert-sounding,
specific recommendations, not a data report.

---

## Quick Start

Requires Python 3.10+.

**1. Clone and install**
```bash
git clone https://github.com/HarshiniUF/Context-aware-Chatbot.git
cd Context-aware-Chatbot
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add the `.env` file**

Place the `.env` file (API keys, shared separately — never committed) in the main project
folder, next to `README.md`:
```
Context-aware-Chatbot/
├── .env          ← here
├── README.md
├── gate_chat.py
└── ...
```
The keys it must contain are listed in section 6.

**3. Run**
```bash
python gate_chat.py        # Contextual GATE chatbot
python tool_agent.py       # tool-calling agent
```

Soil data outside Africa needs the local eGHR files (~4 GB, not in the repo; see section 6).

---

## 1. Chatbots in This Repo

| Chatbot | Script | Approach |
|---|---|---|
| A | `simple_context_chatbot.py` | Baseline: location + crop + date only, no data |
| B | `wsp_unified_forecast.py` | Fixed pipeline: fetch all weather + soil into one prompt |
| C | `tool_agent.py` | Tool-calling agent: the LLM picks the tools |
| D | `gate_chat.py` | Contextual GATE kit: gatekeeper, safety rules, farmer memory |

`compare_approaches.py` runs the same questions through all four and writes a report
to `test_results/` (see below).

### `gate_chat.py` — Contextual GATE chatbot
Every message goes through `GateOrchestrator.handle_turn()` in
`contextual_gate_kit/gate/`: load the farmer/field profile → LLM extracts facts → soil
and weather tools (only when missing or expired) → gatekeeper (tailored answer, or
options + at most 2 questions) → cross-domain safety rules → LLM writes the answer →
new facts are saved. Profiles live in a local SQLite file (`farm_profiles.db`,
gitignored). Design of the kit: [`contextual_gate_kit/README.md`](./contextual_gate_kit/README.md).

```bash
python gate_chat.py                                   # interactive chat
python gate_chat.py --farmer ama --field north --place "Techiman, Ghana"
python gate_chat.py -q "Should I put fertilizer on my maize this week?"
python gate_chat.py --debug                           # show mode, rules, missing facts
python -m unittest discover -s contextual_gate_kit/tests -v
```

### `tool_agent.py` — Tool-calling agent (Docker default)
The LLM decides which tools to call for each question: location lookup, daily weather
forecast, past weather, seasonal outlook, soil and internet search (all defined in
`agent_tools.py`, also served over MCP by `mcp_server.py`). The farmer confirms the
location and crop before weather/soil tools run.

```bash
python tool_agent.py                     # interactive chat
python tool_agent.py -q "Should I spray my maize tomorrow?"
python tool_agent.py --test              # test question set → report in test_results/
python tool_agent.py --mcp               # call the tools through the MCP server
python tool_agent.py --web off           # no internet search (default: auto)
python tool_agent.py --web always        # search the internet for every question
python tool_agent.py --stream            # print the answer while it is generated
```

The `--test` report records each question's timing: total time, time until the first
words appear (with `--stream`), and LLM vs tool time per round.

Internet search (`web_search_tool.py`) is used for facts the other tools don't have:
prices, pest and disease outbreaks, varieties, subsidies and local guidance, and news.
It never supplies weather or soil numbers. It uses Tavily when `TAVILY_API_KEY` is set,
otherwise the free `ddgs` metasearch (less reliable; often returns nothing for long queries).
One `web_search` call takes up to 4 queries and runs them in parallel; results are cached
in memory (1 h for recent prices/news, 24 h otherwise) and trimmed to keep prompts short.

### `wsp_unified_forecast.py` — Main chatbot (run this)
Full GATE-context pipeline: farmer profile + soil (iSDAsoil) + daily forecast (Open-Meteo)
+ seasonal forecast (ECMWF SEAS5), all synthesized through `UNIFIED_PROMPT` in `wsp_config.py`.

```bash
python wsp_unified_forecast.py            # interactive chat
python wsp_unified_forecast.py demo       # sample questions, no input needed
python wsp_unified_forecast.py --single   # daily forecast only (no seasonal)
```

### `simple_context_chatbot.py` — Minimal chatbot
Uses only **location, crop, and date** — nothing else. No soil, no weather. The prompt
(`SIMPLE_PROMPT` in that file) explicitly instructs the LLM *not* to reference soil or
weather, since none is provided. Useful for quick, lightweight Q&A or as a baseline to
compare against the full context-driven answers.

```bash
python simple_context_chatbot.py
```

### `compare_approaches.py` — Side-by-side evaluation
Runs the same questions through A–D one after the other (same forecasts, same LLM) and
writes `test_results/comparison_<timestamp>.md` (answers, timings, word counts, tools,
GATE decisions, blank 0–2 scoring sheet) and a `.json` with the raw records.

```bash
python compare_approaches.py                    # all 10 questions, all approaches (~40 min)
python compare_approaches.py --only 1,6,9       # some questions
python compare_approaches.py --approaches C,D   # some approaches
```

---

## 2. Core Design Principle: Context Shapes, Never Cites

`UNIFIED_PROMPT` (in `wsp_config.py`) is built around one rule: every context
dimension — soil pH/texture, seasonal outlook, daily rain timing, growth stage — must be
internalized during reasoning, but **none of it may appear in the final answer**. No soil
values, no forecast dates, no mm figures, no seasonal categories, no provider names, no
coordinates.

The pipeline still does the full reasoning (crop growth-stage inference, cross-context
conflict resolution, risk prioritization) — it just expresses the result as direct
agronomic advice ("apply 30–40 kg N/ha, banded near the row") instead of a citation
("because soil nitrogen is low and rain is forecast for June 22").

If you're modifying the prompt, the two enforcement points are:
- **STEP 6 (Context Internalization Check)** — the explicit pre-write filter
- **RESPONSE RULES** (`✗` entries) — the hard prohibitions and banned phrases

---

## 3. Date Handling: Today vs. Scenario Questions

- If the question names a date/season ("middle of June", "next planting season") →
  `date_source: "user_explicit"`, and that date becomes the operating context.
- If no date is mentioned → defaults to today (`date_source: "default_today"`).
- **Live weather/soil fetches only run when the resolved date equals today.** For any
  other date, provider calls are skipped and the LLM reasons from soil + farmer context
  only (no live forecast data exists for a future/past date anyway).

Crop and date are both extracted via LLM (`extract_crop_and_date_json()` in
`wsp_config.py`), with regex fallback if the LLM call fails.

---

## 4. Context Sources

| Source | Provider | What it supplies | Module |
|---|---|---|---|
| Daily forecast | Open-Meteo (free, ~1km, 1–16 days) | Rain timing, peak/total rainfall | `wsp1_openmeteo.py` |
| Seasonal forecast | ECMWF SEAS5 via Copernicus CDS | Tercile probabilities, monthly rainfall category | inline in `wsp_unified_forecast.py` (`fetch_seasonal_forecast`) |
| Soil | iSDAsoil API (Africa, 30m resolution) | Organic carbon, N, pH, texture, risk flags | `wsp_soil_isda.py`, `wsp_soil_integration.py` |
| Soil (agent tool, global) | iSDAsoil in Africa; eGHR global DSSAT profiles (ISRIC SoilGrids + HC27, ~10 km) elsewhere or when iSDAsoil has no data | Texture, sand/silt/clay, pH, CEC, bulk density, wilting point / field capacity / available water (eGHR); + nutrients, bedrock, slope, FCC (iSDAsoil only) | `soil_tool.py` |
| Farmer profile | User input / hardcoded defaults | Crop, scale, region | `wsp_unified_forecast.py` |
| Internet search (agent tool) | Tavily (needs key); `ddgs` (Bing/DuckDuckGo, no key) as fallback | Prices, pests and diseases, varieties, programs and subsidies, local guidance, news | `web_search_tool.py` |

**Note:** `DAILY_FORECAST_WSP` and `SEASONAL_FORECAST_WSP` in `wsp_config.py` also list
`chirps`, `noaacpc`, `iri` as options — these prototype modules live in `other_WSP/`, not
the project root, so they won't import as-is. Only `openmeteo` (daily) and `ecmwf`
(seasonal) are wired up and runnable in this directory.

For ECMWF specifically: when used as the **seasonal** provider, `wsp_unified_forecast.py`
calls Copernicus CDS directly (its own inline `cdsapi` logic) rather than going through
`wsp3_ecmwf.py`. `wsp3_ecmwf.py` is only invoked if `DAILY_FORECAST_WSP = "ecmwf"`.

---

## 5. LLM Models

Two different models are used for two different jobs, both via the NaviGator API
(`wsp_config.py` → `get_llm()`):

- **Answer generation** (`UNIFIED_PROMPT`, `SIMPLE_PROMPT`): `gpt-5`
- **Crop/date extraction** (`extract_crop_from_question`, `extract_date_from_question`):
  `gpt-oss-120b` (cheaper, structured-output calls)

---

## 6. Setup

```bash
pip install -r requirements.txt
```

`.env` file required:
```
OPENAI_API_KEY=your-navigator-key
CLIENT_ID=your-client-id
CLIENT_SECRET=your-client-secret
ISDASOIL_USERNAME=your-isda-username     # for soil data
ISDASOIL_PASSWORD=your-isda-password
CDS_API_KEY=your-cds-api-key             # for ECMWF SEAS5 seasonal forecast
TAVILY_API_KEY=tvly-your-key             # internet search in tool_agent.py (https://tavily.com)
```
`.env` is gitignored and excluded from the Docker image; Docker gets it at runtime with
`--env-file .env`. Without `TAVILY_API_KEY` the agent still searches, through the free
fallback.
Optional: `USE_UTC_DATES=true` to anchor "today" to UTC instead of local system time
(see `get_today_datetime()` in `wsp_config.py`).

### Global soil data (eGHR fallback for `soil_tool.py`)
Outside Africa, or where iSDAsoil returns no data, `get_soil_profile` reads local eGHR
files. They are ~4 GB and gitignored, so copy them into the project folder:
```
soil/GHR_cleaned_2.tif   ← lat/lon → grid-cell id (global, 5 arc-min)
soil/GHR.db              ← SQLite profile_map(id, profile): grid-cell id → profile id
eGHR/<CC>.SOL            ← DSSAT soil profiles, one file per country code (FR.SOL, US.SOL, …)
```
To keep them elsewhere, set `GHR_SOIL_DIR=/path/containing/soil_and_eGHR` in `.env`.
Needs `rasterio` (in `requirements.txt`).

Known limits:
- `.SOL` files for CA, KZ, MM, TM, UZ, TJ, GE, IL, DZ, TD, ZW are not in the current copy;
  points there return "no GHR profile file for this country".
- In eGHR, organic carbon and nitrogen are generic HC27 class values (3–13 distinct values
  per country), not site-specific; texture, pH, CEC, bulk density and water limits vary by
  location. Stone content is missing. The tool output says so in `metadata.notes`.
- Resolution is ~10 km: a regional typical soil, not field-level. Values are
  thickness-weighted averages of the profile layers over 0-20 / 20-50 cm.

### Switching providers
```python
# wsp_config.py
DAILY_FORECAST_WSP = "openmeteo"   # tested option
SEASONAL_FORECAST_WSP = "ecmwf"    # tested option
```

---

## 7. File Structure

```
wsp_config.py              ← UNIFIED_PROMPT, LLM setup, crop/date extraction, provider config
wsp_unified_forecast.py    ← main orchestrator — RUN THIS for dual forecast + soil
simple_context_chatbot.py  ← minimal chatbot (location + crop + date only)
wsp1_openmeteo.py          ← daily forecast provider (Open-Meteo)
wsp3_ecmwf.py              ← ECMWF open-data + CDS seasonal fetchers
wsp_soil_isda.py           ← iSDAsoil API client, texture classification, risk interpretation
wsp_soil_integration.py    ← formats soil data into prompt-ready variables
tool_agent.py              ← tool-calling agent (the LLM picks the tools; --web, --mcp, --test)
gate_chat.py               ← chatbot routed through the Contextual GATE kit
contextual_gate_kit/       ← GATE middleware (gate/) and its unit tests (tests/)
compare_approaches.py      ← runs the same questions through all four chatbots
SKILL.md                   ← Contextual GATE skill: system prompt of tool_agent.py
gate_tool.py               ← management-baseline step (SKILL.md sections I–II)
agent_tools.py             ← the 6 agent tools: names, input schemas, descriptions
location_resolver.py       ← place name → coordinates
weather_forecast_tool.py   ← daily weather forecast agent tool
historical_weather_tool.py ← past weather agent tool
mcp_server.py              ← serves the agent tools over MCP (stdio)
soil_tool.py               ← get_soil_profile agent tool: iSDAsoil, eGHR global fallback
web_search_tool.py         ← web_search agent tool: Tavily, ddgs fallback
seasonal_forecast_tool.py  ← get_seasonal_forecast agent tool: ECMWF SEAS5, 90 s download limit
soil/, eGHR/               ← local eGHR soil data (gitignored, see Setup)
other_WSP/                 ← research: other weather providers (CHIRPS, NOAA CPC, IRI) and
                             DSSAT .WTH weather-file generators (wsp1–5_dynamic.py) with sample
                             .WTH / soil JSON outputs — not wired into root
Prompts/                   ← earlier prompt drafts (research history)
test_results/              ← test and comparison reports (generated, gitignored)
requirements.txt           ← dependencies (see file for per-provider install notes)
Dockerfile                 ← container image (default entry point: tool_agent.py)
```

---

## 8. Quick Test

```bash
python wsp_unified_forecast.py
🌾 Your question: Are there organic alternatives to NPK fertilizer for my farm?
🌾 Which crop? Maize
```

Expect a 200–250 word answer with specific rates/timing/placement, no raw weather or soil
data cited, and a growth-stage inference framed agronomically (e.g., "late vegetative,
knee-high to pre-tasseling") rather than tied to a calendar date.
