# Contextual GATE Implementation Kit

A ready-to-integrate Python middleware package that enforces the **Contextual GATE** framework (**Ground conditions**, **Action feasibility**, **Temporal fit**, **End values**) around your existing soil profile and seasonal weather tools.

## Architecture & Pipeline

Every chat turn runs through five deterministic stages in `gate/orchestrator.py`:

1. **3-Tier Profile Load (`gate/store.py`)**: Loads strictly isolated `RegionalProfile`, `FarmerProfile` (`A`, `E`), and `FieldProfile` (`G`, parcel `A`, cached `T`) keyed by `(farmer_id, field_id, region_id)`.
2. **Pre-Flight Hydration (`gate/hydrator.py`)**:
   - Pass 1 LLM extracts `decision_type` and any newly stated facts passively from the message.
   - Deterministically invokes your `soil_tool` (5-year TTL) and `weather_tool` (1–7 day TTL) only when missing or expired.
   - Automatically derives crop phenology from `planting_date` + accumulated GDD when available.
3. **Hard Gatekeeper (`gate/gatekeeper.py`)**: Checks the decision-type requirement matrix. If governing slots are unknown, locks the response into `stratify_and_elicit` mode and caps follow-up questions to **at most 2** non-intrusive, practice-anchored questions.
4. **Cross-Domain Boundary Filter (`gate/boundaries.py`)**: Runs deterministic rules for `G×T` (leaching/washout), `E×A` (organic/stewardship), `G×A` (labor drudgery, cash/credit, equipment ceiling, market mobility), and `E×T` (tenure/landlord horizon alignment).
5. **Pass-2 Synthesis & Closed-Loop Sync (`gate/orchestrator.py`)**: Generates the final reply strictly obeying the locked mode and boundary directives, then persists newly learned facts back to their proper storage tier.

## Quick Start

Requires Python 3.10+ and `pydantic>=2.0`:

```bash
pip install pydantic
python3 example_app.py
python3 -m unittest discover -s tests -v
```

## Plugging Into Your Existing Application

1. Copy the `gate/` directory into your project root.
2. Edit `gate/adapters.py` to wrap your existing soil profile function, seasonal weather function, and LLM SDK client (Gemini, OpenAI, or Anthropic with Structured Outputs using `TurnExtraction` for Pass 1).
3. Replace your current chat handler's direct LLM call with:

```python
from gate import GateOrchestrator
from gate.store import FarmProfileStore
from gate.adapters import YourSoilAdapter, YourWeatherAdapter, YourLLMAdapter

engine = GateOrchestrator(
    store=FarmProfileStore("farm_profiles.db"),
    soil_tool=YourSoilAdapter(),
    weather_tool=YourWeatherAdapter(),
    llm_client=YourLLMAdapter(),
)

result = engine.handle_turn(
    farmer_id=session.farmer_id,
    field_id=session.field_id,
    region_id=session.region_id,
    lat=session.lat,
    lon=session.lon,
    user_message=user_message,
)
return result.reply
```
