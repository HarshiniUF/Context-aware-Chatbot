"""Single-entry orchestrator enforcing Contextual GATE around existing tools."""

from __future__ import annotations

import json
from dataclasses import dataclass

from gate.adapters import (
    LLMClientAdapter,
    MarketToolAdapter,
    SoilToolAdapter,
    WeatherToolAdapter,
)
from gate.boundaries import run_boundary_checks
from gate.gatekeeper import GateDecision, evaluate_gate
from gate.hydrator import hydrate_turn
from gate.prompts import STRATIFY_SYNTHESIS_PROMPT, TAILORED_SYNTHESIS_PROMPT
from gate.schema import BoundaryDirective, DecisionType, GATEState
from gate.store import FarmProfileStore


@dataclass
class TurnResult:
    """Structured return object for your chat UI, API response, and audit logging."""

    reply: str
    decision_type: DecisionType
    gate_decision: GateDecision
    boundary_directives: list[BoundaryDirective]
    gate_state: GATEState


class GateOrchestrator:
    """Drop-in middleware enforcing Contextual GATE on every agricultural chat turn."""

    def __init__(
        self,
        *,
        store: FarmProfileStore,
        soil_tool: SoilToolAdapter,
        weather_tool: WeatherToolAdapter,
        llm_client: LLMClientAdapter,
        market_tool: MarketToolAdapter | None = None,
        max_elicitation_questions: int = 2,
        history_turns: int = 3,
    ) -> None:
        self.store = store
        self.soil_tool = soil_tool
        self.weather_tool = weather_tool
        self.market_tool = market_tool
        self.llm_client = llm_client
        self.max_elicitation_questions = max_elicitation_questions
        self.history_turns = history_turns

    def handle_turn(
        self,
        *,
        farmer_id: str,
        field_id: str,
        region_id: str,
        lat: float,
        lon: float,
        user_message: str,
    ) -> TurnResult:
        # ADDED (bug 2 fix): recent turns for this farmer x field (isolated like the profiles)
        conversation = self.store.recent_turns(farmer_id, field_id, limit=self.history_turns)

        # 1. Deterministic Pre-Flight Hydration (3-tier DB + Pass-1 Extraction + Soil/Weather Tools)
        decision_type, state, region, farmer, field = hydrate_turn(
            farmer_id=farmer_id,
            field_id=field_id,
            region_id=region_id,
            lat=lat,
            lon=lon,
            user_message=user_message,
            store=self.store,
            soil_tool=self.soil_tool,
            weather_tool=self.weather_tool,
            llm_client=self.llm_client,
            market_tool=self.market_tool,
            conversation=conversation,
        )

        # 2. Hard Gatekeeper (locks mode + caps questions to avoid fatigue)
        gate_decision = evaluate_gate(
            decision_type=decision_type,
            state=state,
            max_questions=self.max_elicitation_questions,
        )

        # 3. Deterministic Cross-Domain Boundary Filter (G×T, E×A, G×A, E×T)
        directives = run_boundary_checks(state)

        # 4. Pass 2 Synthesis conditioned on locked mode & verified directives
        system_prompt = (
            TAILORED_SYNTHESIS_PROMPT
            if gate_decision.mode == "tailored_recommend"
            else STRATIFY_SYNTHESIS_PROMPT
        )
        payload = {
            "user_message": user_message,
            "decision_type": decision_type,
            "mode": gate_decision.mode,
            "missing_slots": gate_decision.missing_slots,
            "elicitation_questions": gate_decision.elicitation_questions,
            "boundary_directives": [d.model_dump() for d in directives],
            "gate_context": state.to_compact_context(),
            # ADDED (bug 2 fix): so a follow-up answer is understood in context
            "recent_conversation": [
                {"farmer": t["user_message"], "assistant": t["reply"]} for t in conversation
            ],
        }
        reply = self.llm_client.generate_advisory(
            system_prompt=system_prompt,
            user_payload=json.dumps(payload, default=str),
        )

        # 5. Closed-loop Sync: write updated facts back to Regional / Farmer / Field tiers
        self.store.sync_from_gate_state(state, region, farmer, field)
        self.store.append_turn(
            farmer_id=farmer_id,
            field_id=field_id,
            decision_type=decision_type,
            mode=gate_decision.mode,
            user_message=user_message,
            reply=reply,
        )

        return TurnResult(
            reply=reply,
            decision_type=decision_type,
            gate_decision=gate_decision,
            boundary_directives=directives,
            gate_state=state,
        )
