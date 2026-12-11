"""3-tier SQLite persistent store isolating Regional, Farmer, and Field profiles."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from gate.schema import FarmerProfile, FieldProfile, GATEState, RegionalProfile, Slot, utc_now

FARMER_LEVEL_SLOTS = {
    "decision_authority",
    "cash_and_credit_access",
    "input_market_access",
    "labor_and_time_budget",
    "equipment_access",
    "stewardship_priority",
    "risk_posture",
}

FIELD_LEVEL_SLOTS = {
    "soil_texture",
    "available_water_cap",
    "soil_organic_matter",
    "production_regime",
    "rotation_legacy",
    "crop_species",
    "planting_date",
    "crop_growth_stage",
    "land_tenure",
    "irrigation_infra",
    "seasonal_outlook",
    "short_term_rain_mm",
    "accumulated_gdd",
}

REGIONAL_LEVEL_SLOTS = {
    "local_input_prices",
}


class FarmProfileStore:
    """SQLite-backed 3-tier profile store with strict (farmer_id, field_id) isolation.

    Swap the backing queries for PostgreSQL in production without changing callers.
    """

    def __init__(self, db_path: str | Path = "farm_profiles.db") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS regional_profiles (
                region_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS farmer_profiles (
                farmer_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS field_profiles (
                field_id TEXT PRIMARY KEY,
                farmer_id TEXT NOT NULL,
                region_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (farmer_id) REFERENCES farmer_profiles(farmer_id)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_fields_farmer ON field_profiles(farmer_id)"
        )
        # ADDED (bug 2 fix): recent turns per farmer x field, so extraction can tell a
        # follow-up answer from a new question
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farmer_id TEXT NOT NULL,
                field_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                decision_type TEXT NOT NULL,
                mode TEXT NOT NULL,
                user_message TEXT NOT NULL,
                reply TEXT NOT NULL
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_turns_scope ON conversation_turns(farmer_id, field_id, id)"
        )
        self.conn.commit()

    def load_region(self, region_id: str) -> RegionalProfile:
        row = self.conn.execute(
            "SELECT payload_json FROM regional_profiles WHERE region_id = ?",
            (region_id,),
        ).fetchone()
        return (
            RegionalProfile.model_validate_json(row[0])
            if row
            else RegionalProfile(region_id=region_id)
        )

    def save_region(self, profile: RegionalProfile) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO regional_profiles (region_id, payload_json) VALUES (?, ?)",
            (profile.region_id, profile.model_dump_json()),
        )
        self.conn.commit()

    def load_farmer(self, farmer_id: str) -> FarmerProfile:
        row = self.conn.execute(
            "SELECT payload_json FROM farmer_profiles WHERE farmer_id = ?",
            (farmer_id,),
        ).fetchone()
        return (
            FarmerProfile.model_validate_json(row[0])
            if row
            else FarmerProfile(farmer_id=farmer_id)
        )

    def save_farmer(self, profile: FarmerProfile) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO farmer_profiles (farmer_id, payload_json) VALUES (?, ?)",
            (profile.farmer_id, profile.model_dump_json()),
        )
        self.conn.commit()

    def load_field(
        self,
        farmer_id: str,
        field_id: str,
        region_id: str,
        lat: float,
        lon: float,
    ) -> FieldProfile:
        row = self.conn.execute(
            "SELECT farmer_id, payload_json FROM field_profiles WHERE field_id = ?",
            (field_id,),
        ).fetchone()
        if row:
            owner_id, payload = row
            if owner_id != farmer_id:
                raise PermissionError(
                    f"Field '{field_id}' belongs to farmer '{owner_id}', not '{farmer_id}'."
                )
            return FieldProfile.model_validate_json(payload)
        return FieldProfile(
            field_id=field_id,
            farmer_id=farmer_id,
            region_id=region_id,
            lat=lat,
            lon=lon,
        )

    def find_field(self, field_id: str) -> FieldProfile | None:
        """ADDED: the stored field (with its saved coordinates), or None if new."""
        row = self.conn.execute(
            "SELECT payload_json FROM field_profiles WHERE field_id = ?", (field_id,)
        ).fetchone()
        return FieldProfile.model_validate_json(row[0]) if row else None

    def save_field(self, profile: FieldProfile) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO field_profiles (field_id, farmer_id, region_id, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                profile.field_id,
                profile.farmer_id,
                profile.region_id,
                profile.model_dump_json(),
            ),
        )
        self.conn.commit()

    def merge_to_gate_state(
        self,
        region: RegionalProfile,
        farmer: FarmerProfile,
        field: FieldProfile,
    ) -> GATEState:
        """Assemble an isolated, turn-scoped GATEState from the 3 profile layers."""
        data: dict[str, object] = {
            "farmer_id": farmer.farmer_id,
            "field_id": field.field_id,
            "region_id": region.region_id,
        }
        for slot_name in REGIONAL_LEVEL_SLOTS:
            data[slot_name] = getattr(region, slot_name)
        for slot_name in FARMER_LEVEL_SLOTS:
            data[slot_name] = getattr(farmer, slot_name)
        for slot_name in FIELD_LEVEL_SLOTS:
            data[slot_name] = getattr(field, slot_name)
        return GATEState(**data)

    def sync_from_gate_state(
        self,
        state: GATEState,
        region: RegionalProfile,
        farmer: FarmerProfile,
        field: FieldProfile,
    ) -> None:
        """Persist updated slots back to their proper ownership tier."""
        for slot_name in REGIONAL_LEVEL_SLOTS:
            slot: Slot = getattr(state, slot_name)
            if slot.source != "unknown":
                setattr(region, slot_name, slot)
        for slot_name in FARMER_LEVEL_SLOTS:
            slot = getattr(state, slot_name)
            if slot.source != "unknown":
                setattr(farmer, slot_name, slot)
        for slot_name in FIELD_LEVEL_SLOTS:
            slot = getattr(state, slot_name)
            if slot.source != "unknown":
                setattr(field, slot_name, slot)

        self.save_region(region)
        self.save_farmer(farmer)
        self.save_field(field)

    # ------------------------------------------------------------------
    # ADDED (bug 2 fix): conversation memory
    # ------------------------------------------------------------------

    def append_turn(
        self,
        *,
        farmer_id: str,
        field_id: str,
        decision_type: str,
        mode: str,
        user_message: str,
        reply: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO conversation_turns
                (farmer_id, field_id, created_at, decision_type, mode, user_message, reply)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (farmer_id, field_id, utc_now().isoformat(), decision_type, mode, user_message, reply),
        )
        self.conn.commit()

    def recent_turns(self, farmer_id: str, field_id: str, limit: int = 3) -> list[dict[str, str]]:
        """Last `limit` turns for this farmer x field, oldest first."""
        rows = self.conn.execute(
            """
            SELECT created_at, decision_type, mode, user_message, reply
            FROM conversation_turns
            WHERE farmer_id = ? AND field_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (farmer_id, field_id, limit),
        ).fetchall()
        keys = ("created_at", "decision_type", "mode", "user_message", "reply")
        return [dict(zip(keys, row)) for row in reversed(rows)]

    def close(self) -> None:
        self.conn.close()
