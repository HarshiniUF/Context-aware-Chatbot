"""Offline tests for the real WeatherAdapter and the planting-date hydrator fix (bug 1)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

from gate.adapters import (
    MockSoilTool,
    MockWeatherTool,
    RuleBasedMockLLM,
    WeatherAdapter,
    daily_gdd,
    summarize_seasonal,
)
from gate.hydrator import estimate_maize_stage_from_gdd
from gate.orchestrator import GateOrchestrator
from gate.store import FarmProfileStore

TODAY = date(2026, 12, 11)

# Shapes copied from the real tools' documented output
FORECAST_OK = {"ok": True, "summary": {"precipitation": {"total": 41.26, "unit": "mm"}}}
SEASONAL_OK = {
    "ok": True,
    "months": [
        {
            "month_name": "December 2026",
            "precipitation": {"percent_of_normal": 130, "category": "wetter than normal"},
            "temperature": {"category": "near normal"},
        },
        {
            "month_name": "January 2027",
            "precipitation": {"percent_of_normal": None, "category": "dry-season month"},
            "temperature": {"category": "warmer than normal"},
        },
    ],
    "season_total": {"category": "wetter than normal"},
}


def fake(result):
    return lambda *args, **kwargs: result


RAIN_COMPARISON = {  # shape of historical_weather_tool's comparison_to_normal
    "precipitation": {"actual_mm": 12.4, "normal_mm": 31.0, "percent_of_normal": 40,
                      "category": "drier than normal"}
}


class FakeHistory:
    """Daily max/min temperatures (GDD calls) and a 30-day rain comparison (recent-rain calls).
    `calls` records the temperature calls only; `rain_calls` the rainfall calls."""

    def __init__(self, t_max=30.0, t_min=20.0, missing_dates=(), rain=None):
        self.t_max, self.t_min = t_max, t_min
        self.missing_dates = set(missing_dates)
        self.rain = RAIN_COMPARISON if rain is None else rain
        self.calls = []
        self.rain_calls = []

    def __call__(self, lat, lon, start_date, end_date, **kwargs):
        if kwargs.get("variables") == ["precipitation"]:
            self.rain_calls.append((start_date, end_date, kwargs))
            return {"ok": True, "comparison_to_normal": self.rain,
                    "summary": {"precipitation": {"total": 12.4}}}
        self.calls.append((start_date, end_date, kwargs))
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        end = datetime.strptime(end_date, "%Y-%m-%d").date()
        daily, d = [], start
        while d <= end:
            gap = d.isoformat() in self.missing_dates
            daily.append(
                {
                    "date": d.isoformat(),
                    "temperature_max": None if gap else self.t_max,
                    "temperature_min": None if gap else self.t_min,
                }
            )
            d += timedelta(days=1)
        return {"ok": True, "daily": daily}


def adapter(history=None, forecast=FORECAST_OK, seasonal=SEASONAL_OK):
    return WeatherAdapter(
        forecast_fn=fake(forecast),
        seasonal_fn=fake(seasonal),
        history_fn=history or FakeHistory(),
        today_fn=lambda: TODAY,
    )


class TestDailyGdd(unittest.TestCase):
    def test_normal_day(self) -> None:
        self.assertEqual(daily_gdd(30, 20), 15.0)  # (30 + 20) / 2 - 10

    def test_heat_above_cap_does_not_count(self) -> None:
        self.assertEqual(daily_gdd(38, 20), 15.0)  # 38 clipped to 30

    def test_cold_night_clipped_to_base(self) -> None:
        self.assertEqual(daily_gdd(20, 4), 5.0)  # 4 clipped to 10

    def test_cold_day_gives_zero(self) -> None:
        self.assertEqual(daily_gdd(8, 2), 0.0)


class TestWeatherAdapter(unittest.TestCase):
    def test_rain_and_seasonal_summary(self) -> None:
        wx = adapter().get_seasonal_weather(6.84, -2.19)
        self.assertEqual(wx["next_7d_precip_mm"], 41.3)
        self.assertIn("December 2026: rain wetter than normal (130% of normal)", wx["seasonal_summary"])
        self.assertIn("Season rainfall overall: wetter than normal", wx["seasonal_summary"])
        self.assertIsNone(wx["accumulated_gdd"])  # no planting date -> no GDD
        self.assertEqual(wx["errors"], {})

    def test_gdd_sums_planting_to_yesterday(self) -> None:
        wx = adapter().get_seasonal_weather(6.84, -2.19, planting_date="2026-12-01")
        self.assertEqual(wx["accumulated_gdd"], 10 * 15.0)  # Dec 1-10, 15 GDD/day
        self.assertEqual(wx["gdd_info"]["days_used"], 10)

    def test_long_season_fetched_in_daily_chunks(self) -> None:
        history = FakeHistory()
        wx = adapter(history).get_seasonal_weather(6.84, -2.19, planting_date="2026-09-01")
        self.assertEqual(len(history.calls), 2)  # 101 days -> 62 + 39
        for start, end, kwargs in history.calls:
            days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days + 1
            self.assertLessEqual(days, 62)
            self.assertFalse(kwargs["compare_to_normal"])
        self.assertEqual(wx["accumulated_gdd"], 101 * 15.0)

    def test_few_missing_days_filled_with_average(self) -> None:
        history = FakeHistory(missing_dates={"2026-12-05"})
        wx = adapter(history).get_seasonal_weather(6.84, -2.19, planting_date="2026-11-11")
        self.assertEqual(wx["accumulated_gdd"], 30 * 15.0)
        self.assertEqual(wx["gdd_info"]["days_missing"], 1)

    def test_too_many_missing_days_gives_none(self) -> None:
        gaps = {f"2026-12-0{d}" for d in range(1, 6)}
        history = FakeHistory(missing_dates=gaps)
        wx = adapter(history).get_seasonal_weather(6.84, -2.19, planting_date="2026-12-01")
        self.assertIsNone(wx["accumulated_gdd"])
        self.assertIn("accumulated_gdd", wx["errors"])

    def test_planted_today_is_zero_without_calling_history(self) -> None:
        history = FakeHistory()
        wx = adapter(history).get_seasonal_weather(6.84, -2.19, planting_date="2026-12-11")
        self.assertEqual(wx["accumulated_gdd"], 0.0)
        self.assertEqual(history.calls, [])

    def test_bad_or_future_planting_date_gives_none(self) -> None:
        for bad in ("2027-03-01", "last spring", "2024-01-01"):
            wx = adapter().get_seasonal_weather(6.84, -2.19, planting_date=bad)
            self.assertIsNone(wx["accumulated_gdd"], bad)
            self.assertIn("accumulated_gdd", wx["errors"])

    def test_tool_failures_do_not_crash(self) -> None:
        def broken(*args, **kwargs):
            raise RuntimeError("network down")

        wx = WeatherAdapter(
            forecast_fn=broken, seasonal_fn=fake({"ok": False, "error": "CDS queue"}), history_fn=broken,
            today_fn=lambda: TODAY,
        ).get_seasonal_weather(6.84, -2.19, planting_date="2026-12-01")
        self.assertIsNone(wx["next_7d_precip_mm"])
        self.assertIsNone(wx["seasonal_summary"])
        self.assertIsNone(wx["accumulated_gdd"])
        self.assertEqual(set(wx["errors"]),
                         {"next_7d_precip_mm", "seasonal_summary", "accumulated_gdd", "recent_rain_summary"})

    def test_seasonal_summary_is_labelled_forecast(self) -> None:
        wx = adapter().get_seasonal_weather(6.84, -2.19)
        self.assertTrue(wx["seasonal_summary"].startswith("FORECAST for the coming months"))

    def test_recent_rain_vs_normal(self) -> None:
        history = FakeHistory()
        wx = adapter(history).get_seasonal_weather(6.84, -2.19)
        self.assertEqual(
            wx["recent_rain_summary"],
            "Last 30 days (11 Nov to 10 Dec, observed): 12 mm, drier than normal (40% of the usual 31 mm).",
        )
        start, end, kwargs = history.rain_calls[0]
        self.assertEqual((start, end), ("2026-11-11", "2026-12-10"))
        self.assertTrue(kwargs["compare_to_normal"])

    def test_recent_rain_without_normal_uses_total(self) -> None:
        wx = adapter(FakeHistory(rain={})).get_seasonal_weather(6.84, -2.19)
        self.assertIn("12 mm (comparison with normal not available)", wx["recent_rain_summary"])

    def test_recent_rain_failure_does_not_crash(self) -> None:
        def broken(*args, **kwargs):
            raise RuntimeError("network down")

        wx = WeatherAdapter(forecast_fn=fake(FORECAST_OK), seasonal_fn=fake(SEASONAL_OK),
                            history_fn=broken, today_fn=lambda: TODAY).get_seasonal_weather(6.84, -2.19)
        self.assertIsNone(wx["recent_rain_summary"])
        self.assertIn("recent_rain_summary", wx["errors"])
        self.assertEqual(wx["next_7d_precip_mm"], 41.3)  # other parts unaffected

    def test_summarize_seasonal_empty(self) -> None:
        self.assertIsNone(summarize_seasonal({"ok": True, "months": []}))


class TestMaizeStageTable(unittest.TestCase):
    """Bug 7: the original table used °F GDD values while GDD is computed in °C."""

    def test_iowa_state_stages_in_celsius(self) -> None:
        cases = [
            (30, "VE_emergence"),
            (200, "V4_early_vegetative"),
            (300, "V6_to_V8_rapid_uptake"),  # V6 = 475 °F = 264 °C
            (466, "V10_to_V14_late_vegetative"),  # live Kenya value, 57 days after planting
            (700, "VT_R1_tasseling_silking"),  # VT = 1135 °F = 631 °C
            (1197, "R2_R5_grain_fill"),  # live Ghana value, 71 days after planting
            (1600, "R6_physiological_maturity"),  # R6 = 2700 °F = 1500 °C
        ]
        for gdd, stage in cases:
            self.assertEqual(estimate_maize_stage_from_gdd(gdd), stage, gdd)

    def test_boundaries_are_exclusive(self) -> None:
        self.assertEqual(estimate_maize_stage_from_gdd(263.9), "V4_early_vegetative")
        self.assertEqual(estimate_maize_stage_from_gdd(264), "V6_to_V8_rapid_uptake")


class TestPlantingDateLaterTurn(unittest.TestCase):
    """Bug 1: a planting date given after the first turn never produced a crop stage."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "farms.db")
        self.weather = MockWeatherTool(next_7d_precip_mm=10.0, accumulated_gdd=350.0)
        self.engine = GateOrchestrator(
            store=self.store,
            soil_tool=MockSoilTool(),
            weather_tool=self.weather,
            llm_client=RuleBasedMockLLM(),
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def turn(self, message: str):
        return self.engine.handle_turn(
            farmer_id="f1", field_id="p1", region_id="r1", lat=6.84, lon=-2.19, user_message=message
        )

    def test_stage_derived_when_planting_date_comes_in_turn_two(self) -> None:
        self.turn("Should I apply nitrogen to my maize this week?")
        res = self.turn("I planted on 2026-10-01.")
        self.assertEqual(res.gate_state.crop_growth_stage.source, "derived_gdd")
        self.assertEqual(res.gate_state.crop_growth_stage.value, "V6_to_V8_rapid_uptake")

    def test_recent_rain_stored_and_sent_to_llm(self) -> None:
        res = self.turn("Last month was very dry. Should I apply nitrogen to my maize?")
        slot = res.gate_state.recent_rain_vs_normal
        self.assertEqual(slot.source, "weather_tool")
        self.assertIn("Last 30 days", slot.value)
        self.assertIn("recent_rain_vs_normal", res.gate_state.to_compact_context()["known"])

    def test_weather_not_refetched_when_nothing_changed(self) -> None:
        self.turn("I planted maize on 2026-10-01.")
        self.turn("Should I apply nitrogen this week?")
        self.assertEqual(self.weather.call_count, 1)

    def test_corrected_planting_date_rederives_stage(self) -> None:
        self.turn("I planted maize on 2026-10-01.")
        self.weather.accumulated_gdd = 200.0  # later planting -> fewer GDD
        res = self.turn("Sorry, I planted on 2026-11-10.")
        self.assertEqual(res.gate_state.crop_growth_stage.value, "V4_early_vegetative")

    def test_user_stated_stage_is_not_overwritten(self) -> None:
        self.turn("My maize is at V6.")
        res = self.turn("I planted on 2026-10-01.")
        self.assertEqual(res.gate_state.crop_growth_stage.source, "user_chat")


if __name__ == "__main__":
    unittest.main()
