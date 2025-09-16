import argparse
import datetime as dt
import json
import math
import os
import random
import time
from typing import Dict, List

import numpy as np
import requests
from dotenv import load_dotenv
from .power_curve import theoretical_power_mw, actual_from_theoretical

def now_utc_iso() -> str:
    # Use timezone-aware UTC (avoids deprecation warnings for utcnow)
    ts = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    # Emit ISO 8601 with 'Z' suffix
    return ts.isoformat().replace("+00:00", "Z")

def next_quarter_epoch(from_ts: float | None = None) -> float:
    t = dt.datetime.utcfromtimestamp(from_ts or time.time()).replace(second=0, microsecond=0)
    minute = ((t.minute // 15) + 1) * 15
    if minute == 60:
        t = (t.replace(minute=0) + dt.timedelta(hours=1))
    else:
        t = t.replace(minute=minute)
    return t.timestamp()

def build_id(prefix: str, code: str, metric: str) -> str:
    return f"{prefix}.{code}${metric}"

def composition(site_code: str, turbine_count: int, per_string: int) -> Dict:
    strings = math.ceil(turbine_count / per_string)
    data = {
        "windfarm": f"{site_code}",
        "oss": f"{site_code}_OSS1",
        "strings": [f"{site_code}_STR{i:02d}" for i in range(1, strings + 1)],
        "turbines": [f"{site_code}_TURB{i:02d}" for i in range(1, turbine_count + 1)],
        "map_turbine_to_string": {}
    }
    # Map 4 turbines per string in order
    for i, turb in enumerate(data["turbines"], start=1):
        sidx = (i - 1) // per_string + 1
        data["map_turbine_to_string"][turb] = data["strings"][sidx - 1]
    return data

def fetch_weatherapi_wind_ms(api_key: str, location: str, gust_blend: float = 0.5) -> float | None:
    """Return an effective 10 m wind speed (m/s) using WeatherAPI sustained and gust.
    gust_blend in [0,1]: 0 = sustained only, 1 = full gust."""
    try:
        url = f"https://api.weatherapi.com/v1/current.json?key={api_key}&q={location}&aqi=no"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        j = r.json()
        cur = j.get("current", {})
        wind_kph = float(cur.get("wind_kph", 0.0))
        gust_kph = float(cur.get("gust_kph", wind_kph))
        wind_ms = wind_kph / 3.6
        gust_ms = gust_kph / 3.6
        g = max(0.0, min(1.0, gust_blend))
        eff10 = wind_ms + g * (gust_ms - wind_ms)
        return max(0.0, eff10)
    except Exception:
        return None

def synthetic_wind_ms(ts: dt.datetime, base_ms: float) -> float:
    # Diurnal: peak ~15:00 UTC, trough ~03:00; plus Weibull-ish noise centered approx 0
    hour = ts.hour + ts.minute / 60
    diurnal = 1.6 * math.sin((hour - 15) / 24 * 2 * math.pi)
    noise = np.random.weibull(2.0) - 1.0
    v = base_ms + diurnal + noise
    return max(0.0, v)

def pick_operating_state() -> int:
    # ~96% state=1; remaining {2,3,4,5} share ~4% total with weights [3,3,2,2]
    r = random.random()
    if r < 0.96:
        return 1
    # scale the residual 4% across [2,3,4,5]
    return random.choices([2, 3, 4, 5], weights=[3, 3, 2, 2], k=1)[0]

def make_turbine_measurements(
    ts_iso: str,
    ids: List[str],
    ingestion_prefix: str,
    rated_power_mw: float,
    cut_in: float,
    rated_v: float,
    cut_out: float,
    base_wind_ms: float,
    weatherapi_key: str | None,
    weather_location: str | None,
    include_theoretical: bool,
    emit_state_metrics: bool,
    state4_curtail_pct: float,
    state4_curtail_jitter: float,
    hub_height_m: float,
    ref_height_m: float,
    shear_alpha: float,
    offshore_wind_bias: float,
    state1_prob: float,
    gust_blend: float,
) -> List[Dict]:
    ts = dt.datetime.strptime(ts_iso, "%Y-%m-%dT%H:%M:%SZ")
    # Base wind at ~10 m AGL from WeatherAPI (sustained/gust blend) or synthetic fallback
    if weatherapi_key:
        base10 = fetch_weatherapi_wind_ms(weatherapi_key, weather_location, gust_blend)
        base10 = base10 if base10 is not None else synthetic_wind_ms(ts, base_wind_ms)
    else:
        base10 = synthetic_wind_ms(ts, base_wind_ms)

    # Convert to hub-height using power-law wind profile and apply optional offshore bias
    try:
        hub_factor = (hub_height_m / max(0.1, ref_height_m)) ** shear_alpha
    except Exception:
        hub_factor = 1.0
    base = max(0.0, base10 * hub_factor * offshore_wind_bias)

    m: List[Dict] = []
    for turb_code in ids:
        # Draw operating state with configurable probability for state=1 (OK)
        if random.random() < max(0.0, min(1.0, state1_prob)):
            state = 1
        else:
            state = random.choices([2, 3, 4, 5], weights=[3, 3, 2, 2], k=1)[0]
        # Per-turbine local perturbation
        local_v = max(0.0, base + np.random.normal(0, 0.6))
        p_theory = theoretical_power_mw(local_v, rated_power_mw, cut_in, rated_v, cut_out)

        # Apply operating state effects to actual power and emit state flags
        curtail_pct_used = max(0.0, min(1.0, state4_curtail_pct + np.random.uniform(-state4_curtail_jitter, state4_curtail_jitter)))
        if state == 1:
            p_actual = actual_from_theoretical(p_theory)
        elif state == 2:  # Stopped / Standby
            p_actual = 0.0
        elif state == 3:  # Fault / Alarmed
            p_actual = 0.0
        elif state == 4:  # Curtailment
            p_actual = actual_from_theoretical(p_theory) * (1.0 - curtail_pct_used)
        elif state == 5:  # Maintenance / Manual stop
            p_actual = 0.0
        else:
            p_actual = actual_from_theoretical(p_theory)

        # Base metrics
        m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "OperatingState"),
                  "value": int(state), "timestamp": ts_iso})
        m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "WindSpeed_ms"),
                  "value": round(local_v, 2), "timestamp": ts_iso})
        m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "ActualPower_MW"),
                  "value": round(p_actual, 3), "timestamp": ts_iso})

        if include_theoretical:
            m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "TheoreticalPower_MW"),
                      "value": round(p_theory, 3), "timestamp": ts_iso})

        # Optional explicit state flags to make dashboards self-explanatory
        if emit_state_metrics:
            if state == 2:
                m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "StoppedStandby"),
                          "value": 1, "timestamp": ts_iso})
            elif state == 3:
                m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "FaultActive"),
                          "value": 1, "timestamp": ts_iso})
            elif state == 4:
                m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "CurtailmentActive"),
                          "value": 1, "timestamp": ts_iso})
                m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "CurtailmentPct"),
                          "value": round(curtail_pct_used * 100.0, 1), "timestamp": ts_iso})
            elif state == 5:
                m.append({"ingestionId": build_id(ingestion_prefix, turb_code, "MaintenanceActive"),
                          "value": 1, "timestamp": ts_iso})
    return m

def post_to_blockbax(url: str, token: str, payload: Dict, dry_run: bool) -> None:
    if dry_run:
        print(json.dumps(payload, indent=2))
        return

    headers = {
        "Content-Type": "application/json",
        "Authorization": token  # send the API key exactly as in .env
    }

    try:
        r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=20)
    except Exception as e:
        raise SystemExit(f"POST request error: {e}")

    if r.status_code >= 300:
        snippet = r.text[:300].replace("\n", " ")
        raise SystemExit(f"POST failed {r.status_code} – {snippet}")

def main():
    # Operating state realism knobs
    emit_state_metrics = os.getenv("EMIT_STATE_METRICS", "true").lower() == "true"
    state4_curtail_pct = float(os.getenv("STATE4_CURT_PCT", "0.30"))   # 30% reduction by default
    state4_curtail_jitter = float(os.getenv("STATE4_CURT_JITTER", "0.05"))  # ±5% randomization per turbine
    load_dotenv(dotenv_path=os.environ.get("ENV_PATH") or ".env")

    url = os.getenv("BLOCKBAX_URL")
    token = os.getenv("BLOCKBAX_TOKEN")
    if not url or not token:
        raise SystemExit("Missing BLOCKBAX_URL or BLOCKBAX_TOKEN in .env")

    ingestion_prefix = os.getenv("INGESTION_PREFIX", "DEMO:WIND")
    site_code = os.getenv("SITE_CODE", "WF01")
    turbine_count = int(os.getenv("TURBINE_COUNT", "12"))
    per_string = int(os.getenv("TURBINES_PER_STRING", "4"))

    rated_power = float(os.getenv("RATED_POWER_MW", "9.5"))
    cut_in = float(os.getenv("CUT_IN_MS", "3"))
    rated_v = float(os.getenv("RATED_MS", "12"))
    cut_out = float(os.getenv("CUT_OUT_MS", "25"))
    base_wind_ms = float(os.getenv("BASE_WIND_MS", "7.5"))

    include_theoretical = os.getenv("INCLUDE_THEORETICAL", "false").lower() == "true"
    wx_key = os.getenv("WEATHERAPI_KEY") or None
    # Default to the windfarm offshore coords if no explicit WEATHER_LOCATION is provided
    wx_loc = os.getenv("WEATHER_LOCATION") or "52.700727,4.268795"

    # Hub-height wind correction (convert 10 m winds → hub height)
    hub_height_m = float(os.getenv("HUB_HEIGHT_M", "110"))          # typical offshore hub height
    ref_height_m = float(os.getenv("REF_HEIGHT_M", "10"))            # WeatherAPI wind is ~10 m AGL
    shear_alpha = float(os.getenv("SHEAR_ALPHA", "0.11"))            # sea surface shear exponent (~0.11)
    offshore_wind_bias = float(os.getenv("OFFSHORE_WIND_BIAS", "1.0"))  # optional overall multiplier

    # Weather realism knobs (simple, no extra metrics)
    gust_blend = float(os.getenv("GUST_BLEND", "0.5"))  # 0=sustained only, 1=use full gust

    # OSS and rollup configuration
    loss_pct = float(os.getenv("OSS_LOSS_PCT", "0.03"))       # 3% default losses
    kv_nom = float(os.getenv("OSS_NOMINAL_KV", "66"))         # kV
    rated_mva = float(os.getenv("OSS_RATED_MVA", "120"))      # MVA
    pf_nom = float(os.getenv("OSS_PF_NOM", "0.97"))           # power factor
    include_string_sums = os.getenv("INCLUDE_STRING_SUMS", "false").lower() == "true"

    # Grid/voltage variability & OSS trip injection (to make OSS alarms observable)
    hv_high_pct = float(os.getenv("HV_HIGH_PCT", "1.01"))          # high-voltage threshold as multiplier of nominal (e.g., 1.01 = +1%)
    hv_noise_kv = float(os.getenv("HV_NOISE_KV", "0.5"))            # random voltage noise sigma in kV
    oss_trip_prob = float(os.getenv("OSS_TRIP_PROB", "0.03"))       # per-batch probability to start an OSS trip event
    oss_trip_duration = int(os.getenv("OSS_TRIP_DURATION", "2"))     # duration in batches (15 min each)

    # Alarm sensitivity knobs (to avoid false 3911s due to rounding near cut-in)
    cb_power_threshold_mw = float(os.getenv("CB_OPENED_POWER_THRESHOLD_MW", "0.01"))  # treat <= 20 kW as effectively zero
    cb_wind_margin_ms = float(os.getenv("CB_WIND_MARGIN_MS", "0.3"))                   # require wind a bit above cut-in
    cb_random_prob = float(os.getenv("CB_RANDOM_PROB", "0.2"))           # per-eligible-turbine chance (0..1) to raise 3911 this batch
    cb_max_per_batch = int(os.getenv("CB_MAX_PER_BATCH", "3"))            # hard cap of simultaneous 3911s per batch
    cb_enabled = os.getenv("CB_ENABLED", "true").lower() == "true"
    cb_theory_min_mw = float(os.getenv("CB_THEORY_MIN_MW", "0.1"))   # only consider 3911 if expected power >= this
    cb_max_fraction = float(os.getenv("CB_MAX_FRACTION", "0.25"))     # at most this fraction of eligible turbines

    parser = argparse.ArgumentParser(description="Windfarm → Blockbax simulator")
    parser.add_argument("--once", action="store_true", help="Send one batch immediately and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print JSON instead of sending")
    args = parser.parse_args()

    # Build composition (3 strings, 12 turbines)
    comp = composition(site_code, turbine_count, per_string)
    turbine_ids = comp["turbines"]
    t2s = comp["map_turbine_to_string"]; oss_code = comp["oss"]; site_code_ref = comp["windfarm"]

    # --- Alarm simulation state (for simple persistence across ticks)
    state = {
        "turb_zero_counts": {},   # per-turbine consecutive zero-power with wind>cut-in & op=1
        "oss_export_zero_count": 0,
        "last_export_mw": None,
        "oss_trip_left": 0,
    }

    def add_alarm(meas_list: List[Dict], subject_code: str, alarm_code: str, active: int, ts_iso: str):
        """Append a boolean alarm measurement (1/0). alarm_code should include OEM id & short name."""
        meas_list.append({
            "ingestionId": build_id(ingestion_prefix, subject_code, alarm_code),
            "value": int(active),
            "timestamp": ts_iso,
        })

    def send_now():
        ts_iso = now_utc_iso()
        # STATE1_PROB is used for operating state realism (default 0.96)
        state1_prob = float(os.getenv("STATE1_PROB", "0.96"))
        measurements = make_turbine_measurements(
            ts_iso, turbine_ids, ingestion_prefix,
            rated_power, cut_in, rated_v, cut_out,
            base_wind_ms, wx_key, wx_loc, include_theoretical,
            emit_state_metrics, state4_curtail_pct, state4_curtail_jitter,
            hub_height_m, ref_height_m, shear_alpha, offshore_wind_bias,
            state1_prob, gust_blend
        )

        # ---- Rollups: Park (Windfarm) level
        park_p_mw = sum(
            m["value"] for m in measurements
            if m["ingestionId"].endswith("$ActualPower_MW")
        )

        # Optional: theoretical sum if present
        park_p_theory_mw = sum(
            m["value"] for m in measurements
            if m["ingestionId"].endswith("$TheoreticalPower_MW")
        ) if include_theoretical else None

        # Append park actual power
        measurements.append({
            "ingestionId": build_id(ingestion_prefix, site_code_ref, "ParkActualPower_MW"),
            "value": round(park_p_mw, 3),
            "timestamp": ts_iso
        })
        # Optional theoretical
        if park_p_theory_mw is not None:
            measurements.append({
                "ingestionId": build_id(ingestion_prefix, site_code_ref, "ParkTheoreticalPower_MW"),
                "value": round(park_p_theory_mw, 3),
                "timestamp": ts_iso
            })

        # Build per-turbine quick maps for alarm logic
        turb_wind: Dict[str, float] = {}
        turb_actual: Dict[str, float] = {}
        turb_op: Dict[str, int] = {}
        for m in measurements:
            if not m["ingestionId"].startswith(f"{ingestion_prefix}."):
                continue
            try:
                subj = m["ingestionId"].split(".", 1)[1].split("$", 1)[0]
                metric = m["ingestionId"].split("$", 1)[1]
            except Exception:
                continue
            if metric == "WindSpeed_ms":
                turb_wind[subj] = float(m["value"])
            elif metric == "ActualPower_MW":
                turb_actual[subj] = float(m["value"])
            elif metric == "OperatingState":
                turb_op[subj] = int(m["value"])
        # Helper to estimate theoretical power from wind if not present
        def theory_from_wind_ms(v_ms: float) -> float:
            return theoretical_power_mw(v_ms, rated_power, cut_in, rated_v, cut_out)

        # Compute string sums (for alarms; emitted as metrics only if INCLUDE_STRING_SUMS)
        str_sums_for_alarm: Dict[str, float] = {s: 0.0 for s in comp["strings"]}
        for subj, p in turb_actual.items():
            s_code = t2s.get(subj)
            if s_code:
                str_sums_for_alarm[s_code] += p

        # ---- Optional: per-string sums (diagnostics)
        if include_string_sums:
            # Initialize 0 for each string present in composition
            str_sums: Dict[str, float] = {s: 0.0 for s in comp["strings"]}
            # Build a quick lookup for turbine actual power
            for m in measurements:
                if m["ingestionId"].endswith("$ActualPower_MW"):
                    # ingestionId looks like: PREFIX.SITE_TURBxx$ActualPower_MW
                    # Extract subject code between 'PREFIX.' and '$'
                    try:
                        subject_code = m["ingestionId"].split(".", 1)[1].split("$", 1)[0]
                    except Exception:
                        continue
                    # Map turbine to its string if it's a turbine code
                    string_code = t2s.get(subject_code)
                    if string_code:
                        str_sums[string_code] += float(m["value"])
            # Emit string sums
            for s_code, val in str_sums.items():
                measurements.append({
                    "ingestionId": build_id(ingestion_prefix, s_code, "StringActualPower_MW"),
                    "value": round(val, 3),
                    "timestamp": ts_iso
                })

        # ---- OSS metrics (derived from park export) + optional breaker trip injection
        # Decide if an OSS trip is active (either continuing or starting now)
        trip_active = False
        if state["oss_trip_left"] > 0:
            state["oss_trip_left"] -= 1
            trip_active = True
        else:
            if oss_trip_prob > 0 and random.random() < oss_trip_prob:
                state["oss_trip_left"] = max(0, oss_trip_duration - 1)
                trip_active = True

        export_base_mw = max(0.0, park_p_mw * (1.0 - loss_pct))
        export_mw = 0.0 if trip_active else export_base_mw

        load_pct = 0.0 if rated_mva <= 0 or pf_nom <= 0 else (export_mw / (rated_mva * pf_nom)) * 100.0
        # Reactive from PF: Q = P * tan(acos(pf))
        pf_clamped = max(0.0, min(1.0, pf_nom))
        reactive_mvar = export_mw * math.tan(math.acos(pf_clamped))
        # Bus voltage with droop and symmetric noise (now allows excursions above nominal)
        bus_kv = kv_nom * (1.0 - 0.002 * (load_pct / 100.0)) + np.random.normal(0.0, hv_noise_kv)
        availability = 1 if park_p_mw > 0 else 0

        # ---- Alarms (deduced from existing metrics)
        # Park-level wind-driven alarms
        high_wind_active = any(v >= cut_out for v in turb_wind.values())
        low_wind_active  = (np.median(list(turb_wind.values())) < cut_in) if turb_wind else False
        add_alarm(measurements, site_code_ref, "3424_SWDS_HighWind", high_wind_active, ts_iso)
        add_alarm(measurements, site_code_ref, "3423_SWDS_LowWind",  low_wind_active,  ts_iso)

        # Per-turbine 3911/3912 with randomized injection and extra gates
        eligible: List[str] = []
        for turb in turbine_ids:
            w = turb_wind.get(turb, 0.0)
            p = turb_actual.get(turb, 0.0)
            op = turb_op.get(turb, 0)
            # Base condition: running, windy above margin, and very low actual power
            cond_base = (op == 1 and w >= (cut_in + cb_wind_margin_ms) and p <= cb_power_threshold_mw)
            if not cond_base:
                continue
            # Additional realism gate: expected theoretical power must be meaningful
            p_exp = theory_from_wind_ms(w)
            if p_exp < cb_theory_min_mw:
                continue
            eligible.append(turb)

        selected_set: set[str] = set()
        if cb_enabled and eligible:
            # Randomly sample with probability, then enforce both fraction and count caps
            prelim = [t for t in eligible if random.random() < cb_random_prob]
            # Fraction cap
            max_by_fraction = max(0, int(math.floor(cb_max_fraction * len(eligible))))
            cap = cb_max_per_batch if cb_max_per_batch >= 0 else len(eligible)
            hard_cap = min(cap, max_by_fraction if max_by_fraction > 0 else cap)
            if len(prelim) > hard_cap:
                prelim = random.sample(prelim, hard_cap)
            selected_set = set(prelim)

        for turb in turbine_ids:
            active_3911 = 1 if turb in selected_set else 0
            add_alarm(measurements, turb, "3911_CB_Opened", active_3911, ts_iso)
            # 3912 persistence: increments only when 3911 is active in consecutive batches
            prev = state["turb_zero_counts"].get(turb, 0)
            curr = (prev + 1) if active_3911 else 0
            state["turb_zero_counts"][turb] = curr
            add_alarm(measurements, turb, "3912_Disc_Opened", 1 if curr >= 2 else 0, ts_iso)

        # String offline while park producing – 4795
        for s_code, s_val in str_sums_for_alarm.items():
            offline = (s_val == 0.0 and park_p_mw > 5.0)
            add_alarm(measurements, s_code, "4795_StringStateTimeout", 1 if offline else 0, ts_iso)

        # OSS/grid-side alarms
        v_hi = kv_nom * hv_high_pct
        v_lo = kv_nom * 0.97
        # HVCB error when export is (near) zero while park producing OR an injected trip is active, with nominal voltage
        hvcb_error = ((export_mw <= 0.1 or trip_active) and park_p_mw > 5.0 and (65.0 <= bus_kv <= 67.0))
        add_alarm(measurements, oss_code, "3741_HVCBError", 1 if hvcb_error else 0, ts_iso)

        # 3739 – HVCBDisconnectError (export zero persists ≥2 intervals with park producing and voltage nominal)
        if (export_mw == 0.0 or trip_active) and park_p_mw > 5.0 and (65.0 <= bus_kv <= 67.0):
            state["oss_export_zero_count"] += 1
        else:
            state["oss_export_zero_count"] = 0
        add_alarm(measurements, oss_code, "3739_HVCBDisconnectError", 1 if state["oss_export_zero_count"] >= 2 else 0, ts_iso)

        # 3742 – TripHVButtonActivated (step drop > 80% this tick)
        last = state["last_export_mw"]
        step_drop = (last is not None and last > 5.0 and (last - export_mw) / max(last, 1e-6) >= 0.8)
        add_alarm(measurements, oss_code, "3742_TripHVButtonActivated", 1 if step_drop else 0, ts_iso)

        # Voltage excursions
        add_alarm(measurements, oss_code, "0899_HighGridVoltage", 1 if bus_kv > v_hi else 0, ts_iso)
        add_alarm(measurements, oss_code, "3622_CutInGridVoltageLow", 1 if (bus_kv < v_lo and export_mw == 0.0) else 0, ts_iso)

        # Update last export for next tick
        state["last_export_mw"] = export_mw

        measurements.extend([
            {"ingestionId": build_id(ingestion_prefix, oss_code, "ExportPower_MW"),      "value": round(export_mw, 3), "timestamp": ts_iso},
            {"ingestionId": build_id(ingestion_prefix, oss_code, "TransformerLoad_pct"), "value": round(load_pct, 1),  "timestamp": ts_iso},
            {"ingestionId": build_id(ingestion_prefix, oss_code, "BusVoltage_kV"),       "value": round(bus_kv, 3),   "timestamp": ts_iso},
            {"ingestionId": build_id(ingestion_prefix, oss_code, "ReactivePower_Mvar"),  "value": round(reactive_mvar, 3), "timestamp": ts_iso},
            {"ingestionId": build_id(ingestion_prefix, oss_code, "Availability"),        "value": int(availability),  "timestamp": ts_iso},
        ])

        body = {"measurements": measurements}
        post_to_blockbax(url, token, body, dry_run=args.dry_run)

    if args.once:
        send_now(); return

    while True:
        target = next_quarter_epoch()
        time.sleep(max(0.0, target - time.time()))
        try:
            send_now()
        except Exception as e:
            print(f"[ERROR] {e}")

if __name__ == "__main__":
    main()
