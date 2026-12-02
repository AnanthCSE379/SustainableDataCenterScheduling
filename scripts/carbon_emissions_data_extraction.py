"""Extract historical grid carbon intensity using Electricity Maps API v5.

Endpoint:
    GET https://api.electricitymaps.com/v5/carbon-intensity/actuals/range

Outputs a deduplicated, chronologically sorted CSV directly compatible with
`src/data.py` (`read_carbon` expects columns: `zone`, `carbonIntensity`, `datetime`).

Examples:
    # Quick 1-day test for Germany (DE):
    python3 carbon_emissions_data_extraction.py --zone DE --test-chunk

    # Full Marconi100 window (2021-04-01 to 2021-07-31) at 5-minute granularity:
    python3 carbon_emissions_data_extraction.py --zone DE --granularity 5_minutes \
        --output data/external/carbon_emissions_DE_5m.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API_URL = "https://api.electricitymaps.com/v5/carbon-intensity/actuals/range"

# Default fallback token (override via CARBON_API_TOKEN env var or --token)
DEFAULT_AUTH_TOKEN = ""

# Safe chunk sizes (days) and step sizes per v5 temporalGranularity limits
GRANULARITY_SPECS: dict[str, tuple[int, timedelta]] = {
    "5_minutes": (3, timedelta(minutes=5)),
    "10_minutes": (3, timedelta(minutes=10)),
    "15_minutes": (5, timedelta(minutes=15)),
    "30_minutes": (7, timedelta(minutes=30)),
    "hourly": (10, timedelta(hours=1)),
}

CSV_HEADERS = [
    "zone",
    "carbonIntensity",
    "datetime",
    "updatedAt",
    "emissionFactorType",
    "flowTraced",
    "isEstimated",
    "estimationMethod",
    "source",
    "isResampled",
]


def _parse_iso_utc(text: str) -> datetime:
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fetch_chunk(
    session: requests.Session,
    headers: dict[str, str],
    params: dict[str, str],
    max_retries: int = 4,
) -> dict:
    for attempt in range(max_retries + 1):
        resp = session.get(API_URL, headers=headers, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
            wait_s = 2.0 * (2**attempt)
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                wait_s = max(wait_s, float(retry_after))
            print(
                f"  HTTP {resp.status_code} (attempt {attempt + 1}/{max_retries}); "
                f"retrying in {wait_s:.1f}s...",
                flush=True,
            )
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
    raise RuntimeError("Exceeded maximum API retry attempts")


def extract_carbon_series(
    *,
    zone: str,
    start_dt: datetime,
    end_dt: datetime,
    granularity: str,
    output_path: Path,
    auth_token: str,
    emission_factor_type: str = "lifecycle",
    flow_traced: bool = True,
    resampling_method: str = "FFILL",
    delay_seconds: float = 0.5,
) -> Path:
    if granularity not in GRANULARITY_SPECS:
        raise ValueError(
            f"Unsupported granularity {granularity!r}; choose from {list(GRANULARITY_SPECS)}"
        )
    chunk_days, step = GRANULARITY_SPECS[granularity]
    headers = {"auth-token": auth_token}
    session = requests.Session()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_dt: dict[str, dict] = {}
    null_count = 0

    current_start = start_dt
    chunk_idx = 0
    print(
        f"Extracting zone={zone} ({granularity}, resampling={resampling_method}) "
        f"from {start_dt.isoformat()} to {end_dt.isoformat()} via API v5...",
        flush=True,
    )

    while current_start <= end_dt:
        # Both start and end are inclusive in v5 -> stop 1 step before chunk_days to stay <= limit & avoid overlap
        current_end = min(current_start + timedelta(days=chunk_days) - step, end_dt)
        start_str = current_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_str = current_end.strftime("%Y-%m-%dT%H:%M:%SZ")

        params = {
            "start": start_str,
            "end": end_str,
            "zone": zone,
            "temporalGranularity": granularity,
            "resamplingMethod": resampling_method,
            "emissionFactorType": emission_factor_type,
            "flowTraced": "true" if flow_traced else "false",
        }

        chunk_idx += 1
        print(f"  [Chunk {chunk_idx:2d}] {start_str} -> {end_str}", flush=True)
        payload = _fetch_chunk(session, headers, params)

        root_zone = payload.get("zone", zone)
        root_ef = payload.get("emissionFactorType", emission_factor_type)
        root_ft = payload.get("flowTraced", flow_traced)

        for item in payload.get("data", []):
            dt_str = item.get("datetime")
            if not dt_str:
                continue
            val = item.get("value", item.get("carbonIntensity"))
            if val is None:
                null_count += 1
            rows_by_dt[dt_str] = {
                "zone": root_zone,
                "carbonIntensity": val,
                "datetime": dt_str,
                "updatedAt": item.get("updatedAt", ""),
                "emissionFactorType": root_ef,
                "flowTraced": root_ft,
                "isEstimated": item.get("isEstimated", ""),
                "estimationMethod": item.get("estimationMethod") or "",
                "source": item.get("source") or "",
                "isResampled": item.get("isResampled", ""),
            }

        current_start = current_end + step
        if current_start <= end_dt and delay_seconds > 0:
            time.sleep(delay_seconds)

    # Chronological sort & write deduplicated CSV
    ordered_keys = sorted(rows_by_dt.keys(), key=_parse_iso_utc)
    ordered_rows = [rows_by_dt[k] for k in ordered_keys]

    # Forward/back-fill any isolated nulls so read_carbon() never crashes on missing points
    if null_count > 0:
        print(f"Warning: {null_count} null intensity points returned; filling from nearest valid neighbor.", flush=True)
        last_val = None
        for r in ordered_rows:
            if r["carbonIntensity"] is not None:
                last_val = r["carbonIntensity"]
            elif last_val is not None:
                r["carbonIntensity"] = last_val
        next_val = None
        for r in reversed(ordered_rows):
            if r["carbonIntensity"] is not None:
                next_val = r["carbonIntensity"]
            elif next_val is not None:
                r["carbonIntensity"] = next_val

    with output_path.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        writer.writerows(ordered_rows)

    vals = [float(r["carbonIntensity"]) for r in ordered_rows if r["carbonIntensity"] is not None]
    if vals:
        print(
            f"Done! Saved {len(ordered_rows)} rows to {output_path} | "
            f"min={min(vals):.1f}, mean={sum(vals)/len(vals):.1f}, max={max(vals):.1f} gCO2eq/kWh",
            flush=True,
        )
    else:
        print(f"Warning: wrote {len(ordered_rows)} rows with no numeric values to {output_path}", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zone", default="DE", help="Electricity Maps zone key (default: DE)")
    parser.add_argument("--start", default="2021-04-01T00:00:00Z", help="UTC start ISO datetime")
    parser.add_argument("--end", default="2021-07-31T23:55:00Z", help="UTC end ISO datetime")
    parser.add_argument(
        "--granularity",
        default="5_minutes",
        choices=list(GRANULARITY_SPECS),
        help="Temporal granularity (default: 5_minutes)",
    )
    parser.add_argument(
        "--resampling",
        default="FFILL",
        choices=["FFILL", "NONE"],
        help="Resampling method for non-native granularity (default: FFILL)",
    )
    parser.add_argument(
        "--emission-factor",
        default="lifecycle",
        choices=["lifecycle", "direct"],
        help="Emission factor type (default: lifecycle)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: data/external/carbon_emissions_<ZONE>_<gran>.csv)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Electricity Maps API token (default: CARBON_API_TOKEN env var or script default)",
    )
    parser.add_argument("--delay", type=float, default=0.5, help="Delay (s) between chunks")
    parser.add_argument(
        "--test-chunk",
        action="store_true",
        help="Fetch only 1 day from --start to quickly test credentials and response schema",
    )
    args = parser.parse_args()

    token = args.token or os.environ.get("CARBON_API_TOKEN") or DEFAULT_AUTH_TOKEN
    if not token:
        raise SystemExit("Missing API token: pass --token or set CARBON_API_TOKEN.")

    start_dt = _parse_iso_utc(args.start)
    end_dt = start_dt + timedelta(hours=23, minutes=55) if args.test_chunk else _parse_iso_utc(args.end)
    gran_tag = args.granularity.replace("_minutes", "m")
    default_out = Path("data/external") / f"carbon_emissions_{args.zone}_{gran_tag}.csv"
    out_path = Path(args.output) if args.output else default_out

    extract_carbon_series(
        zone=args.zone,
        start_dt=start_dt,
        end_dt=end_dt,
        granularity=args.granularity,
        output_path=out_path,
        auth_token=token,
        emission_factor_type=args.emission_factor,
        resampling_method=args.resampling,
        delay_seconds=args.delay,
    )


if __name__ == "__main__":
    main()
