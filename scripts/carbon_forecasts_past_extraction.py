"""Extract historical grid carbon intensity forecasts using Electricity Maps API v5.

Endpoint:
    GET https://api.electricitymaps.com/v5/carbon-intensity/forecasts/past

Steps through issuance timestamps from --start to --end every --issue-step-hours
hours, querying the latest forecast issued before each timestamp over
--horizon-hours ahead. Supports incremental writes and --resume so long pulls
can continue without repeating API calls.

Examples:
    # Quick single-snapshot test to verify credentials and date retention:
    python3 scripts/carbon_forecasts_past_extraction.py --zone IT-NO \
        --start 2021-05-15T00:00:00Z --test-chunk

    # Full Marconi100 May 15 - Jul 31 window (hourly issuance, 72h horizon):
    python3 scripts/carbon_forecasts_past_extraction.py --zone IT-NO \
        --start 2021-05-15T00:00:00Z --end 2021-07-31T23:00:00Z \
        --issue-step-hours 1 --horizon-hours 72 --granularity hourly
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API_URL = "https://api.electricitymaps.com/v5/carbon-intensity/forecasts/past"
DEFAULT_AUTH_TOKEN = ""

VALID_HORIZONS = [6, 24, 48, 72]
VALID_GRANULARITIES = [
    "5_minutes",
    "10_minutes",
    "15_minutes",
    "20_minutes",
    "30_minutes",
    "hourly",
]

CSV_HEADERS = [
    "zone",
    "issuedBefore",
    "updatedAt",
    "datetime",
    "horizonMinutes",
    "carbonIntensity",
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


def _format_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fetch_forecast(
    session: requests.Session,
    headers: dict[str, str],
    params: dict[str, str],
    max_retries: int = 4,
) -> dict | None:
    """Fetch one past-forecast snapshot. Returns None on 404 (no forecast available)."""
    for attempt in range(max_retries + 1):
        resp = session.get(API_URL, headers=headers, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 404:
            return None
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


def _load_completed_issuances(csv_path: Path) -> set[str]:
    done: set[str] = set()
    if not csv_path.exists():
        return done
    with csv_path.open(mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = row.get("issuedBefore")
            if ts:
                done.add(ts)
    return done


def extract_past_forecasts(
    *,
    zone: str,
    start_dt: datetime,
    end_dt: datetime,
    issue_step_hours: int,
    horizon_hours: int,
    granularity: str,
    output_path: Path,
    auth_token: str,
    emission_factor_type: str = "lifecycle",
    flow_traced: bool = True,
    resampling_method: str = "FFILL",
    delay_seconds: float = 0.5,
    resume: bool = False,
) -> Path:
    if horizon_hours not in VALID_HORIZONS:
        raise ValueError(f"Unsupported horizon_hours {horizon_hours}; choose from {VALID_HORIZONS}")
    if granularity not in VALID_GRANULARITIES:
        raise ValueError(f"Unsupported granularity {granularity!r}; choose from {VALID_GRANULARITIES}")
    if issue_step_hours < 1:
        raise ValueError("issue_step_hours must be >= 1")

    headers = {"auth-token": auth_token}
    session = requests.Session()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build the list of issuance timestamps to query
    issuances: list[datetime] = []
    cur = start_dt
    step = timedelta(hours=issue_step_hours)
    while cur <= end_dt:
        issuances.append(cur)
        cur += step

    completed = _load_completed_issuances(output_path) if resume else set()
    file_exists_and_resuming = resume and output_path.exists() and output_path.stat().st_size > 0
    mode = "a" if file_exists_and_resuming else "w"

    print(
        f"Extracting past forecasts for zone={zone} (horizon={horizon_hours}h, "
        f"granularity={granularity}, step={issue_step_hours}h) "
        f"from {_format_iso_utc(start_dt)} to {_format_iso_utc(end_dt)} "
        f"({len(issuances)} snapshots, {len(completed)} already saved)...",
        flush=True,
    )

    total_rows = 0
    missing_404 = 0
    null_points = 0

    with output_path.open(mode=mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        if not file_exists_and_resuming:
            writer.writeheader()

        for idx, issue_dt in enumerate(issuances, 1):
            issue_str = _format_iso_utc(issue_dt)
            if issue_str in completed:
                continue

            params = {
                "lastIssuedBefore": issue_str,
                "zone": zone,
                "horizonHours": str(horizon_hours),
                "temporalGranularity": granularity,
                "resamplingMethod": resampling_method,
                "emissionFactorType": emission_factor_type,
                "flowTraced": "true" if flow_traced else "false",
            }

            payload = _fetch_forecast(session, headers, params)
            if payload is None:
                missing_404 += 1
                print(f"  [{idx:4d}/{len(issuances)}] {issue_str} -> 404 (no forecast available)", flush=True)
            else:
                root_zone = payload.get("zone", zone)
                root_ef = payload.get("emissionFactorType", emission_factor_type)
                root_ft = payload.get("flowTraced", flow_traced)
                data_items = payload.get("data", [])

                batch_rows: list[dict] = []
                for item in data_items:
                    dt_str = item.get("datetime")
                    if not dt_str:
                        continue
                    target_dt = _parse_iso_utc(dt_str)
                    horizon_min = int(round((target_dt - issue_dt).total_seconds() / 60.0))
                    val = item.get("value", item.get("carbonIntensity"))
                    if val is None:
                        null_points += 1
                    batch_rows.append(
                        {
                            "zone": root_zone,
                            "issuedBefore": issue_str,
                            "updatedAt": item.get("updatedAt") or "",
                            "datetime": dt_str,
                            "horizonMinutes": horizon_min,
                            "carbonIntensity": "" if val is None else val,
                            "emissionFactorType": root_ef,
                            "flowTraced": root_ft,
                            "isEstimated": item.get("isEstimated", ""),
                            "estimationMethod": item.get("estimationMethod") or "",
                            "source": item.get("source") or "",
                            "isResampled": item.get("isResampled", ""),
                        }
                    )

                writer.writerows(batch_rows)
                f.flush()
                total_rows += len(batch_rows)

                vals = [float(r["carbonIntensity"]) for r in batch_rows if r["carbonIntensity"] != ""]
                if idx == 1 or idx == len(issuances) or idx % 24 == 0:
                    stat = (
                        f"min={min(vals):.1f}, max={max(vals):.1f}"
                        if vals
                        else "no numeric values"
                    )
                    print(
                        f"  [{idx:4d}/{len(issuances)}] {issue_str} -> {len(batch_rows)} pts ({stat})",
                        flush=True,
                    )

            if idx < len(issuances) and delay_seconds > 0:
                time.sleep(delay_seconds)

    print(
        f"Done. Wrote {total_rows} new forecast rows to {output_path} "
        f"(404 snapshots={missing_404}, null points={null_points}).",
        flush=True,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zone", default="IT-NO", help="Electricity Maps zone key (default: IT-NO)")
    parser.add_argument(
        "--start",
        default="2021-05-15T00:00:00Z",
        help="UTC start ISO datetime for lastIssuedBefore (default: 2021-05-15T00:00:00Z)",
    )
    parser.add_argument(
        "--end",
        default="2021-07-31T23:00:00Z",
        help="UTC end ISO datetime for lastIssuedBefore (default: 2021-07-31T23:00:00Z)",
    )
    parser.add_argument(
        "--issue-step-hours",
        type=int,
        default=1,
        help="Hours between consecutive forecast issuance queries (default: 1)",
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=72,
        choices=VALID_HORIZONS,
        help="Forecast horizon in hours (default: 72)",
    )
    parser.add_argument(
        "--granularity",
        default="hourly",
        choices=VALID_GRANULARITIES,
        help="Temporal granularity of forecast points (default: hourly)",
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
        help="Output CSV path (default: data/external/carbon_forecasts_past_<ZONE>_<gran>_h<H>.csv)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Electricity Maps API token (default: CARBON_API_TOKEN env var)",
    )
    parser.add_argument("--delay", type=float, default=0.5, help="Delay (s) between API calls")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted download by skipping issuedBefore timestamps already in output CSV",
    )
    parser.add_argument(
        "--test-chunk",
        action="store_true",
        help="Fetch only 1 single snapshot at --start to verify credentials, schema, and retention",
    )
    args = parser.parse_args()

    token = args.token or os.environ.get("CARBON_API_TOKEN") or DEFAULT_AUTH_TOKEN
    if not token:
        raise SystemExit("Missing API token: pass --token or set CARBON_API_TOKEN.")

    start_dt = _parse_iso_utc(args.start)
    end_dt = start_dt if args.test_chunk else _parse_iso_utc(args.end)
    gran_tag = args.granularity.replace("_minutes", "m")
    default_out = (
        Path("data/external")
        / f"carbon_forecasts_past_{args.zone}_{gran_tag}_h{args.horizon_hours}.csv"
    )
    out_path = Path(args.output) if args.output else default_out

    extract_past_forecasts(
        zone=args.zone,
        start_dt=start_dt,
        end_dt=end_dt,
        issue_step_hours=args.issue_step_hours,
        horizon_hours=args.horizon_hours,
        granularity=args.granularity,
        output_path=out_path,
        auth_token=token,
        emission_factor_type=args.emission_factor,
        resampling_method=args.resampling,
        delay_seconds=args.delay,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
