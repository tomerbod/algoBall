"""
iSports API Discovery Script
=============================
Phase 1, Step 1: Probe all known iSports football endpoints to discover
what data is available on the current plan (free trial).

This script will:
1. Test authentication
2. Hit every known football endpoint
3. Print the response status and fields for each
4. Identify which endpoints return useful data for our strategy
"""

import os
import requests
import json
import time
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_KEY = os.getenv("ISPORTS_API_KEY", "")
BASE_URL = "http://api.isportsapi.com"       # iSports uses HTTP, not HTTPS
BACKUP_URL = "http://api2.isportsapi.com"

# All known iSports football endpoints (discovered from documentation)
ENDPOINTS = {
    # --- Live Data ---
    "livescores": "/sport/football/livescores",
    "livescores_changes": "/sport/football/livescores/changes",
    "schedule": "/sport/football/schedule",
    "schedule_modify": "/sport/football/schedule/modify",
    "events": "/sport/football/events",
    "stats": "/sport/football/stats",
    "corner": "/sport/football/corner",
    "lineup": "/sport/football/lineup",
    "livetext": "/sport/football/livetext",
    "injury": "/sport/football/injury",
    "shooting": "/sport/football/shooting",
    "match_insights": "/sport/football/match/insights",

    # --- Stats ---
    "player_stats_match_list": "/sport/football/playerstats/match/list",
    "player_stats_match": "/sport/football/playerstats/match",
    "standings": "/sport/football/standings",
    "topscorer": "/sport/football/topscorer",

    # --- Profile / Reference ---
    "league_basic": "/sport/football/league/basic",
    "team_basic": "/sport/football/team/basic",
    "player_basic": "/sport/football/player/basic",

    # --- Odds (may not be on free plan) ---
    "odds_prematch": "/sport/football/odds/prematch",
    "odds_inplay": "/sport/football/odds/inplay",

    # --- Live Animation (likely requires separate subscription) ---
    "animation_schedule": "/sport/football/animation/schedule",
    "animation_live": "/sport/football/animation/live",
}


def call_endpoint(name: str, path: str, extra_params: dict = None) -> dict:
    """
    Call a single iSports endpoint and return a summary of the response.

    Args:
        name: Human-readable endpoint name
        path: API path (e.g. /sport/football/livescores)
        extra_params: Additional query parameters

    Returns:
        dict with status, keys found, and sample data
    """
    params = {"api_key": API_KEY}
    if extra_params:
        params.update(extra_params)

    url = f"{BASE_URL}{path}"

    try:
        response = requests.get(url, params=params, timeout=15)
        status_code = response.status_code

        # Try to parse JSON
        try:
            data = response.json()
        except Exception:
            return {
                "name": name,
                "path": path,
                "status_code": status_code,
                "error": "Non-JSON response",
                "raw_preview": response.text[:300],
            }

        return {
            "name": name,
            "path": path,
            "status_code": status_code,
            "response_keys": list(data.keys()) if isinstance(data, dict) else f"list[{len(data)}]",
            "code_field": data.get("code"),
            "message_field": data.get("message"),
            "data_type": type(data.get("data")).__name__ if "data" in data else None,
            "data_length": len(data["data"]) if isinstance(data.get("data"), list) else None,
            "data_sample": None,  # Will be filled below
            "full_response": data,
        }

    except requests.exceptions.RequestException as e:
        return {
            "name": name,
            "path": path,
            "status_code": None,
            "error": str(e),
        }


def print_result(result: dict):
    """Pretty-print the result of an endpoint probe."""
    name = result["name"]
    status = result.get("status_code", "N/A")
    code = result.get("code_field", "")
    msg = result.get("message_field", "")

    # Determine if endpoint is accessible
    # iSports uses: code=0 -> success, code=1 -> missing params, code=2 -> not purchased
    if result.get("error"):
        symbol = "X"
        detail = result["error"]
    elif code == 0:
        symbol = "OK"
        data_len = result.get("data_length")
        data_type = result.get("data_type", "?")
        if data_len is not None:
            detail = f"data={data_type}[{data_len}]"
        elif data_type:
            detail = f"data={data_type}"
        else:
            detail = "OK (empty data)"
    elif code == 1:
        symbol = "PARAMS"
        detail = f"needs params: {msg}"
    elif code == 2:
        symbol = "PAID"
        detail = "Not purchased — requires paid plan"
    else:
        symbol = "???"
        detail = f"code={code}, msg={msg}"

    print(f"  [{symbol:>6}] {name:<30} {result['path']:<50} {detail}")


def explore_data_fields(result: dict):
    """If an endpoint returned data, print the fields in the first record."""
    data = result.get("full_response", {}).get("data")
    if not data:
        return

    # Handle list of records
    if isinstance(data, list) and len(data) > 0:
        sample = data[0]
        print(f"\n  --- Sample record from '{result['name']}' ---")
        print(json.dumps(sample, indent=4, ensure_ascii=False)[:2000])
    elif isinstance(data, dict):
        print(f"\n  --- Data from '{result['name']}' ---")
        print(json.dumps(data, indent=4, ensure_ascii=False)[:2000])


def main():
    print("=" * 90)
    print("  iSports API Discovery Script")
    print(f"  Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"  Base URL: {BASE_URL}")
    print(f"  API Key: {API_KEY[:6]}...{API_KEY[-4:]}")
    print("=" * 90)

    # ------------------------------------------------------------------
    # Step 1: Probe all endpoints
    # ------------------------------------------------------------------
    print("\n[Step 1] Probing all known endpoints...\n")

    results = []
    for name, path in ENDPOINTS.items():
        result = call_endpoint(name, path)
        results.append(result)
        print_result(result)
        # Respect rate limit: 10 seconds between calls on free plan
        # Using 1.5s to be safe but not too slow (free plan may be lenient)
        time.sleep(1.5)

    # ------------------------------------------------------------------
    # Step 2: Show sample data from accessible endpoints
    # ------------------------------------------------------------------
    accessible = [r for r in results if r.get("code_field") == 0]

    print(f"\n\n[Step 2] Accessible endpoints: {len(accessible)} / {len(results)}")
    print("-" * 90)

    for result in accessible:
        explore_data_fields(result)

    # ------------------------------------------------------------------
    # Step 3: Summary — which fields do we have?
    # ------------------------------------------------------------------
    print("\n\n[Step 3] Data Availability Summary for Trading Strategy")
    print("=" * 90)

    needed_fields = {
        "Ball X/Y coordinates": False,
        "Dangerous attacks flag": False,
        "Team in possession": False,
        "Current match minute": False,
        "Goals / scoring events": False,
        "Shots on/off target": False,
        "Corners": False,
        "Live score updates": False,
        "Match status (1H/2H/HT)": False,
    }

    # Check livescores for basic match info
    for r in accessible:
        data = r.get("full_response", {}).get("data")
        if not data:
            continue
        sample = data[0] if isinstance(data, list) and len(data) > 0 else data

        if isinstance(sample, dict):
            fields = json.dumps(sample).lower()

            if any(k in fields for k in ["score", "homescore", "awayscore"]):
                needed_fields["Live score updates"] = True
            if any(k in fields for k in ["minute", "matchtime", "time"]):
                needed_fields["Current match minute"] = True
            if any(k in fields for k in ["status", "state", "period"]):
                needed_fields["Match status (1H/2H/HT)"] = True
            if any(k in fields for k in ["goal", "scoring"]):
                needed_fields["Goals / scoring events"] = True
            if any(k in fields for k in ["shot", "shooting"]):
                needed_fields["Shots on/off target"] = True
            if any(k in fields for k in ["corner"]):
                needed_fields["Corners"] = True
            if any(k in fields for k in ["possession"]):
                needed_fields["Team in possession"] = True
            if any(k in fields for k in ["dangerous", "attack"]):
                needed_fields["Dangerous attacks flag"] = True
            if any(k in fields for k in ["coordinat", "position_x", "position_y", "ball_x", "ball_y"]):
                needed_fields["Ball X/Y coordinates"] = True

    print()
    for field, found in needed_fields.items():
        status = "FOUND" if found else "NOT FOUND"
        print(f"  {'[v]' if found else '[X]'} {field:<35} {status}")

    print("\n" + "=" * 90)
    print("  Discovery complete. Review the results above.")
    print("=" * 90)

    # Save full results to JSON for reference
    output_file = "isports_discovery_results.json"
    serializable_results = []
    for r in results:
        entry = {k: v for k, v in r.items() if k != "full_response"}
        # Include full response only for accessible endpoints
        if r.get("code_field") == 0:
            entry["full_response"] = r.get("full_response")
        serializable_results.append(entry)

    with open(output_file, "w") as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    print(f"\n  Full results saved to: {output_file}")


if __name__ == "__main__":
    main()
