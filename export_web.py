"""Export a small JSON file for the static website in web/.

Reads data/features.csv, data/hotspots_app.csv and data/model_ridge.joblib,
writes web/data.json (latest values, next-day forecast, last 30 days, recent hotspots).
Run after build_features.py and export_hotspots.py:  python export_web.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from common import LOCATIONS

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "web" / "data.json"

THAI = {"phetchabun": "เพชรบูรณ์", "phitsanulok": "พิษณุโลก", "loei": "เลย",
        "chaiyaphum": "ชัยภูมิ", "nakhon_sawan": "นครสวรรค์", "phichit": "พิจิตร"}
HISTORY_DAYS = 30
HOTSPOT_DAYS = 7


def r1(x):
    return None if pd.isna(x) else round(float(x), 1)


def model_metrics():
    """MAE of Ridge vs. 'tomorrow = today' on the time-based test set written by train_model.py."""
    p = DATA / "predictions.csv"
    if not p.exists():
        return {"name": "Ridge", "mae": None, "baseline_mae": None, "test_period": None}
    pr = pd.read_csv(p, parse_dates=["date"]).dropna(subset=["target", "ridge", "persistence"])
    mae = (pr["ridge"] - pr["target"]).abs().mean()
    base = (pr["persistence"] - pr["target"]).abs().mean()
    return {"name": "Ridge", "mae": round(float(mae), 2), "baseline_mae": round(float(base), 2),
            "test_period": f"{pr['date'].min():%Y-%m-%d}..{pr['date'].max():%Y-%m-%d}"}


def main():
    feat = pd.read_csv(DATA / "features.csv", parse_dates=["date"])
    bundle = joblib.load(DATA / "model_ridge.joblib")
    dummies = pd.get_dummies(feat["location"], prefix="prov", dtype=float)
    X = pd.concat([feat, dummies], axis=1)

    provinces = []
    for loc, (lat, lon) in LOCATIONS.items():
        rows = X[X["location"] == loc].sort_values("date")
        if rows.empty:
            continue
        last = rows.iloc[[-1]]
        forecast = float(bundle["model"].predict(last[bundle["features"]])[0])
        hist = rows.tail(HISTORY_DAYS)
        lr = last.iloc[0]
        provinces.append({
            "id": loc, "name": THAI.get(loc, loc), "lat": lat, "lon": lon,
            "date": lr["date"].strftime("%Y-%m-%d"),
            "pm25": r1(lr["pm25"]), "pm25_max": r1(lr["pm25_max"]),
            "temp": r1(lr["temp"]), "rh": r1(lr["rh"]), "wind": r1(lr["wind"]),
            "fire_100km": int(lr["fire_100km"]),
            "forecast": round(forecast, 1),
            "history": [{"date": d.strftime("%Y-%m-%d"), "pm25": r1(v)}
                        for d, v in zip(hist["date"], hist["pm25"])],
        })

    hs = pd.read_csv(DATA / "hotspots_app.csv", usecols=["latitude", "longitude", "acq_date", "frp"])
    latest = feat["date"].max()
    cutoff = (latest - pd.Timedelta(days=HOTSPOT_DAYS - 1)).strftime("%Y-%m-%d")
    hs = hs[hs["acq_date"] >= cutoff]
    hotspots = [[round(a, 4), round(b, 4), d, r1(f)] for a, b, d, f in
                zip(hs["latitude"], hs["longitude"], hs["acq_date"], hs["frp"])]

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "latest_date": latest.strftime("%Y-%m-%d"),
        "model": model_metrics(),
        "provinces": provinces,
        "hotspots": hotspots,
        "hotspot_days": HOTSPOT_DAYS,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB): {len(provinces)} provinces, "
          f"{len(hotspots)} hotspots since {cutoff}, latest {out['latest_date']}")


if __name__ == "__main__":
    main()
