"""Streamlit dashboard: PM2.5 + fire hotspots for Phetchabun and neighbouring provinces.

Run:  streamlit run app.py
Needs data/features.csv, data/hotspots_app.csv, data/predictions.csv
(python build_features.py && python export_hotspots.py && python train_model.py)
"""
from pathlib import Path

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from common import LOCATIONS

DATA = Path(__file__).parent / "data"
THAI = {"phetchabun": "เพชรบูรณ์", "phitsanulok": "พิษณุโลก", "loei": "เลย",
        "chaiyaphum": "ชัยภูมิ", "nakhon_sawan": "นครสวรรค์"}
MODEL_LABEL = {"persistence": "ใช้ค่าวันนี้ (baseline)", "climatology": "ค่าเฉลี่ยรายเดือน",
               "ridge": "Ridge", "hgb_no_fire": "Boosting (ไม่มี hotspot)", "hgb_all": "Boosting (มี hotspot)"}

# Colour bands roughly follow the Thai PM2.5 24h air-quality index (ug/m3).
BANDS = [(15, "#2f6fdf", "ดีมาก (≤15)"), (25, "#2e9e5b", "ดี (15-25)"), (37.5, "#e0b400", "ปานกลาง (25-37.5)"),
         (75, "#e8731a", "เริ่มมีผลต่อสุขภาพ (37.5-75)"), (1e9, "#d12f2f", "มีผลต่อสุขภาพ (>75)")]


ADVICE = {"ดีมาก (≤15)": "อากาศดีมาก ทำกิจกรรมกลางแจ้งได้ตามปกติ",
          "ดี (15-25)": "อากาศดี ทำกิจกรรมกลางแจ้งได้ตามปกติ",
          "ปานกลาง (25-37.5)": "กลุ่มเสี่ยง (เด็ก ผู้สูงอายุ ผู้มีโรคทางเดินหายใจ) ควรสังเกตอาการ",
          "เริ่มมีผลต่อสุขภาพ (37.5-75)": "ควรลดกิจกรรมกลางแจ้ง และสวมหน้ากากเมื่ออยู่ข้างนอก",
          "มีผลต่อสุขภาพ (>75)": "ควรงดกิจกรรมกลางแจ้ง และอยู่ในอาคาร"}

CSS = """
<style>
.pm-hero{border-radius:18px;padding:22px 26px;color:#fff;margin:4px 0 14px}
.pm-hero .k{font-size:.95rem;opacity:.9}
.pm-hero .v{font-size:3rem;font-weight:700;line-height:1.1;margin:4px 0}
.pm-hero .v small{font-size:1.1rem;font-weight:500;opacity:.9}
.pm-hero .l{font-size:1.15rem;font-weight:600}
.pm-hero .a{font-size:.95rem;margin-top:6px;opacity:.95}
.pm-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:4px 0 8px}
.pm-card{background:#fff;border:1px solid #e6e4dc;border-radius:14px;padding:12px 14px}
.pm-card .n{font-size:.9rem;color:#555}
.pm-card .v{font-size:1.6rem;font-weight:700;margin-top:2px}
.pm-card .d{font-size:.78rem;color:#666}
.pm-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
.pm-badge{display:inline-block;background:#f0efe9;border-radius:999px;padding:3px 10px;font-size:.8rem;color:#444}
</style>
"""


def band(v):
    for hi, color, label in BANDS:
        if v <= hi:
            return color, label
    return BANDS[-1][1], BANDS[-1][2]


st.set_page_config(page_title="PM2.5 + Hotspot เพชรบูรณ์", layout="wide")


@st.cache_data
def load_features():
    return pd.read_csv(DATA / "features.csv", parse_dates=["date"])


@st.cache_data
def load_predictions():
    p = DATA / "predictions.csv"
    return pd.read_csv(p, parse_dates=["date"]) if p.exists() else None


@st.cache_data
def load_hotspots():
    """data/hotspots_app.csv (made by export_hotspots.py). FIRMS timestamps are UTC -> add local date (UTC+7)."""
    hs = pd.read_csv(DATA / "hotspots_app.csv", dtype={"acq_time": str})
    t = (pd.to_datetime(hs["acq_date"]) + pd.to_timedelta(hs["acq_time"].str.zfill(4).str[:2].astype(int), unit="h")
         + pd.to_timedelta(hs["acq_time"].str.zfill(4).str[2:].astype(int), unit="m") + pd.Timedelta(hours=7))
    hs["local_date"] = t.dt.strftime("%Y-%m-%d")
    return hs


def hotspots_on(day: str):
    """Hotspots on a LOCAL (UTC+7) date."""
    hs = load_hotspots()
    return hs.loc[hs["local_date"] == day, ["latitude", "longitude", "frp"]]


@st.cache_data
def next_day_forecast():
    """Next-day PM2.5 per province from the saved Ridge model, using the newest row in features.csv."""
    mp = DATA / "model_ridge.joblib"
    if not mp.exists():
        return None
    bundle = joblib.load(mp)
    df = load_features()
    df = pd.concat([df, pd.get_dummies(df["location"], prefix="prov", dtype=float)], axis=1)
    last = df.sort_values("date").groupby("location").tail(1).copy()
    last["forecast"] = bundle["model"].predict(last[bundle["features"]])
    return last[["location", "date", "pm25", "forecast"]]


def metrics_table(pred):
    y = pred["target"].values
    burn = pred["date"].dt.month.isin((1, 2, 3, 4)).values
    rows = []
    for k, label in MODEL_LABEL.items():
        if k not in pred:
            continue
        p = pred[k].values.astype(float)
        ok = ~np.isnan(p)

        def mae(m):
            m = m & ok
            return float(np.mean(np.abs(y[m] - p[m])))

        def rmse(m):
            m = m & ok
            return float(np.sqrt(np.mean((y[m] - p[m]) ** 2)))
        rows.append({"โมเดล": label, "MAE ทั้งปี": mae(np.ones(len(y), bool)), "RMSE ทั้งปี": rmse(np.ones(len(y), bool)),
                     "MAE ช่วงเผา (ม.ค.-เม.ย.)": mae(burn), "RMSE ช่วงเผา": rmse(burn)})
    return pd.DataFrame(rows).set_index("โมเดล").round(2)


# ----------------------------------------------------------------------------- page
st.markdown(CSS, unsafe_allow_html=True)
st.title("ฝุ่น PM2.5 พรุ่งนี้เป็นยังไง?")
st.caption("พยากรณ์ PM2.5 วันถัดไปของเพชรบูรณ์และจังหวัดรอบข้าง อัปเดตอัตโนมัติทุก 6 ชั่วโมง")

if not (DATA / "features.csv").exists() or not (DATA / "hotspots_app.csv").exists():
    st.error("ยังไม่พบข้อมูล: รัน collect_*.py, build_features.py และ export_hotspots.py ก่อน")
    st.stop()

feat = load_features()
pred = load_predictions()
dmin, dmax = feat["date"].min().date(), feat["date"].max().date()

with st.sidebar:
    st.header("ตัวเลือก")
    prov = st.selectbox("จังหวัด", list(LOCATIONS), format_func=lambda k: THAI.get(k, k))
    day = st.date_input("วันที่", value=dmax, min_value=dmin, max_value=dmax)
    st.caption(f"ข้อมูล: {dmin} ถึง {dmax}")
    st.divider()
    st.caption("ค่า PM2.5 เป็นผลโมเดล CAMS (ผ่าน Open-Meteo) ไม่ใช่ค่าวัดจากสถานีจริง ความละเอียดหยาบ "
               "ยอดฝุ่นช่วงเผาอาจต่ำกว่าสถานีวัดจริง | จุดความร้อนจาก NASA FIRMS (VIIRS)")
    st.caption("[ซอร์สโค้ดบน GitHub](https://github.com/jimmysxvii/pm25-map)")

fc = next_day_forecast()
if fc is not None:
    fc = fc.set_index("location")
    if prov in fc.index:
        r = fc.loc[prov]
        color, label = band(float(r["forecast"]))
        nxt = (r["date"] + pd.Timedelta(days=1)).strftime("%d/%m/%Y")
        st.markdown(
            f"<div class='pm-hero' style='background:{color}'>"
            f"<div class='k'>พยากรณ์ {THAI[prov]} · {nxt}</div>"
            f"<div class='v'>{r['forecast']:.0f} <small>µg/m³</small></div>"
            f"<div class='l'>{label}</div><div class='a'>{ADVICE[label]}</div></div>",
            unsafe_allow_html=True)
    cards = []
    for loc in LOCATIONS:
        if loc not in fc.index:
            continue
        v = float(fc.loc[loc, "forecast"]); now = float(fc.loc[loc, "pm25"])
        c, lab = band(v)
        arrow = "▲" if v > now + 0.5 else ("▼" if v < now - 0.5 else "■")
        cards.append(f"<div class='pm-card'><div class='n'><span class='pm-dot' style='background:{c}'></span>{THAI[loc]}</div>"
                     f"<div class='v'>{v:.0f}</div><div class='d'>{arrow} วันนี้ {now:.0f} · {lab.split(' (')[0]}</div></div>")
    st.markdown(f"<div class='pm-cards'>{''.join(cards)}</div>", unsafe_allow_html=True)
    last = fc["date"].max().strftime("%d/%m/%Y")
    st.markdown(f"<span class='pm-badge'>ข้อมูลล่าสุด {last} · โมเดล Ridge (MAE ≈ 3.6 µg/m³)</span>", unsafe_allow_html=True)

tab_map, tab_pred, tab_season = st.tabs(["🗺️ แผนที่", "📈 ความแม่นของโมเดล", "📅 ฤดูกาล"])

# ------------------------------------------------------------------------------ map
with tab_map:
    day_rows = feat[feat["date"] == pd.Timestamp(day)].set_index("location")
    hs = hotspots_on(str(day))
    lat0, lon0 = LOCATIONS[prov]

    m = folium.Map(location=[lat0, lon0], zoom_start=8, tiles="CartoDB positron")
    folium.Circle([lat0, lon0], radius=100_000, color="#555", weight=1, fill=False, dash_array="6",
                  tooltip="รัศมี 100 กม.").add_to(m)
    for r in hs.itertuples():
        folium.CircleMarker([r.latitude, r.longitude], radius=2.5, color="#c0392b", weight=0, fill=True,
                            fill_opacity=0.65, tooltip=f"FRP {r.frp:.1f} MW").add_to(m)
    for loc, (la, lo) in LOCATIONS.items():
        if loc in day_rows.index:
            v = float(day_rows.loc[loc, "pm25"])
            color, label = band(v)
            folium.CircleMarker([la, lo], radius=14, color="#222", weight=2 if loc == prov else 1, fill=True,
                                fill_color=color, fill_opacity=0.9,
                                tooltip=f"{THAI.get(loc, loc)}: PM2.5 {v:.1f} µg/m³ ({label})").add_to(m)
    map_html = m.get_root().render()
    if hasattr(st, "iframe"):  # newer Streamlit; components.html is deprecated there
        st.iframe(map_html, height=560)
    else:
        components.html(map_html, height=560)

    c1, c2, c3 = st.columns(3)
    if prov in day_rows.index:
        v = float(day_rows.loc[prov, "pm25"])
        c1.metric(f"PM2.5 เฉลี่ยวันนั้น ({THAI[prov]})", f"{v:.1f} µg/m³", band(v)[1])
        c2.metric("hotspot ในรัศมี 100 กม.", int(day_rows.loc[prov, "fire_100km"]))
    c3.metric("hotspot ทั้งพื้นที่ในวันนั้น", len(hs))
    st.caption("วงกลมใหญ่ = ค่า PM2.5 เฉลี่ยรายวันของแต่ละจังหวัด (สีตามระดับ) | จุดแดง = hotspot | "
               "วงประ = รัศมี 100 กม. รอบจังหวัดที่เลือก | วันที่นับตามเวลาไทย")
    st.markdown(" &nbsp; ".join(f"<span class='pm-dot' style='background:{c}'></span>{l}" for _, c, l in BANDS), unsafe_allow_html=True)


# ------------------------------------------------------------------------ predictions
with tab_pred:
    if pred is None:
        st.info("ยังไม่มี data/predictions.csv: รัน python train_model.py ก่อน")
    else:
        st.subheader("เปรียบเทียบโมเดล (ชุดทดสอบ)")
        st.dataframe(metrics_table(pred))
        st.caption(f"ชุดทดสอบ {pred['date'].min().date()} ถึง {pred['date'].max().date()} | เทรนด้วยข้อมูลก่อนหน้านั้นเท่านั้น "
                   "(แบ่งตามเวลา ไม่สุ่ม) | ค่าน้อย = ดี")
        sub = pred[pred["location"] == prov].set_index("date")
        chart = sub[["target", "persistence", "ridge", "hgb_all"]].rename(
            columns={"target": "ค่าจริง (วันถัดไป)", "persistence": MODEL_LABEL["persistence"],
                     "ridge": "Ridge", "hgb_all": MODEL_LABEL["hgb_all"]})
        st.subheader(f"ค่าจริงเทียบค่าทำนาย: {THAI[prov]}")
        st.line_chart(chart)

# ------------------------------------------------------------------------------ season
with tab_season:
    s = feat[feat["location"] == prov].copy()
    s["เดือน"] = s["date"].dt.month
    g = s.groupby("เดือน").agg(pm25=("pm25", "mean"), fire=("fire_100km", "mean"))
    st.subheader(f"PM2.5 เฉลี่ยรายเดือน (ทุกปีรวมกัน): {THAI[prov]}")
    st.bar_chart(g["pm25"].rename("PM2.5 เฉลี่ย (µg/m³)"))
    st.subheader("hotspot เฉลี่ยต่อวัน ในรัศมี 100 กม.")
    st.bar_chart(g["fire"].rename("hotspot ต่อวัน"))
    st.caption("ทั้งสองค่าขึ้นสูงพร้อมกันตามฤดู ซึ่งยังไม่พิสูจน์ว่า hotspot เป็นสาเหตุของฝุ่น "
               "(ดูการทดสอบ ablation.py ใน README)")
