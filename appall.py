import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

# ==============================================================================
# 1. ค่าคงที่และพารามิเตอร์ประจำสถานีตำบลบางปลาสร้อย
# ==============================================================================
st.set_page_config(
    page_title="ระบบพยากรณ์ระดับน้ำทะเลหนุน & แผนที่จุดเสี่ยง ต.บางปลาสร้อย",
    page_icon="🌊",
    layout="wide",
)

STATION_TITLE = "สถานีตรวจวัดระดับน้ำ ลานอเนกประสงค์ติดทะเล ต.บางปลาสร้อย อ.เมืองชลบุรี"
DEFAULT_BPS_API_URL = "http://119.59.118.223/api/water-level/"
GEOJSON_FILE_PATH = "bangplasoi_rd02.geojson"

# พารามิเตอร์ฐานฮาร์มอนิกพื้นที่ตำบลบางปลาสร้อย (Sensor Datum)
DEFAULT_H0 = 0.92          # ระดับน้ำเฉลี่ยฐาน (ม.)
DEFAULT_A_PRIMARY = 0.84   # แอมพลิจูดน้ำขึ้นหลัก (ม.)
DEFAULT_A_SECONDARY = 0.42 # แอมพลิจูดน้ำขึ้นรอง (ม.)
DEFAULT_T_HALF = 360.0     # คาบน้ำขึ้นครึ่งรอบมาตรฐาน (360 นาที)

# ตัวกรองสัญญาณ Fresh-Jump Rolling Anchor
FRESH_TOL_M = 0.005        # ขยับจุดตรึงเมื่อระดับน้ำเปลี่ยนจริง > 0.5 ซม.
SPIKE_LIMIT_M = 0.80       # กรองสัญญาณกระโดดผิดปกติเกิน 80 ซม.

# เกณฑ์แจ้งเตือนภาพรวมระดับสถานี
DEFAULT_WARN_STATION = 1.86
DEFAULT_CRIT_STATION = 1.97

# ข้อมูลพิกัด 17 สายทางเสี่ยงน้ำท่วม ต.บางปลาสร้อย (Fallback กรณีไม่พบไฟล์ .geojson แยก)
EMBEDDED_ROADS_GEOJSON = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "properties": {"id": 1, "name": "วงเวียนเรือใบ", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.974615, 13.363506], [100.974712, 13.363709], [100.974932, 13.363751], [100.975077, 13.363589], [100.975013, 13.363391], [100.974798, 13.363354], [100.974615, 13.363506]]}},
        {"type": "Feature", "properties": {"id": 2, "name": "ถนนเลียบสะพานแลนด์มาร์ค ตอนที่ 1", "overflow_level": 1.95, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.974932, 13.363751], [100.975425, 13.365102], [100.975918, 13.366451]]}},
        {"type": "Feature", "properties": {"id": 3, "name": "ถนนเลียบสะพานแลนด์มาร์ค ตอนที่ 2", "overflow_level": 1.95, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.975918, 13.366451], [100.976512, 13.367910], [100.977105, 13.369380]]}},
        {"type": "Feature", "properties": {"id": 4, "name": "ถนนเลียบสะพานแลนด์มาร์ค ตอนที่ 3", "overflow_level": 2.00, "critical_level": 2.08}, "geometry": {"type": "LineString", "coordinates": [[100.977105, 13.369380], [100.977780, 13.370920], [100.978450, 13.372410]]}},
        {"type": "Feature", "properties": {"id": 5, "name": "ซอยเลียบชายทะเล 1 (ชุมชนริมทะเล)", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.975077, 13.363589], [100.976120, 13.363310], [100.977180, 13.363050]]}},
        {"type": "Feature", "properties": {"id": 6, "name": "หมู่บ้านนทีทอง ซอย 1", "overflow_level": 1.92, "critical_level": 2.02}, "geometry": {"type": "LineString", "coordinates": [[100.976210, 13.365220], [100.977350, 13.364910], [100.978410, 13.364620]]}},
        {"type": "Feature", "properties": {"id": 7, "name": "หมู่บ้านนทีทอง ซอย 2", "overflow_level": 1.92, "critical_level": 2.02}, "geometry": {"type": "LineString", "coordinates": [[100.976480, 13.365890], [100.977620, 13.365580], [100.978680, 13.365290]]}},
        {"type": "Feature", "properties": {"id": 8, "name": "ซอยบางปลาสร้อย 2 (ช่วงปลายซอยติดทะเล)", "overflow_level": 1.95, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.977180, 13.363050], [100.978540, 13.362710], [100.979890, 13.362380]]}},
        {"type": "Feature", "properties": {"id": 9, "name": "ซอยบางปลาสร้อย 4", "overflow_level": 1.95, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.977520, 13.363950], [100.978850, 13.363620], [100.980120, 13.363290]]}},
        {"type": "Feature", "properties": {"id": 10, "name": "วงเวียนปลาฉลาม", "overflow_level": 1.98, "critical_level": 2.06}, "geometry": {"type": "LineString", "coordinates": [[100.978310, 13.372480], [100.978450, 13.372690], [100.978680, 13.372720], [100.978810, 13.372540], [100.978720, 13.372340], [100.978490, 13.372310], [100.978310, 13.372480]]}},
        {"type": "Feature", "properties": {"id": 11, "name": "ถนนพระยาสัจจา (ช่วงแยกโรงพยาบาลเอกชล - สะพานชลมารควิถี)", "overflow_level": 2.00, "critical_level": 2.08}, "geometry": {"type": "LineString", "coordinates": [[100.978810, 13.372540], [100.980250, 13.372150], [100.981720, 13.371780]]}},
        {"type": "Feature", "properties": {"id": 12, "name": "ถนนพระยาสัจจา (ช่วงซอยนทีทอง - แยกคีรี)", "overflow_level": 2.02, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.978410, 13.364620], [100.979950, 13.364210], [100.981480, 13.363820]]}},
        {"type": "Feature", "properties": {"id": 13, "name": "ถนนมนตเสวี (ช่วงหน้าเทศบาลตำบลบางปลาสร้อย)", "overflow_level": 2.02, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.979890, 13.362380], [100.981350, 13.362020], [100.982810, 13.361680]]}},
        {"type": "Feature", "properties": {"id": 14, "name": "ซอยเทศบาลบางปลาสร้อย 1", "overflow_level": 1.96, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.980420, 13.362250], [100.980780, 13.363410], [100.981120, 13.364550]]}},
        {"type": "Feature", "properties": {"id": 15, "name": "ซอยท่าเรือพลี (ช่วงลานอเนกประสงค์ - สะพานปลา)", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.974615, 13.363506], [100.973520, 13.363780], [100.972410, 13.364050]]}},
        {"type": "Feature", "properties": {"id": 16, "name": "ถนนเลียบชายทะเล (ช่วงสะพานชลมารควิถี ตอนต้น)", "overflow_level": 1.95, "critical_level": 2.04}, "geometry": {"type": "LineString", "coordinates": [[100.974798, 13.363354], [100.974150, 13.361980], [100.973510, 13.360620]]}},
        {"type": "Feature", "properties": {"id": 17, "name": "ซอยร่วมใจพัฒนา (ชุมชนหลังตลาดบางปลาสร้อย)", "overflow_level": 2.05, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.981480, 13.363820], [100.982650, 13.363510], [100.983820, 13.363200]]}},
    ],
}


# ==============================================================================
# 2. ฟังก์ชันจัดการเวลา ประเทศไทย (Asia/Bangkok) และการอ่านข้อมูล
# ==============================================================================
THAI_TZ = timezone(timedelta(hours=7))
THAI_MONTHS = {
    "ม.ค.": 1, "ก.พ.": 2, "มี.ค.": 3, "เม.ย.": 4, "พ.ค.": 5, "มิ.ย.": 6,
    "ก.ค.": 7, "ส.ค.": 8, "ก.ย.": 9, "ต.ค.": 10, "พ.ย.": 11, "ธ.ค.": 12,
}


def now_thailand() -> datetime:
    return datetime.now(THAI_TZ).replace(tzinfo=None)


def parse_thai_or_iso_datetime(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return pd.NaT
    if isinstance(val, (pd.Timestamp, datetime)):
        dt = pd.Timestamp(val).to_pydatetime().replace(tzinfo=None)
        if dt.year > 2400:
            dt = dt.replace(year=dt.year - 543)
        return dt

    s = str(val).strip()
    if not s or s.lower() == "nan":
        return pd.NaT

    # 1) รูปแบบเดือนย่อภาษาไทย เช่น "02 ธ.ค. 2569 14:38:04"
    m_th = re.match(r"^(\d{1,2})\s+([^\s]+)\s+(\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m_th:
        d, mon_th, y, hr, mn, sec = m_th.groups()
        mon = THAI_MONTHS.get(mon_th)
        if mon:
            y_int = int(y) - 543 if int(y) > 2400 else int(y)
            return datetime(y_int, mon, int(d), int(hr), int(mn), int(sec) if sec else 0)

    # 2) รูปแบบ DD/MM/YYYY HH:MM(:SS) ทั้ง พ.ศ. และ ค.ศ.
    m_dmy = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m_dmy:
        d, mon, y, hr, mn, sec = m_dmy.groups()
        y_int = int(y) - 543 if int(y) > 2400 else int(y)
        return datetime(y_int, int(mon), int(d), int(hr), int(mn), int(sec) if sec else 0)

    # 3) รูปแบบ ISO 8601 (YYYY-MM-DD...)
    dt_parsed = pd.to_datetime(s, errors="coerce")
    if pd.notna(dt_parsed):
        if getattr(dt_parsed, "tzinfo", None) is not None:
            dt_parsed = dt_parsed.tz_convert(THAI_TZ).tz_localize(None)
        py_dt = dt_parsed.to_pydatetime()
        if py_dt.year > 2400:
            py_dt = py_dt.replace(year=py_dt.year - 543)
        return py_dt

    return pd.NaT


def parse_time_dt(time_str: str):
    t_clean = str(time_str).strip().replace("น.", "").strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t_clean, fmt), fmt
        except ValueError:
            continue
    return None, "%H:%M"


@st.cache_data(ttl=300, show_spinner=False)
def load_tide_table(filepath: str = "tide_table.csv") -> pd.DataFrame:
    if os.path.exists(filepath):
        for enc in ("utf-8-sig", "utf-8", "cp874", "tis-620"):
            try:
                df_t = pd.read_csv(filepath, encoding=enc)
                break
            except Exception:
                df_t = None
        if df_t is not None and {"date", "peak_time"}.issubset(df_t.columns):
            df_t["date"] = df_t["date"].astype(str).str.strip()
            df_t["peak_time"] = df_t["peak_time"].astype(str).str.strip()
            if "peak_round" not in df_t.columns:
                df_t["peak_round"] = df_t.groupby("date").cumcount() + 1
            return df_t

    today_s = now_thailand().strftime("%Y-%m-%d")
    return pd.DataFrame({
        "date": [today_s],
        "peak_round": [1],
        "peak_time": ["09:30"],
    })


def select_best_tide_round(df_tide: pd.DataFrame, target_date: str, ref_dt: datetime):
    sub = df_tide[df_tide["date"] == target_date].copy()
    if sub.empty:
        return "09:30", 1, 1
    total_rounds = len(sub)
    if total_rounds == 1:
        row = sub.iloc[0]
        return str(row["peak_time"]), int(row["peak_round"]), 1

    best_row = sub.iloc[-1]
    for _, r in sub.iterrows():
        p_dt, _ = parse_time_dt(r["peak_time"])
        if p_dt is not None:
            full_p = datetime.strptime(f"{target_date} {p_dt.strftime('%H:%M')}", "%Y-%m-%d %H:%M")
            if ref_dt <= full_p + timedelta(minutes=60):
                best_row = r
                break
    return str(best_row["peak_time"]), int(best_row["peak_round"]), total_rounds


# ==============================================================================
# 3. ดึงข้อมูลจาก API บางปลาสร้อย (ดึง water_level เท่านั้น ไม่ใช้ measure_level)
# ==============================================================================
@st.cache_data(ttl=120, show_spinner=False)
def fetch_bangplasoi_api(api_url: str, timeout: int = 15) -> pd.DataFrame:
    resp = requests.get(api_url, timeout=timeout, headers={"Accept": "application/json"})
    resp.raise_for_status()
    payload = resp.json()

    if isinstance(payload, dict):
        if "results" in payload and isinstance(payload["results"], list):
            records = payload["results"]
        elif "data" in payload and isinstance(payload["data"], list):
            records = payload["data"]
        else:
            records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("รูปแบบข้อมูล JSON จาก API ไม่ถูกต้อง")

    raw_df = pd.DataFrame(records)
    return extract_bangplasoi_timeseries(raw_df)


def extract_bangplasoi_timeseries(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["dt", "wl_m", "battery_pct", "temp_c"])

    df = raw_df.copy()
    # หาคอลัมน์เวลา
    time_col = None
    for cand in ["timestamp", "วัน-เวลา", "datetime", "created_at", "date_time"]:
        if cand in df.columns:
            time_col = cand
            break
    if time_col is None:
        raise KeyError("ไม่พบคอลัมน์ timestamp / วัน-เวลา ในข้อมูลเซ็นเซอร์")

    # หาคอลัมน์ระดับน้ำจริง (ให้ความสำคัญกับ water_level ก่อน เพื่อไม่ให้ไปหยิบ measure_level)
    wl_col = None
    for cand in ["water_level", "watet_level", "ระดับน้ำตรวจวัด (cm)", "ระดับน้ำตรวจวัด", "wl_cm"]:
        if cand in df.columns:
            wl_col = cand
            break
    if wl_col is None:
        raise KeyError("ไม่พบคอลัมน์ water_level หรือ ระดับน้ำตรวจวัด ในข้อมูลเซ็นเซอร์")

    df["dt"] = df[time_col].apply(parse_thai_or_iso_datetime)
    wl_num = pd.to_numeric(df[wl_col], errors="coerce")

    # แปลงหน่วยเซนติเมตร (cm) เป็นเมตร (m)
    is_already_meter = "(ม.)" in str(wl_col) or "(m)" in str(wl_col).lower()
    df["wl_m"] = wl_num if is_already_meter else (wl_num / 100.0)

    bat_col = next((c for c in ["battery_percent", "ระดับแบตเตอรี่ (%)", "battery"] if c in df.columns), None)
    temp_col = next((c for c in ["temperature", "อุณหภูมิ (°C)", "temp"] if c in df.columns), None)

    df["battery_pct"] = pd.to_numeric(df[bat_col], errors="coerce") if bat_col else np.nan
    df["temp_c"] = pd.to_numeric(df[temp_col], errors="coerce") if temp_col else np.nan

    df_clean = (
        df[df["dt"].notna() & df["wl_m"].notna()]
        .sort_values("dt")
        .drop_duplicates(subset=["dt"], keep="last")
        .reset_index(drop=True)
    )
    return df_clean


# ==============================================================================
# 4. แบบจำลองฮาร์มอนิก Fresh-Jump Rolling Anchor (ช่วงข้อมูลจริง 0-180 นาที)
# ==============================================================================
def harmonic_astro(t, H0=DEFAULT_H0, A=DEFAULT_A_PRIMARY, T_half=DEFAULT_T_HALF):
    return H0 + A * np.cos(np.pi * (t - 300.0) / T_half)


def harmonic_anchored(t, t_anchor, h_anchor, A_base=DEFAULT_A_PRIMARY, T_half=DEFAULT_T_HALF):
    return h_anchor + A_base * (
        np.cos(np.pi * (t - 300.0) / T_half) - np.cos(np.pi * (t_anchor - 300.0) / T_half)
    )


def compute_fresh_jump_rolling_anchor(
    t_obs,
    h_obs,
    A_base=DEFAULT_A_PRIMARY,
    H0_base=DEFAULT_H0,
    T_half=DEFAULT_T_HALF,
    fresh_tol=FRESH_TOL_M,
    spike_limit=SPIKE_LIMIT_M,
):
    valid_t, valid_h = [], []
    spike_count = 0

    for t_val, h_val in zip(t_obs, h_obs):
        if np.isnan(t_val) or np.isnan(h_val):
            continue
        if len(valid_h) > 0 and abs(h_val - valid_h[-1]) > spike_limit:
            spike_count += 1
            continue
        valid_t.append(float(t_val))
        valid_h.append(float(h_val))

    if len(valid_h) == 0:
        t_anchor = 0.0
        h_anchor = float(harmonic_astro(0.0, H0=H0_base, A=A_base, T_half=T_half))
        return t_anchor, h_anchor, [], [], spike_count

    t_anchor = valid_t[0]
    h_anchor = valid_h[0]
    for i in range(1, len(valid_h)):
        if abs(valid_h[i] - valid_h[i - 1]) > fresh_tol:
            t_anchor = valid_t[i]
            h_anchor = valid_h[i]

    return t_anchor, h_anchor, valid_t, valid_h, spike_count


# ==============================================================================
# 5. โหลดข้อมูล GeoJSON 17 สายทาง และประเมินผลกระทบระดับน้ำท่วมรายสายทาง
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_bangplasoi_roads_geojson(filepath: str = GEOJSON_FILE_PATH) -> dict:
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return EMBEDDED_ROADS_GEOJSON


def evaluate_roads_impact(geojson_data: dict, predicted_peak_m: float, datum_offset: float = 0.0):
    rows = []
    map_features = []

    for idx, feat in enumerate(geojson_data.get("features", []), start=1):
        props = feat.get("properties", {})
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])

        road_id = props.get("id", idx)
        road_name = props.get("name", f"สายทางที่ {idx}")
        overflow_lv = float(props.get("overflow_level", 1.95)) + datum_offset
        critical_lv = float(props.get("critical_level", 2.05)) + datum_offset

        diff_overflow = predicted_peak_m - overflow_lv
        diff_critical = predicted_peak_m - critical_lv

        if predicted_peak_m >= critical_lv:
            status_code = "critical"
            status_label = "🔴 วิกฤต (น้ำท่วมขังสูง)"
            severity_rank = 1
            color_rgba = [220, 38, 38, 235]     # แดงเข้ม
            width_px = 7
        elif predicted_peak_m >= overflow_lv:
            status_code = "overflow"
            status_label = "🟠 น้ำเริ่มล้นตลิ่ง/ผิวทาง"
            severity_rank = 2
            color_rgba = [245, 158, 11, 235]    # ส้มอำพัน
            width_px = 6
        else:
            status_code = "normal"
            status_label = "🟢 ปกติ (ต่ำกว่าเกณฑ์ล้น)"
            severity_rank = 3
            color_rgba = [22, 163, 74, 210]     # เขียว
            width_px = 4

        rows.append({
            "รหัส": road_id,
            "ชื่อสายทาง / จุดเสี่ยง": road_name,
            "เกณฑ์น้ำเริ่มล้น (ม.)": round(overflow_lv, 2),
            "เกณฑ์วิกฤต (ม.)": round(critical_lv, 2),
            "คาดการณ์สูงสุด (ม.)": round(predicted_peak_m, 2),
            "ส่วนต่างเกณฑ์ล้น (ม.)": round(diff_overflow, 2),
            "สถานะประเมิน": status_label,
            "_severity": severity_rank,
            "_status_code": status_code,
        })

        # รองรับทั้ง LineString และ MultiLineString สำหรับ PyDeck PathLayer
        if geom.get("type") == "LineString" and len(coords) >= 2:
            map_features.append({
                "id": road_id,
                "name": road_name,
                "path": coords,
                "overflow_str": f"{overflow_lv:.2f} ม.",
                "critical_str": f"{critical_lv:.2f} ม.",
                "peak_str": f"{predicted_peak_m:.2f} ม.",
                "diff_str": f"{diff_overflow:+.2f} ม.",
                "status_label": status_label,
                "color": color_rgba,
                "width": width_px,
            })
        elif geom.get("type") == "MultiLineString":
            for seg in coords:
                if len(seg) >= 2:
                    map_features.append({
                        "id": road_id,
                        "name": road_name,
                        "path": seg,
                        "overflow_str": f"{overflow_lv:.2f} ม.",
                        "critical_str": f"{critical_lv:.2f} ม.",
                        "peak_str": f"{predicted_peak_m:.2f} ม.",
                        "diff_str": f"{diff_overflow:+.2f} ม.",
                        "status_label": status_label,
                        "color": color_rgba,
                        "width": width_px,
                    })

    df_roads = pd.DataFrame(rows).sort_values(["_severity", "เกณฑ์น้ำเริ่มล้น (ม.)", "รหัส"]).reset_index(drop=True)
    return df_roads, map_features


# ==============================================================================
# 6. ส่วนติดต่อผู้ใช้ (Sidebar & Main Dashboard)
# ==============================================================================
st.title(f"🌊 {STATION_TITLE}")
st.caption("ระบบพยากรณ์ระดับน้ำทะเลหนุนล่วงหน้า (Fresh-Jump Rolling Anchor) และประเมินพื้นที่เสี่ยงน้ำล้นตลิ่ง 17 สายทาง")

df_tide = load_tide_table("tide_table.csv")
roads_geojson = load_bangplasoi_roads_geojson(GEOJSON_FILE_PATH)

with st.sidebar:
    st.header("🌐 1. แหล่งข้อมูลตรวจวัด")
    data_mode = st.radio(
        "เลือกแหล่งข้อมูล",
        ["ดึงข้อมูลสดจาก API บางปลาสร้อย", "อัปโหลดไฟล์ CSV / Excel"],
        index=0,
    )
    api_url = st.text_input("URL API บางปลาสร้อย", value=DEFAULT_BPS_API_URL)
    auto_refresh = st.checkbox("🔄 อัปเดตอัตโนมัติทุก 5 นาที", value=True)
    if st.button("⚡ รีเฟรชข้อมูลล่าสุดทันที"):
        st.cache_data.clear()

    uploaded_file = None
    if data_mode == "อัปโหลดไฟล์ CSV / Excel":
        uploaded_file = st.file_uploader("อัปโหลดไฟล์ข้อมูล (.csv / .xlsx)", type=["csv", "xlsx"])

    st.divider()
    st.header("⚙️ 2. พารามิเตอร์พยากรณ์")
    now_th = now_thailand()
    today_str = now_th.strftime("%Y-%m-%d")
    avail_dates = sorted(list(set(df_tide["date"].tolist() + [today_str])))
    default_idx = avail_dates.index(today_str) if today_str in avail_dates else len(avail_dates) - 1
    selected_date = st.selectbox("วันที่พยากรณ์", avail_dates, index=default_idx)

    auto_peak_str, peak_round, total_rounds = select_best_tide_round(df_tide, selected_date, now_th)
    peak_time_input = st.text_input("เวลาน้ำขึ้นสูงสุดอ้างอิง (HH:MM)", value=auto_peak_str)

    default_A = DEFAULT_A_PRIMARY if (total_rounds == 1 or peak_round == 1) else DEFAULT_A_SECONDARY
    H0_base = st.number_input("ค่าฐาน H₀ (เมตร)", value=DEFAULT_H0, step=0.01, format="%.2f")
    A_base = st.number_input("แอมพลิจูดฐาน A (เมตร)", value=default_A, step=0.01, format="%.2f")
    datum_offset = st.number_input("Datum Offset (เมตร)", value=0.00, step=0.05, format="%.2f")

    st.divider()
    st.header("🚨 3. เกณฑ์แจ้งเตือนระดับสถานี")
    warn_station = st.number_input("เกณฑ์เฝ้าระวังสถานี (ม.)", value=DEFAULT_WARN_STATION + datum_offset, step=0.01)
    crit_station = st.number_input("เกณฑ์วิกฤตสถานี (ม.)", value=DEFAULT_CRIT_STATION + datum_offset, step=0.01)

# โหลดข้อมูลจาก API หรือไฟล์อัปโหลด
df_sensor = pd.DataFrame()
data_source_note = ""

if data_mode == "ดึงข้อมูลสดจาก API บางปลาสร้อย":
    try:
        df_sensor = fetch_bangplasoi_api(api_url)
        data_source_note = f"เชื่อมต่อ Live API ({api_url}) สำเร็จ"
    except Exception as e:
        st.warning(f"⚠️ ไม่สามารถดึงข้อมูลจาก API ได้ชั่วคราว ({e}) — ระบบแสดงเส้นพยากรณ์ฐานฮาร์มอนิกประจำวัน")
else:
    if uploaded_file is not None:
        raw_up = pd.read_csv(uploaded_file) if uploaded_file.name.lower().endswith(".csv") else pd.read_excel(uploaded_file)
        df_sensor = extract_bangplasoi_timeseries(raw_up)
        data_source_note = f"อ่านข้อมูลจากไฟล์ {uploaded_file.name}"
    else:
        st.info("📂 กรุณาอัปโหลดไฟล์ CSV หรือ Excel ของสถานีบางปลาสร้อยในแถบด้านซ้าย")

# กำหนดหน้าต่างเวลา 300 นาที (0 = T-5 ชม., 180 = T-2 ชม., 300 = Peak Time)
peak_dt_obj, _ = parse_time_dt(peak_time_input)
if peak_dt_obj is None:
    peak_dt_obj = datetime.strptime("09:30", "%H:%M")
peak_hhmm = peak_dt_obj.strftime("%H:%M")

t_peak_full = datetime.strptime(f"{selected_date} {peak_hhmm}", "%Y-%m-%d %H:%M")
t_start_full = t_peak_full - timedelta(minutes=300)
t_cutoff_180 = t_start_full + timedelta(minutes=180)
full_times_301 = [(t_start_full + timedelta(minutes=m)).strftime("%H:%M") for m in range(301)]
full_dates_301 = [(t_start_full + timedelta(minutes=m)).strftime("%Y-%m-%d") for m in range(301)]

H0_adj = H0_base + datum_offset
obs_minutes, obs_levels = [], []
latest_sensor_info = "ไม่มีข้อมูลในช่วงนาทีที่ 0–180"

if not df_sensor.empty:
    df_sensor["wl_adj"] = df_sensor["wl_m"] + datum_offset
    # ใช้ข้อมูลจริงเฉพาะช่วงนาทีที่ 0 ถึง 180 (ก่อนเวลาน้ำขึ้นสูงสุด 2 ชั่วโมง)
    win_df = df_sensor[(df_sensor["dt"] >= t_start_full) & (df_sensor["dt"] <= t_cutoff_180)].copy()
    if not win_df.empty:
        win_df["min_idx"] = (win_df["dt"] - t_start_full).dt.total_seconds() / 60.0
        obs_minutes = win_df["min_idx"].tolist()
        obs_levels = win_df["wl_adj"].tolist()
        last_r = win_df.iloc[-1]
        bat_txt = f" | แบตเตอรี่ {last_r['battery_pct']:.0f}%" if pd.notna(last_r["battery_pct"]) else ""
        temp_txt = f" | อุณหภูมิ {last_r['temp_c']:.1f}°C" if pd.notna(last_r["temp_c"]) else ""
        latest_sensor_info = f"ข้อมูลล่าสุดเวลา {last_r['dt'].strftime('%H:%M')} น. = {last_r['wl_adj']:.2f} ม.{bat_txt}{temp_txt}"
    else:
        last_any = df_sensor.iloc[-1]
        latest_sensor_info = (
            f"ข้อมูลล่าสุดในระบบคือ {last_any['dt'].strftime('%d/%m/%Y %H:%M')} ({last_any['wl_adj']:.2f} ม.) "
            f"ซึ่งอยู่นอกกรอบ 0–180 นาทีของรอบนี้ ({t_start_full.strftime('%H:%M')}–{t_cutoff_180.strftime('%H:%M')} น.)"
        )

t_anchor, h_anchor, valid_t, valid_h, spike_count = compute_fresh_jump_rolling_anchor(
    obs_minutes, obs_levels, A_base=A_base, H0_base=H0_adj, T_half=DEFAULT_T_HALF
)

t_forecast = np.arange(int(round(t_anchor)), 301, 1, dtype=float)
h_forecast = harmonic_anchored(t_forecast, t_anchor, h_anchor, A_base=A_base, T_half=DEFAULT_T_HALF)

t_full = np.arange(0, 301, 1, dtype=float)
h_astro = harmonic_astro(t_full, H0=H0_adj, A=A_base, T_half=DEFAULT_T_HALF)

predicted_peak = float(h_forecast[-1])
astro_peak = float(H0_adj + A_base)
surge_diff = predicted_peak - astro_peak
anchor_time_str = (t_start_full + timedelta(minutes=int(round(t_anchor)))).strftime("%H:%M")

# ประเมินผลกระทบรายสายทางทั้ง 17 เส้นทาง
df_roads_eval, map_features = evaluate_roads_impact(roads_geojson, predicted_peak, datum_offset=datum_offset)
n_crit_roads = int((df_roads_eval["_status_code"] == "critical").sum())
n_over_roads = int((df_roads_eval["_status_code"] == "overflow").sum())
n_norm_roads = int((df_roads_eval["_status_code"] == "normal").sum())

# ==============================================================================
# 7. การ์ดสรุปผล KPI และแบนเนอร์แจ้งเตือน
# ==============================================================================
st.info(f"📡 **สถานะข้อมูลตรวจวัด:** {data_source_note} | {latest_sensor_info}")

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    label="จุดตรึงล่าสุด (Rolling Anchor)",
    value=f"{h_anchor:.2f} ม.",
    delta=f"เวลา {anchor_time_str} น. (นาทีที่ {int(round(t_anchor))})",
)
c2.metric(
    label=f"พยากรณ์ระดับน้ำสูงสุด ({peak_hhmm} น.)",
    value=f"{predicted_peak:.2f} ม.",
    delta=f"Surge {surge_diff:+.2f} ม. จากฐาน {astro_peak:.2f} ม.",
)
c3.metric(
    label="สายทางเสี่ยงน้ำท่วม (จาก 17 สายทาง)",
    value=f"{n_crit_roads + n_over_roads} / 17 สายทาง",
    delta=f"วิกฤต {n_crit_roads} | เริ่มล้น {n_over_roads} | ปกติ {n_norm_roads}",
    delta_color="inverse" if (n_crit_roads + n_over_roads) > 0 else "normal",
)
c4.metric(
    label="ส่วนต่างเกณฑ์วิกฤตสถานี",
    value=f"{predicted_peak - crit_station:+.2f} ม.",
    delta=f"เกณฑ์วิกฤตสถานี {crit_station:.2f} ม.",
)

if predicted_peak >= crit_station or n_crit_roads > 0:
    st.error(
        f"🚨 **แจ้งเตือนระดับวิกฤต:** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** เวลา **{peak_hhmm} น.** "
        f"ส่งผลให้มีสายทางเสี่ยงเข้าสู่เกณฑ์วิกฤต **{n_crit_roads} สายทาง** และน้ำเริ่มล้นผิวทาง **{n_over_roads} สายทาง**"
    )
elif predicted_peak >= warn_station or n_over_roads > 0:
    st.warning(
        f"⚠️ **แจ้งเตือนเฝ้าระวัง:** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** เวลา **{peak_hhmm} น.** "
        f"พบสายทางที่ระดับน้ำเริ่มล้นตลิ่ง/ผิวทาง **{n_over_roads} สายทาง**"
    )
else:
    st.success(
        f"✅ **สถานการณ์ปกติ:** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** เวลา **{peak_hhmm} น.** "
        f"ทุกสายทางทั้ง 17 จุดอยู่ในเกณฑ์ปลอดภัย"
    )

# ==============================================================================
# 8. ส่วนแสดงผลแผนที่เส้นทางเสี่ยงน้ำท่วม (PyDeck) + ตาราง 17 สายทาง
# ==============================================================================
st.subheader("🗺️ แผนที่และตารางประเมินผลกระทบ 17 สายทางเสี่ยงน้ำท่วม ต.บางปลาสร้อย")

col_map, col_tbl = st.columns([1.15, 1.0])

with col_map:
    # หมุดตำแหน่งสถานีตรวจวัดลานอเนกประสงค์ติดทะเล
    station_df = pd.DataFrame([{
        "name": "📍 สถานีตรวจวัดลานอเนกประสงค์ติดทะเล",
        "lon": 100.974854,
        "lat": 13.363404,
        "status_label": f"คาดการณ์สูงสุด {predicted_peak:.2f} ม. @ {peak_hhmm} น.",
        "overflow_str": f"{warn_station:.2f} ม. (เฝ้าระวัง)",
        "critical_str": f"{crit_station:.2f} ม. (วิกฤต)",
        "peak_str": f"{predicted_peak:.2f} ม.",
        "diff_str": f"{predicted_peak - crit_station:+.2f} ม.",
    }])

    road_layer = pdk.Layer(
        "PathLayer",
        data=map_features,
        get_path="path",
        get_color="color",
        get_width="width",
        width_units="pixels",
        pickable=True,
        auto_highlight=True,
    )

    station_layer = pdk.Layer(
        "ScatterplotLayer",
        data=station_df,
        get_position=["lon", "lat"],
        get_fill_color=[2, 132, 199, 255],
        get_line_color=[255, 255, 255, 255],
        line_width_min_pixels=2,
        get_radius=45,
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=13.3665,
        longitude=100.9782,
        zoom=14.3,
        pitch=0,
    )

    tooltip = {
        "html": (
            "<b>{name}</b><br/>"
            "สถานะ: <b>{status_label}</b><br/>"
            "คาดการณ์สูงสุด: {peak_str}<br/>"
            "เกณฑ์น้ำเริ่มล้น: {overflow_str}<br/>"
            "เกณฑ์วิกฤต: {critical_str}<br/>"
            "ส่วนต่างเกณฑ์ล้น: {diff_str}"
        ),
        "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "13px", "borderRadius": "6px"},
    }

    st.pydeck_chart(
        pdk.Deck(
            layers=[road_layer, station_layer],
            initial_view_state=view_state,
            tooltip=tooltip,
            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        ),
        use_container_width=True,
        height=460,
    )
    st.caption("คำอธิบายสีเส้นทาง: 🔴 วิกฤต (>= critical_level) | 🟠 น้ำเริ่มล้นตลิ่ง (>= overflow_level) | 🟢 ปกติ | 🔵 จุดติดตั้งหัววัด")

with col_tbl:
    display_roads_df = df_roads_eval.drop(columns=["_severity", "_status_code"])

    def style_road_table(row):
        st_txt = str(row["สถานะประเมิน"])
        if "วิกฤต" in st_txt:
            return ["background-color: #FEE2E2; color: #7F1D1D"] * len(row)
        elif "ล้น" in st_txt:
            return ["background-color: #FEF3C7; color: #78350F"] * len(row)
        return [""] * len(row)

    st.dataframe(
        display_roads_df.style.apply(style_road_table, axis=1),
        use_container_width=True,
        height=410,
        hide_index=True,
    )
    roads_csv = display_roads_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ ดาวน์โหลดผลประเมิน 17 สายทาง (.csv)",
        data=roads_csv,
        file_name=f"bangplasoi_roads_impact_{selected_date}_{peak_hhmm.replace(':', '')}.csv",
        mime="text/csv",
    )

# ==============================================================================
# 9. กราฟพยากรณ์ระดับน้ำทะเลหนุน 300 นาที (Interactive Altair)
# ==============================================================================
st.subheader("📈 กราฟติดตามและพยากรณ์ระดับน้ำทะเลหนุน (ช่วงเวลา 300 นาที)")

chart_rows = []
for m in range(301):
    t_str = full_times_301[m]
    d_str = full_dates_301[m]
    chart_rows.append({"minute": m, "time_label": t_str, "date_label": d_str, "series": "1. คลื่นฐานดาราศาสตร์ (H₀ + A·cos)", "level": round(float(h_astro[m]), 3)})
    chart_rows.append({"minute": m, "time_label": t_str, "date_label": d_str, "series": "4. เกณฑ์เฝ้าระวังสถานี", "level": round(float(warn_station), 3)})
    chart_rows.append({"minute": m, "time_label": t_str, "date_label": d_str, "series": "5. เกณฑ์วิกฤตสถานี", "level": round(float(crit_station), 3)})

for m_val, h_val in zip(valid_t, valid_h):
    m_int = min(300, max(0, int(round(m_val))))
    chart_rows.append({"minute": m_val, "time_label": full_times_301[m_int], "date_label": full_dates_301[m_int], "series": "2. ระดับน้ำตรวจวัดจริง (0–180 นาที)", "level": round(float(h_val), 3)})

for m_val, h_val in zip(t_forecast, h_forecast):
    m_int = min(300, max(0, int(round(m_val))))
    chart_rows.append({"minute": m_val, "time_label": full_times_301[m_int], "date_label": full_dates_301[m_int], "series": "3. เส้นพยากรณ์ Rolling Anchor", "level": round(float(h_val), 3)})

df_chart = pd.DataFrame(chart_rows)
tick_mins = list(range(0, 301, 30))
tick_map = {m: full_times_301[m] for m in tick_mins}

color_scale = alt.Scale(
    domain=[
        "1. คลื่นฐานดาราศาสตร์ (H₀ + A·cos)",
        "2. ระดับน้ำตรวจวัดจริง (0–180 นาที)",
        "3. เส้นพยากรณ์ Rolling Anchor",
        "4. เกณฑ์เฝ้าระวังสถานี",
        "5. เกณฑ์วิกฤตสถานี",
    ],
    range=["#94a3b8", "#0284c7", "#dc2626", "#f59e0b", "#b91c1c"],
)

stroke_dash_scale = alt.Scale(
    domain=[
        "1. คลื่นฐานดาราศาสตร์ (H₀ + A·cos)",
        "2. ระดับน้ำตรวจวัดจริง (0–180 นาที)",
        "3. เส้นพยากรณ์ Rolling Anchor",
        "4. เกณฑ์เฝ้าระวังสถานี",
        "5. เกณฑ์วิกฤตสถานี",
    ],
    range=[[4, 4], [1, 0], [1, 0], [6, 4], [6, 4]],
)

base_line = (
    alt.Chart(df_chart)
    .mark_line(strokeWidth=2.4)
    .encode(
        x=alt.X(
            "minute:Q",
            title="เวลา (ทุก 30 นาที)",
            scale=alt.Scale(domain=[0, 300]),
            axis=alt.Axis(
                values=tick_mins,
                labelExpr="datum.value == 0 ? '" + tick_map[0] + "' : datum.value == 30 ? '" + tick_map[30] + "' : datum.value == 60 ? '" + tick_map[60] + "' : datum.value == 90 ? '" + tick_map[90] + "' : datum.value == 120 ? '" + tick_map[120] + "' : datum.value == 150 ? '" + tick_map[150] + "' : datum.value == 180 ? '" + tick_map[180] + "' : datum.value == 210 ? '" + tick_map[210] + "' : datum.value == 240 ? '" + tick_map[240] + "' : datum.value == 270 ? '" + tick_map[270] + "' : '" + tick_map[300] + "'",
            ),
        ),
        y=alt.Y("level:Q", title="ระดับน้ำ (เมตร)"),
        color=alt.Color("series:N", scale=color_scale, legend=alt.Legend(title=None, orient="bottom", direction="horizontal")),
        strokeDash=alt.StrokeDash("series:N", scale=stroke_dash_scale, legend=None),
        tooltip=[
            alt.Tooltip("series:N", title="ชุดข้อมูล"),
            alt.Tooltip("date_label:N", title="วันที่"),
            alt.Tooltip("time_label:N", title="เวลา"),
            alt.Tooltip("level:Q", title="ระดับน้ำ (ม.)", format=".3f"),
        ],
    )
    .properties(height=420)
    .interactive()
)

st.altair_chart(base_line, use_container_width=True)

# ==============================================================================
# 10. ระบบ Auto-Refresh ทุก 5 นาที
# ==============================================================================
if auto_refresh and data_mode == "ดึงข้อมูลสดจาก API บางปลาสร้อย":
    st.caption("⏳ ระบบทำงานแบบ Real-Time — จะดึงข้อมูลใหม่จาก API อัตโนมัติทุก 5 นาที")
    time.sleep(300)
    st.rerun()
