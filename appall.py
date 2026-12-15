import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# แก้ปัญหาความเข้ากันได้ระหว่าง Pandas 2.x กับ Altair 4.x
if not hasattr(pd.Series, "iteritems"):
    pd.Series.iteritems = pd.Series.items

import altair as alt
import pydeck as pdk
import streamlit as st

st.set_page_config(
    page_title="ระบบพยากรณ์ระดับน้ำทะเลหนุน & แผนที่จุดเสี่ยง ต.บางปลาสร้อย",
    page_icon="🌊",
    layout="wide",
)

# ==============================================================================
# 1. ค่าคงที่ พารามิเตอร์ และข้อมูล GeoJSON ตัวจริง (bangplasoi_rd02.geojson)
# ==============================================================================
DEFAULT_BPS_API_URL = "http://119.59.118.223/api/water-level/"
GEOJSON_FILE_PATH = "bangplasoi_rd02.geojson"
TZ_TH = timezone(timedelta(hours=7))

# พารามิเตอร์ฐานฮาร์มอนิกพื้นที่ตำบลบางปลาสร้อย (Sensor Datum)
DEFAULT_H0 = 0.92          # ระดับน้ำเฉลี่ยฐาน (ม.)
DEFAULT_A_PRIMARY = 0.84   # แอมพลิจูดน้ำขึ้นหลัก (ม.)
DEFAULT_A_SECONDARY = 0.42 # แอมพลิจูดน้ำขึ้นรอง (ม.)
DEFAULT_T_HALF = 360.0     # คาบน้ำขึ้นครึ่งรอบมาตรฐาน (360 นาที)

# เกณฑ์แจ้งเตือนระดับสถานีบางปลาสร้อย
DEFAULT_WARN_STATION = 1.86
DEFAULT_CRIT_STATION = 1.97

# ข้อมูลพิกัดและเกณฑ์ตัวจริงจากไฟล์ bangplasoi_rd02.geojson (17 สายทาง)
EMBEDDED_BANGPLASOI_RD02 = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "properties": {"road_name": "วงเวียนเรือใบ", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.976417, 13.363782], [100.975816, 13.363973], [100.975266, 13.36415], [100.975266, 13.36415]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนเลียบสะพานแลนด์มาร์ค ตอนที่ 2", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.975236, 13.364149], [100.97486, 13.363015], [100.97486, 13.363015]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนเลียบสะพานแลนด์มาร์ค ตอนที่ 1", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.97485, 13.363016], [100.97461, 13.362318], [100.97461, 13.362318]]}},
        {"type": "Feature", "properties": {"road_name": "หมู่บ้านนทีทอง", "overflow_level": 1.90, "critical_level": 2.00}, "geometry": {"type": "LineString", "coordinates": [[100.978737, 13.357876], [100.978282, 13.358065]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนพระยาสัจจา", "overflow_level": 2.00, "critical_level": 2.03}, "geometry": {"type": "LineString", "coordinates": [[100.978625, 13.357566], [100.979384, 13.359081], [100.979384, 13.359081]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนหน้าสวนสาธารณะ", "overflow_level": 2.00, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.97651, 13.365651], [100.979086, 13.364799], [100.979766, 13.364569]]}},
        {"type": "Feature", "properties": {"road_name": "วงเวียนปลาฉลาม", "overflow_level": 1.97, "critical_level": 2.03}, "geometry": {"type": "LineString", "coordinates": [[100.976493, 13.365662], [100.97584, 13.365854], [100.97584, 13.365854]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนเลียบสะพานแลนด์มาร์ค ตอนที่ 3", "overflow_level": 1.97, "critical_level": 2.03}, "geometry": {"type": "LineString", "coordinates": [[100.975128, 13.364345], [100.975608, 13.365819]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนหน้าโรงยิม-แยกบูรณิจ", "overflow_level": 2.00, "critical_level": 2.03}, "geometry": {"type": "LineString", "coordinates": [[100.97983, 13.364549], [100.981238, 13.364102]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนแยกบูรณิจ - หน้าร้านอเมซอน", "overflow_level": 2.00, "critical_level": 2.03}, "geometry": {"type": "LineString", "coordinates": [[100.981292, 13.364081], [100.982494, 13.363688]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนหน้าอำเภอ - สรรพากร", "overflow_level": 2.05, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.980527, 13.36246], [100.978286, 13.363176]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนหน้า รร.ชลกันยานุกูล", "overflow_level": 2.03, "critical_level": 2.05}, "geometry": {"type": "LineString", "coordinates": [[100.979943, 13.360592], [100.980624, 13.362392]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนข้าง รร.ชลกันยานุกูล", "overflow_level": 2.05, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.980736, 13.36244], [100.982459, 13.361871]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนหลังศาลากลางจังหวัดชลบุรี", "overflow_level": 2.05, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.982475, 13.361867], [100.983913, 13.361375]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนมนตเสวี ช่วงหน้าศาล", "overflow_level": 2.05, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.981087, 13.363238], [100.983082, 13.362594]]}},
        {"type": "Feature", "properties": {"road_name": "ถนนมนตเสวี ช่วงหน้าศาลากลาง", "overflow_level": 2.05, "critical_level": 2.10}, "geometry": {"type": "LineString", "coordinates": [[100.983102, 13.362588], [100.984385, 13.362161]]}},
        {"type": "Feature", "properties": {"road_name": "ซอยไกรเกรียงยุค", "overflow_level": 2.00, "critical_level": 2.03}, "geometry": {"type": "LineString", "coordinates": [[100.983378, 13.370356], [100.982482, 13.370456], [100.981536, 13.370488], [100.979114, 13.37062], [100.978568, 13.370664]]}},
    ],
}


# ==============================================================================
# 2. สมการฮาร์มอนิก & อัลกอริทึม Fresh-Jump Rolling Anchor (บางปลาสร้อย)
# ==============================================================================
def harmonic_peak_locked(t, H0=DEFAULT_H0, A=DEFAULT_A_PRIMARY, T_half=DEFAULT_T_HALF):
    """เส้นโค้งฮาร์มอนิกฐานดาราศาสตร์ (ล็อกจุดสูงสุดที่นาทีที่ 300)"""
    return H0 + A * np.cos(np.pi * (t - 300.0) / T_half)


def harmonic_anchored(t, t_anchor, h_anchor, A_base=DEFAULT_A_PRIMARY, T_half=DEFAULT_T_HALF):
    """สมการพยากรณ์แบบตรึงจุดอ้างอิงล่าสุด (Anchored Harmonic Curve)"""
    return h_anchor + A_base * (
        np.cos(np.pi * (t - 300.0) / T_half) - np.cos(np.pi * (t_anchor - 300.0) / T_half)
    )


def compute_fresh_jump_rolling_anchor(
    t_obs,
    h_obs,
    A_base=DEFAULT_A_PRIMARY,
    H0_base=DEFAULT_H0,
    T_half=DEFAULT_T_HALF,
    fresh_tol=0.005,
    spike_limit=0.80,
):
    """
    ระบบ Fresh-Jump Rolling Anchor สำหรับหัววัดตำบลบางปลาสร้อย:
    1. Spike Guardrail: กรองค่ากระโดดผิดปกติที่เกิน +/- 0.80 เมตรออก
    2. Fresh-Jump Trigger: อัปเดตจุดตรึง (t_anchor, h_anchor) เฉพาะรอบที่ระดับน้ำ
       ขยับเปลี่ยนจริงเกิน 0.005 เมตร (0.5 ซม.) เพื่อแก้ปัญหาค่าค้างแบบขั้นบันได
    """
    valid_t, valid_h, spike_count = [], [], 0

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
        h_anchor = float(harmonic_peak_locked(0.0, H0=H0_base, A=A_base, T_half=T_half))
        return t_anchor, h_anchor, [], [], spike_count

    t_anchor = valid_t[0]
    h_anchor = valid_h[0]
    for i in range(1, len(valid_h)):
        if abs(valid_h[i] - valid_h[i - 1]) > fresh_tol:
            t_anchor = valid_t[i]
            h_anchor = valid_h[i]

    return t_anchor, h_anchor, valid_t, valid_h, spike_count


# ==============================================================================
# 3. ฟังก์ชันจัดการเวลา ประเทศไทย และดึงข้อมูล API บางปลาสร้อย (แปลง cm -> m)
# ==============================================================================
THAI_MONTHS_SHORT = [
    "", "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
]
THAI_MONTH_MAP = {
    "ม.ค.": 1, "มกราคม": 1, "ก.พ.": 2, "กุมภาพันธ์": 2, "มี.ค.": 3, "มีนาคม": 3,
    "เม.ย.": 4, "เมษายน": 4, "พ.ค.": 5, "พฤษภาคม": 5, "มิ.ย.": 6, "มิถุนายน": 6,
    "ก.ค.": 7, "กรกฎาคม": 7, "ส.ค.": 8, "สิงหาคม": 8, "ก.ย.": 9, "กันยายน": 9,
    "ต.ค.": 10, "ตุลาคม": 10, "พ.ย.": 11, "พฤศจิกายน": 11, "ธ.ค.": 12, "ธันวาคม": 12,
}


def now_thailand():
    return datetime.now(TZ_TH).replace(tzinfo=None)


def format_thai_date(iso_date_str):
    try:
        dt = datetime.strptime(str(iso_date_str).strip()[:10], "%Y-%m-%d")
        return f"{dt.day} {THAI_MONTHS_SHORT[dt.month]} {dt.year + 543}"
    except Exception:
        return str(iso_date_str)


def format_thai_time(time_str):
    t_clean = str(time_str).strip()
    return t_clean if t_clean.endswith("น.") else f"{t_clean} น."


def parse_time_dt(time_str):
    t_clean = str(time_str).strip().replace("น.", "").strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t_clean, fmt), fmt
        except ValueError:
            continue
    return None, "%H:%M"


def parse_thai_or_iso_datetime(val):
    """แปลงวัน-เวลา พ.ศ. (DD/MM/2569 HH:MM หรือ 02 ธ.ค. 2569) หรือ ISO 8601 เป็น datetime"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (datetime, pd.Timestamp)):
        ts = pd.Timestamp(val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(TZ_TH)
        dt = ts.to_pydatetime().replace(tzinfo=None)
        return dt.replace(year=dt.year - 543) if dt.year > 2400 else dt

    raw_str = str(val).strip()
    if not raw_str or raw_str.lower() == "nan":
        return None

    if re.search(r"(Z|[+\-]\d{2}:?\d{2})$", raw_str) and re.match(r"^\d{4}-\d{2}-\d{2}", raw_str):
        try:
            ts_iso = pd.to_datetime(raw_str, utc=True)
            if pd.notna(ts_iso):
                return ts_iso.tz_convert(TZ_TH).to_pydatetime().replace(tzinfo=None)
        except Exception:
            pass

    s = re.sub(r"\s+", " ", raw_str.replace(",", " ").replace("T", " ")).strip()

    m_th = re.match(r"^(\d{1,2})\s+([^\s\d]+)\s+(\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m_th:
        day, mon_th, year, hour, minute, sec = m_th.groups()
        mon_num = THAI_MONTH_MAP.get(mon_th.strip())
        if mon_num is not None:
            y_int = int(year) - 543 if int(year) > 2400 else int(year)
            try:
                return datetime(y_int, mon_num, int(day), int(hour), int(minute), int(sec) if sec else 0)
            except ValueError:
                pass

    m_dmy = re.match(r"^(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m_dmy:
        day, month, year, hour, minute, sec = m_dmy.groups()
        y_int = int(year) - 543 if int(year) > 2400 else int(year)
        try:
            return datetime(y_int, int(month), int(day), int(hour), int(minute), int(sec) if sec else 0)
        except ValueError:
            pass

    m_iso = re.match(r"^(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m_iso:
        year, month, day, hour, minute, sec = m_iso.groups()
        y_int = int(year) - 543 if int(year) > 2400 else int(year)
        try:
            return datetime(y_int, int(month), int(day), int(hour), int(minute), int(sec) if sec else 0)
        except ValueError:
            pass

    dt_fb = pd.to_datetime(s, dayfirst=True, errors="coerce")
    if pd.notna(dt_fb):
        dt_py = dt_fb.to_pydatetime().replace(tzinfo=None)
        return dt_py.replace(year=dt_py.year - 543) if dt_py.year > 2400 else dt_py
    return None


@st.cache_data(ttl=300, show_spinner=False)
def load_tide_table(filepath="tide_table.csv"):
    today_s = now_thailand().strftime("%Y-%m-%d")
    if not os.path.exists(filepath):
        return pd.DataFrame({
            "date": [today_s, "2026-11-26", "2026-11-27"],
            "date_norm": [today_s, "2026-11-26", "2026-11-27"],
            "peak_round": [1, 1, 1],
            "peak_time": ["09:30", "07:39", "08:11"],
            "peak_time_clean": ["09:30", "07:39", "08:11"],
        })
    for enc in ["utf-8-sig", "utf-8", "cp874", "tis-620"]:
        try:
            df_t = pd.read_csv(filepath, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        df_t = pd.read_csv(filepath, errors="replace")

    df_t.columns = df_t.columns.astype(str).str.strip()
    if "peak_time" not in df_t.columns:
        return None
    if "date" in df_t.columns:
        parsed_d = pd.to_datetime(df_t["date"], errors="coerce")
        df_t["date_norm"] = np.where(parsed_d.notna(), parsed_d.dt.strftime("%Y-%m-%d"), df_t["date"].astype(str).str.strip())
    else:
        df_t["date_norm"] = today_s
    if "peak_round" not in df_t.columns:
        df_t["peak_round"] = df_t.groupby("date_norm").cumcount() + 1
    df_t["peak_time_clean"] = df_t["peak_time"].astype(str).str.strip()
    return df_t


def select_best_tide_round(df_tide_table, target_date_str, reference_dt=None):
    if df_tide_table is None or df_tide_table.empty:
        return "09:30", 1, 1
    day_rows = df_tide_table[df_tide_table["date_norm"] == target_date_str]
    if day_rows.empty:
        return "09:30", 1, 1
    total_rounds = len(day_rows)
    if total_rounds == 1 or reference_dt is None:
        r0 = day_rows.iloc[0]
        return r0["peak_time_clean"], int(r0.get("peak_round", 1)), total_rounds

    for _, row in day_rows.iterrows():
        pt_dt, _ = parse_time_dt(row["peak_time_clean"])
        if pt_dt is None:
            continue
        peak_full = datetime.strptime(f"{target_date_str} {pt_dt.strftime('%H:%M')}", "%Y-%m-%d %H:%M")
        if (peak_full - timedelta(minutes=360)) <= reference_dt <= (peak_full + timedelta(minutes=45)):
            return row["peak_time_clean"], int(row.get("peak_round", 1)), total_rounds

    r_last = day_rows.iloc[-1]
    return r_last["peak_time_clean"], int(r_last.get("peak_round", total_rounds)), total_rounds


def extract_bangplasoi_timeseries(raw_df, default_unit="cm"):
    """
    ดึงข้อมูลเวลาและระดับน้ำของสถานีบางปลาสร้อย พร้อมแปลงหน่วยจากเซนติเมตร (cm) เป็นเมตร (m)
    โดยให้ความสำคัญกับคีย์ water_level / watet_level ก่อนเสมอ (ตัด measure_level ออก)
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["dt", "wl_m", "temp_c", "battery_pct"])

    df = raw_df.dropna(how="all").copy()
    dt_col = next(
        (c for c in df.columns if any(k in str(c).lower() for k in ("timestamp", "วัน-เวลา", "datetime", "date_time", "created_at"))),
        None,
    )
    if dt_col is None:
        return pd.DataFrame(columns=["dt", "wl_m", "temp_c", "battery_pct"])

    # ค้นหาคอลัมน์ water_level (หรือ watet_level) ก่อน เพื่อไม่ให้ไปหยิบ measure_level
    wl_col = None
    priority_keys = ["water_level", "watet_level", "ระดับน้ำตรวจวัด (cm)", "ระดับน้ำ (ม.)", "ระดับน้ำตรวจวัด", "ระดับน้ำจริง", "water", "actual"]
    exclude_keys = ["measure_level", "ref_level", "reference"]
    clean_cols = {str(c).strip().lower(): c for c in df.columns}
    for k in priority_keys:
        if k in clean_cols:
            wl_col = clean_cols[k]
            break
    if wl_col is None:
        for col in df.columns:
            c_low = str(col).strip().lower()
            if any(ex in c_low for ex in exclude_keys):
                continue
            if any(kw in c_low for kw in ("water_level", "watet_level", "ระดับน้ำ", "water", "actual", "wl")):
                wl_col = col
                break

    if wl_col is None:
        return pd.DataFrame(columns=["dt", "wl_m", "temp_c", "battery_pct"])

    df["dt"] = df[dt_col].apply(parse_thai_or_iso_datetime)
    wl_num = pd.to_numeric(df[wl_col], errors="coerce")
    wl_header_low = str(wl_col).strip().lower()

    # แปลงหน่วยเซนติเมตร (cm) -> เมตร (m)
    if default_unit == "m" or any(u in wl_header_low for u in ("(m)", " m)", "(ม.)", " ม.)", "msl", "meters", "เมตร")):
        df["wl_m"] = wl_num
    elif (
        default_unit == "cm"
        or wl_header_low in ("water_level", "watet_level", "water_level_cm")
        or "(cm)" in wl_header_low
        or "ซม" in wl_header_low
        or "_cm" in wl_header_low
    ):
        df["wl_m"] = wl_num / 100.0
    else:
        med_val = wl_num.dropna().median() if wl_num.notna().any() else 0.0
        df["wl_m"] = wl_num / 100.0 if med_val > 5.0 else wl_num

    temp_col = next((c for c in df.columns if "temperature" in str(c).lower() or "อุณหภูมิ" in str(c)), None)
    bat_col = next((c for c in df.columns if "battery" in str(c).lower() or "แบตเตอรี่" in str(c)), None)

    df["temp_c"] = pd.to_numeric(df[temp_col], errors="coerce") if temp_col else np.nan
    df["battery_pct"] = pd.to_numeric(df[bat_col], errors="coerce") if bat_col else np.nan

    return (
        df[df["dt"].notna() & df["wl_m"].notna()]
        .sort_values("dt")
        .drop_duplicates(subset=["dt"], keep="last")
        .reset_index(drop=True)
    )


@st.cache_data(ttl=120, show_spinner=False)
def fetch_bangplasoi_api_timeseries(api_url=DEFAULT_BPS_API_URL):
    """ดึงข้อมูลสดจาก API บางปลาสร้อย (http://119.59.118.223/api/water-level/) และแปลงหน่วย cm -> m"""
    req = urllib.request.Request(
        str(api_url).strip(),
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BangPlaSoiDashboard/3.1",
            "Accept": "application/json, text/csv, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw_bytes = resp.read()

    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    if isinstance(payload, dict):
        for list_key in ("results", "data", "records", "items", "rows", "result", "logs", "values"):
            if isinstance(payload.get(list_key), list) and len(payload[list_key]) > 0:
                records = payload[list_key]
                break
        else:
            records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("รูปแบบข้อมูล JSON จาก API ไม่รองรับ")

    raw_df = pd.DataFrame(records)
    return extract_bangplasoi_timeseries(raw_df, default_unit="cm")


def load_uploaded_file(uploaded_file):
    file_name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if file_name.endswith(".csv"):
        for enc in ["utf-8-sig", "utf-8", "cp874", "tis-620"]:
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(io.BytesIO(raw_bytes), errors="replace")
    else:
        xls = pd.ExcelFile(io.BytesIO(raw_bytes))
        sheet_name = "Real-Time Data" if "Real-Time Data" in xls.sheet_names else xls.sheet_names[0]
        return pd.read_excel(xls, sheet_name=sheet_name)


# ==============================================================================
# 4. โหลดข้อมูล GeoJSON เส้นทาง bangplasoi_rd02 และประเมินผลกระทบ 17 สายทาง
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_bangplasoi_roads_geojson(filepath=GEOJSON_FILE_PATH):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f), f"ไฟล์ {filepath}"
    return EMBEDDED_BANGPLASOI_RD02, "ข้อมูลเส้นทาง bangplasoi_rd02 (17 สายทาง)"


def evaluate_roads_impact(geojson_data, predicted_peak_m, datum_offset=0.0):
    rows = []
    map_features = []

    for idx, feat in enumerate(geojson_data.get("features", []), start=1):
        props = feat.get("properties", {})
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])

        # รองรับทั้งคีย์ "road_name" จากไฟล์ bangplasoi_rd02.geojson ตัวจริง และ "name"
        road_name = props.get("road_name") or props.get("name") or f"สายทางที่ {idx}"
        overflow_lv = float(props.get("overflow_level", 1.95)) + datum_offset
        critical_lv = float(props.get("critical_level", 2.05)) + datum_offset

        diff_overflow = predicted_peak_m - overflow_lv

        if predicted_peak_m >= critical_lv - 1e-9:
            status_code = "critical"
            status_label = "🔴 วิกฤต (น้ำท่วมขังสูง)"
            severity_rank = 1
            color_rgba = [220, 38, 38, 240]
            width_px = 7
        elif predicted_peak_m >= overflow_lv - 1e-9:
            status_code = "overflow"
            status_label = "🟠 เฝ้าระวัง / น้ำเริ่มล้นผิวทาง"
            severity_rank = 2
            color_rgba = [245, 158, 11, 240]
            width_px = 6
        else:
            status_code = "normal"
            status_label = "🟢 ปกติ (ต่ำกว่าเกณฑ์เฝ้าระวัง)"
            severity_rank = 3
            color_rgba = [22, 163, 74, 220]
            width_px = 4

        rows.append({
            "ลำดับ": idx,
            "ชื่อสายทาง (road_name)": road_name,
            "เกณฑ์เฝ้าระวัง (ม.)": round(overflow_lv, 2),
            "เกณฑ์วิกฤต (ม.)": round(critical_lv, 2),
            "คาดการณ์สูงสุด (ม.)": round(predicted_peak_m, 2),
            "ส่วนต่างเกณฑ์ล้น (ม.)": round(diff_overflow, 2),
            "สถานะประเมิน": status_label,
            "_severity": severity_rank,
            "_status_code": status_code,
        })

        geom_type = geom.get("type", "")
        paths = [coords] if geom_type == "LineString" else (coords if geom_type == "MultiLineString" else [])
        for seg in paths:
            if len(seg) >= 2:
                map_features.append({
                    "id": idx,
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

    df_roads = pd.DataFrame(rows).sort_values(["_severity", "เกณฑ์เฝ้าระวัง (ม.)", "ลำดับ"]).reset_index(drop=True)
    return df_roads, map_features


# ==============================================================================
# 5. ส่วนหัว Dashboard & แถบควบคุมแหล่งข้อมูล (เหมือนสถานีเกาะสีชัง)
# ==============================================================================
df_tide_table = load_tide_table("tide_table.csv")
roads_geojson, roads_source_label = load_bangplasoi_roads_geojson(GEOJSON_FILE_PATH)
now_th = now_thailand()
today_str = now_th.strftime("%Y-%m-%d")

st.title("🌊 ระบบวิเคราะห์และพยากรณ์ระดับน้ำทะเลหนุน (Harmonic Surge Dashboard)")
st.caption(
    "📍 **สถานีตรวจวัดระดับน้ำ ลานอเนกประสงค์ติดทะเล ตำบลบางปลาสร้อย อ.เมืองชลบุรี** "
    "(โมเดล 300 นาที — Fresh-Jump Rolling Anchor + แผนที่ถนนเสี่ยง `bangplasoi_rd02.geojson`)"
)

with st.container(border=True):
    col_src1, col_src2 = st.columns([2, 1])
    with col_src1:
        input_mode = st.radio(
            "แหล่งข้อมูลตรวจวัดระดับน้ำ (ช่วง 3 ชม. ก่อนเริ่มพยากรณ์):",
            [
                "🌐 ดึงข้อมูลอัตโนมัติจาก API บางปลาสร้อย (แปลง cm → m)",
                "📂 อัปโหลดไฟล์รายงานระดับน้ำ (.csv / .xlsx)",
                "✍️ กรอกค่าระดับน้ำจริงทุก 5 นาทีด้วยตนเอง (นาทีที่ 0–180)",
            ],
            horizontal=True,
        )
        uploaded_bps = None
        if "อัปโหลด" in input_mode:
            uploaded_bps = st.file_uploader(
                "อัปโหลดไฟล์ข้อมูลระดับน้ำจริงสถานีตำบลบางปลาสร้อย (.csv / .xlsx)",
                type=["csv", "xlsx", "xls"],
            )
    with col_src2:
        st.markdown("**มาตรฐานแบบจำลองสถานีตำบลบางปลาสร้อย:**")
        st.caption(
            "• API หลัก: `http://119.59.118.223/api/water-level/` (`water_level` cm ÷ 100 → ม.)\n"
            "• ข้อมูลจริง: 3 ชม. แรก (นาทีที่ 0–180) → พยากรณ์ 2 ชม. ถัดไป (นาทีที่ 181–300) **ทุก 1 นาที**\n"
            "• ค่าฐาน Sensor Datum: $H_0 = 0.92$ ม., $A = 0.84$ ม. (รอบรอง $0.42$ ม.)\n"
            "• เกณฑ์แจ้งเตือนสถานี: เฝ้าระวัง **1.86 ม.** | วิกฤต **1.97 ม.**"
        )

# ==============================================================================
# 6. แถบตั้งค่าพารามิเตอร์ด้านซ้าย (Sidebar)
# ==============================================================================
st.sidebar.header("⚙️ ตั้งค่าพารามิเตอร์สถานีบางปลาสร้อย")

api_url = st.sidebar.text_input("URL API บางปลาสร้อย", value=DEFAULT_BPS_API_URL)
auto_refresh = st.sidebar.checkbox("🔄 ดึงข้อมูล API อัตโนมัติทุก 5 นาที", value=True)
if st.sidebar.button("⚡ รีเฟรชข้อมูล API ล่าสุดทันที", use_container_width=True):
    fetch_bangplasoi_api_timeseries.clear()
    st.rerun()

st.sidebar.divider()

df_sensor = pd.DataFrame()
api_status_msg = ""

if "API" in input_mode:
    try:
        df_sensor = fetch_bangplasoi_api_timeseries(api_url)
        api_status_msg = f"ดึงข้อมูลสดจาก {api_url} สำเร็จ (แปลงหน่วย cm → m แล้ว {len(df_sensor)} รายการ)"
    except Exception as e:
        api_status_msg = f"ไม่สามารถเชื่อมต่อ API ได้ ({e}) — แสดงเส้นพยากรณ์ฐานฮาร์มอนิกประจำวัน"
elif "อัปโหลด" in input_mode and uploaded_bps is not None:
    raw_up = load_uploaded_file(uploaded_bps).dropna(how="all").copy()
    df_sensor = extract_bangplasoi_timeseries(raw_up, default_unit="cm")
    api_status_msg = f"อ่านข้อมูลจากไฟล์ {uploaded_bps.name} สำเร็จ"

unique_dates = df_tide_table["date_norm"].replace("", np.nan).dropna().unique().tolist() if df_tide_table is not None else []
if today_str not in unique_dates:
    unique_dates.append(today_str)
if not df_sensor.empty:
    avail_dates = sorted(df_sensor["dt"].dt.strftime("%Y-%m-%d").unique().tolist())
    unique_dates = sorted(list(set(unique_dates + avail_dates)))
else:
    unique_dates = sorted(list(set(unique_dates)))

default_date_idx = unique_dates.index(today_str) if today_str in unique_dates else len(unique_dates) - 1
selected_date = st.sidebar.selectbox("วันที่พยากรณ์ (อ้างอิง tide_table.csv)", unique_dates, index=default_date_idx)

day_records = df_tide_table[df_tide_table["date_norm"] == selected_date] if df_tide_table is not None else pd.DataFrame()
if len(day_records) > 0:
    total_peaks = len(day_records)
    auto_peak, auto_round, _ = select_best_tide_round(
        df_tide_table, selected_date, reference_dt=(now_th if selected_date == today_str else None)
    )
    round_options = [
        f"รอบที่ {int(row['peak_round'])} (สูงสุดเวลา {row['peak_time_clean']} น.)"
        for _, row in day_records.iterrows()
    ]
    default_r_idx = max(0, min(auto_round - 1, len(round_options) - 1))
    selected_round_label = st.sidebar.selectbox(f"รอบน้ำขึ้น ({total_peaks} ครั้ง/วัน)", round_options, index=default_r_idx)
    selected_round = int(selected_round_label.split()[1])
    peak_time_raw = day_records.loc[day_records["peak_round"] == selected_round, "peak_time_clean"].values[0]
else:
    total_peaks = 1
    selected_round = 1
    peak_time_raw = st.sidebar.text_input("เวลาน้ำขึ้นสูงสุดอ้างอิง (HH:MM)", value="09:30")

time_peak_display = format_thai_time(peak_time_raw)

default_amp = DEFAULT_A_PRIMARY if (total_peaks == 1 or selected_round == 1) else DEFAULT_A_SECONDARY
preset_round = st.sidebar.radio(
    "ค่าตั้งต้นแอมพลิจูดตามรอบน้ำขึ้น (ต.บางปลาสร้อย)",
    [
        f"รอบปัจจุบัน / อัตโนมัติ (H₀=0.92, A={default_amp:.2f})",
        "รอบที่ 1 มาตรฐานบางปลาสร้อย (H₀=0.92, A=0.84)",
        "รอบที่ 2 กรณีน้ำขึ้น 2 ครั้ง/วัน (H₀=0.92, A=0.42)",
    ],
)
if "0.42" in preset_round:
    H0_init, A_init = 0.92, 0.42
elif "0.84" in preset_round:
    H0_init, A_init = 0.92, 0.84
else:
    H0_init, A_init = 0.92, default_amp

H0_base = st.sidebar.number_input("ระดับน้ำเฉลี่ยฐาน H₀ (ม.)", value=H0_init, step=0.01, format="%.2f")
A_base = st.sidebar.number_input("แอมพลิจูดฐาน A (เมตร)", value=A_init, step=0.01, format="%.2f")
T_half = st.sidebar.number_input("คาบเวลาน้ำขึ้นครึ่งรอบ T/2 (นาที)", value=360.0, step=10.0, format="%.0f")
datum_offset = st.sidebar.number_input(
    "ค่าชดเชยระดับอ้างอิง Datum Offset (เมตร)",
    value=0.00,
    step=0.05,
    format="%.2f",
    help="0.00 = ฐานเหนือหัววัดบางปลาสร้อย (Sensor Datum)",
)

warn_level = st.sidebar.number_input("เกณฑ์เฝ้าระวังสถานี (Warning, ม.)", value=DEFAULT_WARN_STATION + datum_offset, step=0.01, format="%.2f")
crit_level = st.sidebar.number_input("เกณฑ์วิกฤตสถานี (Critical, ม.)", value=DEFAULT_CRIT_STATION + datum_offset, step=0.01, format="%.2f")

# ==============================================================================
# 7. เตรียมข้อมูลช่วง 300 นาที (0 = T-5 ชม., 180 = T-2 ชม., 300 = Peak Time)
# ==============================================================================
peak_dt_parsed, _ = parse_time_dt(peak_time_raw)
if peak_dt_parsed is None:
    peak_dt_parsed = datetime.strptime("09:30", "%H:%M")
peak_time_hhmm = peak_dt_parsed.strftime("%H:%M")

t_peak_full = datetime.strptime(f"{selected_date} {peak_time_hhmm}", "%Y-%m-%d %H:%M")
t_start_full = t_peak_full - timedelta(minutes=300)
full_times_301 = [(t_start_full + timedelta(minutes=m)).strftime("%H:%M") for m in range(301)]
date_strings_301 = [(t_start_full + timedelta(minutes=m)).strftime("%Y-%m-%d") for m in range(301)]

H0_adj = H0_base + datum_offset
obs_minutes_raw = []
obs_levels_raw = []
latest_sensor_note = ""
station_label = "สถานีตำบลบางปลาสร้อย (ลานอเนกประสงค์ติดทะเล)"

if "กรอกค่าระดับน้ำ" in input_mode:
    st.markdown("**📝 ตารางกรอกค่าระดับน้ำทะเลจริงทุก 5 นาที (ช่วง 3 ชั่วโมงก่อนเริ่มพยากรณ์: นาทีที่ 0–180)**")
    grid_5min = list(range(0, 181, 5))
    default_astro_5min = [round(float(harmonic_peak_locked(m, H0=H0_adj, A=A_base, T_half=T_half)), 2) for m in grid_5min]
    manual_init_df = pd.DataFrame({
        "นาทีที่ (t)": grid_5min,
        "เวลา (HH:MM)": [full_times_301[m] for m in grid_5min],
        "ระดับน้ำจริง (เมตร)": default_astro_5min,
    })
    edited_df = st.data_editor(
        manual_init_df,
        use_container_width=True,
        height=240,
        hide_index=True,
        disabled=["นาทีที่ (t)", "เวลา (HH:MM)"],
        column_config={
            "ระดับน้ำจริง (เมตร)": st.column_config.NumberColumn("ระดับน้ำจริง (เมตร)", min_value=-1.0, max_value=6.0, step=0.01, format="%.2f")
        },
    )
    valid_manual = edited_df[edited_df["ระดับน้ำจริง (เมตร)"].notna()].copy()
    obs_minutes_raw = valid_manual["นาทีที่ (t)"].astype(float).tolist()
    obs_levels_raw = valid_manual["ระดับน้ำจริง (เมตร)"].astype(float).tolist()
    latest_sensor_note = "ใช้ข้อมูลจากการกรอกราย 5 นาทีด้วยตนเอง"
else:
    if not df_sensor.empty:
        df_sensor["wl_adj"] = df_sensor["wl_m"] + datum_offset
        win_df = df_sensor[(df_sensor["dt"] >= t_start_full) & (df_sensor["dt"] <= t_peak_full)].copy()
        if len(win_df) > 0:
            win_df["min_idx"] = (win_df["dt"] - t_start_full).dt.total_seconds() / 60.0
            obs_minutes_raw = win_df["min_idx"].tolist()
            obs_levels_raw = win_df["wl_adj"].tolist()
            last_r = win_df.iloc[-1]
            temp_s = f" | อุณหภูมิ {last_r['temp_c']:.1f}°C" if pd.notna(last_r["temp_c"]) else ""
            bat_s = f" | แบตเตอรี่ {last_r['battery_pct']:.0f}%" if pd.notna(last_r["battery_pct"]) else ""
            latest_sensor_note = f"ข้อมูลล่าสุดในรอบนี้: {last_r['dt'].strftime('%H:%M')} น. = **{last_r['wl_adj']:.3f} ม.**{temp_s}{bat_s}"
        else:
            last_any = df_sensor.iloc[-1]
            latest_sensor_note = (
                f"ข้อมูลล่าสุดใน API คือ **{last_any['dt'].strftime('%d/%m/%Y %H:%M')}** ({last_any['wl_adj']:.3f} ม.) "
                f"ซึ่งอยู่นอกกรอบรอบปัจจุบัน ({t_start_full.strftime('%H:%M')}–{t_peak_full.strftime('%H:%M')} น.)"
            )
    else:
        latest_sensor_note = api_status_msg or "ไม่มีข้อมูลตรวจวัดสด — แสดงผลจากเส้นฐานฮาร์มอนิกประจำวัน"

max_avail_min = int(min(295, max(obs_minutes_raw))) if len(obs_minutes_raw) > 0 else 180
default_cutoff = min(180, max_avail_min) if max_avail_min >= 180 else max_avail_min
cutoff_min = st.sidebar.slider(
    "จุดเวลาตัดข้อมูลปัจจุบัน (นาทีที่ 0–295)",
    min_value=15,
    max_value=max(60, max_avail_min),
    value=max(15, default_cutoff),
    step=5,
)

t_obs_cut = [m for m, h in zip(obs_minutes_raw, obs_levels_raw) if m <= cutoff_min]
h_obs_cut = [h for m, h in zip(obs_minutes_raw, obs_levels_raw) if m <= cutoff_min]

# ==============================================================================
# 8. คำนวณเส้นพยากรณ์ (Fresh-Jump Rolling Anchor) และประเมิน 17 สายทาง
# ==============================================================================
t_anchor, h_anchor, valid_t, valid_h, spike_count = compute_fresh_jump_rolling_anchor(
    t_obs_cut, h_obs_cut, A_base=A_base, H0_base=H0_adj, T_half=T_half
)

t_last = float(min(t_anchor, 300.0))
h_last = float(h_anchor)

t_fc = np.arange(int(round(t_last)), 301, 1)
h_fc = np.round(harmonic_anchored(t_fc, t_last, h_last, A_base=A_base, T_half=T_half), 3)

predicted_peak = float(h_fc[-1])
astro_at_anchor = float(harmonic_peak_locked(t_last, H0_adj, A_base, T_half))
surge_offset = h_last - astro_at_anchor

safe_last_idx = min(max(int(round(t_last)), 0), len(full_times_301) - 1)
time_now_str = format_thai_time(full_times_301[safe_last_idx])
forecast_steps_1min = max(len(t_fc) - 1, 0)

# ประเมินผลกระทบ 17 สายทางใน bangplasoi_rd02.geojson
df_roads_eval, map_features = evaluate_roads_impact(roads_geojson, predicted_peak, datum_offset=datum_offset)
n_crit_roads = int((df_roads_eval["_status_code"] == "critical").sum())
n_over_roads = int((df_roads_eval["_status_code"] == "overflow").sum())
n_norm_roads = int((df_roads_eval["_status_code"] == "normal").sum())

# ==============================================================================
# 9. การ์ดสรุปผล KPI และแบนเนอร์แจ้งเตือน (โครงสร้างเหมือนสถานีเกาะสีชัง)
# ==============================================================================
thai_date_lbl = format_thai_date(selected_date)
st.subheader(f"📊 ผลการพยากรณ์ระดับน้ำทะเลหนุน: {station_label} ({thai_date_lbl})")
st.caption(
    f"📡 {api_status_msg} | {latest_sensor_note} | "
    f"ใช้ข้อมูลจริง **{len(valid_t)} จุด** (กรองค่ากระโดด {spike_count} จุด) → พยากรณ์ล่วงหน้า **ทุก 1 นาที** จำนวน **{forecast_steps_1min} จุด**"
)

st.markdown("**1. ผลการพยากรณ์ระดับน้ำสูงสุดล่วงหน้า 2 ชั่วโมง (นาทีที่ 181–300 ทุก 1 นาที)**")
fc1, fc2, fc3, fc4 = st.columns(4)
fc1.metric(
    f"จุดตรึงล่าสุด (Fresh-Jump นาทีที่ {int(round(t_last))})",
    f"{h_last:.2f} ม.",
    f"เวลา {time_now_str} (ข้อมูลจริง: {len(valid_t)} จุด)",
)
fc2.metric(
    "พยากรณ์ระดับน้ำสูงสุด (นาทีที่ 300)",
    f"{predicted_peak:.2f} ม.",
    f"เวลา {time_peak_display} (พยากรณ์ทุก 1 นาที: {forecast_steps_1min} จุด)",
)
fc3.metric(
    "มวลน้ำหนุนส่วนเพิ่ม (Surge Offset)",
    f"{surge_offset:+.2f} ม.",
    f"เทียบฐานดาราศาสตร์ {astro_at_anchor:.2f} ม.",
)
fc4.metric(
    "สายทางเสี่ยงน้ำท่วม (bangplasoi_rd02)",
    f"{n_crit_roads + n_over_roads} / {len(df_roads_eval)} สายทาง",
    f"วิกฤต {n_crit_roads} | เริ่มล้น {n_over_roads} | ปกติ {n_norm_roads}",
    delta_color="inverse" if (n_crit_roads + n_over_roads) > 0 else "normal",
)

breach_crit = t_fc[h_fc >= crit_level]
breach_warn = t_fc[h_fc >= warn_level]

if len(breach_crit) > 0 or n_crit_roads > 0:
    b_time_txt = ""
    if len(breach_crit) > 0:
        b_min = min(max(int(breach_crit[0]), 0), len(full_times_301) - 1)
        b_time_txt = f" โดยน้ำจะเริ่มแตะเกณฑ์วิกฤต ({crit_level:.2f} ม.) ใน **เวลา {format_thai_time(full_times_301[b_min])}**"
    st.error(
        f"🚨 **แจ้งเตือนระดับวิกฤต (Critical - ต.บางปลาสร้อย):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** (เวลา {time_peak_display})"
        f"{b_time_txt} | มีสายทางเข้าเกณฑ์วิกฤต **{n_crit_roads} สายทาง** และเริ่มล้นผิวทาง **{n_over_roads} สายทาง**"
    )
elif len(breach_warn) > 0 or n_over_roads > 0:
    b_time_txt = ""
    if len(breach_warn) > 0:
        b_min = min(max(int(breach_warn[0]), 0), len(full_times_301) - 1)
        b_time_txt = f" โดยน้ำจะเริ่มแตะเกณฑ์เฝ้าระวัง ({warn_level:.2f} ม.) ใน **เวลา {format_thai_time(full_times_301[b_min])}**"
    st.warning(
        f"⚠️ **แจ้งเตือนระดับเฝ้าระวัง (Warning - ต.บางปลาสร้อย):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** (เวลา {time_peak_display})"
        f"{b_time_txt} | พบสายทางที่น้ำเริ่มล้นผิวทาง **{n_over_roads} สายทาง**"
    )
else:
    st.success(
        f"✅ **สถานการณ์ปกติ (Normal - ต.บางปลาสร้อย):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** (เวลา {time_peak_display}) "
        f"ต่ำกว่าเกณฑ์เฝ้าระวัง ({warn_level:.2f} ม.) และทุกสายทางใน `bangplasoi_rd02` อยู่ในเกณฑ์ปลอดภัย"
    )

# ==============================================================================
# 10. กราฟ Interactive Altair (สไตล์เดียวกับสถานีเกาะสีชังทุกประการ)
# ==============================================================================
t_all_300 = np.arange(0, 301, 1)
h_curve_all = np.round(harmonic_anchored(t_all_300, t_last, h_last, A_base=A_base, T_half=T_half), 3)

actual_map = {}
for m_val, h_val in zip(valid_t, valid_h):
    m_i = int(round(m_val))
    if 0 <= m_i <= 300:
        actual_map[m_i] = round(float(h_val), 3)

forecast_map = dict(zip(t_fc.astype(int), h_fc))

actual_series_label = "Actual Sensor Data (ระดับน้ำจริง ต.บางปลาสร้อย)"
fc_series_label = f"Active Forecast ทุก 1 นาที (Peak {predicted_peak:.2f} m)"

chart_df = pd.DataFrame(
    {
        "minute_idx": t_all_300,
        "วันที่": [date_strings_301[m] for m in t_all_300],
        "เวลา": [format_thai_time(full_times_301[m]) for m in t_all_300],
        "Bias-Corrected Harmonic Curve": h_curve_all,
        actual_series_label: [actual_map.get(int(m), np.nan) for m in t_all_300],
        fc_series_label: [forecast_map.get(int(m), np.nan) for m in t_all_300],
    }
)

series_cols = [
    "Bias-Corrected Harmonic Curve",
    actual_series_label,
    fc_series_label,
]
warn_label = f"Warning ({warn_level:.2f} m)"
crit_label = f"Critical ({crit_level:.2f} m)"

domain_names = list(series_cols) + [warn_label, crit_label]
range_colors = ["royalblue", "#1f77b4", "red", "#E6B800", "darkorange"]

lines_long = chart_df.melt(
    id_vars=["minute_idx", "วันที่", "เวลา"],
    value_vars=series_cols,
    var_name="ชุดข้อมูล",
    value_name="ระดับน้ำ",
).dropna(subset=["ระดับน้ำ"])

thresh_df = pd.DataFrame(
    {
        "ระดับน้ำ": [warn_level, crit_level],
        "ชุดข้อมูล": [warn_label, crit_label],
    }
)

phase_df = pd.DataFrame([{"x0": 0, "x1": 180}, {"x0": 180, "x1": 300}])
now_df = pd.DataFrame({"x_now": [t_last]})

if hasattr(alt, "selection_point"):
    hover = alt.selection_point(fields=["minute_idx"], nearest=True, on="mouseover", empty=False)
    add_sel = lambda c, s: c.add_params(s)
else:
    hover = alt.selection_single(fields=["minute_idx"], nearest=True, on="mouseover", empty="none")
    add_sel = lambda c, s: c.add_selection(s)

tick_vals = list(range(0, 301, 30))
tick_map = {m: full_times_301[m] for m in tick_vals}
label_expr = " ".join([f"datum.value == {m} ? '{lbl}' :" for m, lbl in tick_map.items()]) + " ''"

bg_phase1 = alt.Chart(phase_df.iloc[[0]]).mark_rect(opacity=0.16, color="#87CEEB").encode(x="x0:Q", x2="x1:Q")
bg_phase2 = alt.Chart(phase_df.iloc[[1]]).mark_rect(opacity=0.16, color="#FA8072").encode(x="x0:Q", x2="x1:Q")
now_rule = alt.Chart(now_df).mark_rule(color="gray", strokeDash=[4, 4], opacity=0.75).encode(x="x_now:Q")

main_lines = (
    alt.Chart(lines_long)
    .mark_line(strokeWidth=2.5)
    .encode(
        x=alt.X(
            "minute_idx:Q",
            title="เวลา (Time - แสดงทุกๆ 30 นาที)",
            scale=alt.Scale(domain=[0, 305]),
            axis=alt.Axis(values=tick_vals, labelExpr=label_expr),
        ),
        y=alt.Y("ระดับน้ำ:Q", title="ระดับน้ำ (Water Level, m)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "ชุดข้อมูล:N",
            scale=alt.Scale(domain=domain_names, range=range_colors),
            legend=alt.Legend(orient="bottom", direction="horizontal", title=None, columns=3),
        ),
        strokeDash=alt.condition(
            alt.datum["ชุดข้อมูล"] == "Bias-Corrected Harmonic Curve",
            alt.value([5, 5]),
            alt.value([0]),
        ),
    )
)

actual_dots = (
    alt.Chart(lines_long[lines_long["ชุดข้อมูล"] == actual_series_label])
    .mark_circle(size=55)
    .encode(
        x="minute_idx:Q",
        y="ระดับน้ำ:Q",
        color=alt.Color("ชุดข้อมูล:N", scale=alt.Scale(domain=domain_names, range=range_colors), legend=None),
    )
)

thresh_rules = (
    alt.Chart(thresh_df)
    .mark_rule(strokeDash=[6, 4], strokeWidth=2)
    .encode(
        y="ระดับน้ำ:Q",
        color=alt.Color("ชุดข้อมูล:N", scale=alt.Scale(domain=domain_names, range=range_colors)),
    )
)

hover_df = pd.DataFrame(
    {
        "minute_idx": t_all_300,
        "วันที่": chart_df["วันที่"],
        "เวลา": chart_df["เวลา"],
        "actual_txt": [f"{v:.2f} ม." if pd.notna(v) else "-" for v in chart_df[actual_series_label]],
        "forecast_txt": [f"{v:.2f} ม." if pd.notna(v) else "-" for v in chart_df[fc_series_label]],
        "harmonic_txt": [f"{v:.2f} ม." for v in chart_df["Bias-Corrected Harmonic Curve"]],
    }
)

hover_rule = add_sel(
    alt.Chart(hover_df)
    .mark_rule(color="#444444", strokeDash=[3, 3])
    .encode(
        x="minute_idx:Q",
        opacity=alt.condition(hover, alt.value(0.85), alt.value(0)),
        tooltip=[
            alt.Tooltip("วันที่:N", title="วันที่"),
            alt.Tooltip("เวลา:N", title="เวลา"),
            alt.Tooltip("actual_txt:N", title="ระดับน้ำจริง (ต.บางปลาสร้อย)"),
            alt.Tooltip("forecast_txt:N", title="ระดับน้ำพยากรณ์ (ทุก 1 นาที)"),
            alt.Tooltip("harmonic_txt:N", title="เส้นโค้งฮาร์มอนิก"),
        ],
    ),
    hover,
)

hover_points = (
    alt.Chart(lines_long)
    .mark_circle(size=75)
    .encode(
        x="minute_idx:Q",
        y="ระดับน้ำ:Q",
        color=alt.Color("ชุดข้อมูล:N", scale=alt.Scale(domain=domain_names, range=range_colors)),
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    )
)

peak_df = pd.DataFrame(
    {
        "minute_idx": [300],
        "ระดับน้ำ": [predicted_peak],
        "วันที่": [date_strings_301[-1]],
        "เวลา": [time_peak_display],
        "peak_txt": [f"{predicted_peak:.2f} ม."],
    }
)
peak_point = (
    alt.Chart(peak_df)
    .mark_circle(size=150, color="darkred")
    .encode(
        x="minute_idx:Q",
        y="ระดับน้ำ:Q",
        tooltip=[
            alt.Tooltip("วันที่:N", title="วันที่จุดสูงสุด"),
            alt.Tooltip("เวลา:N", title="เวลาจุดสูงสุด"),
            alt.Tooltip("peak_txt:N", title="ระดับน้ำสูงสุดคาดการณ์"),
        ],
    )
)

final_chart = (
    bg_phase1
    + bg_phase2
    + now_rule
    + main_lines
    + actual_dots
    + thresh_rules
    + hover_rule
    + hover_points
    + peak_point
).properties(
    height=460,
    title=f"Bang Pla Soi Tide Surge Forecast (Fresh-Jump Rolling Anchor -> 1-Min Forecast) | {full_times_301[0]} → Peak {peak_time_hhmm}",
)

st.altair_chart(final_chart, use_container_width=True)

# ==============================================================================
# 11. แผนที่เส้นทางเสี่ยงน้ำท่วม bangplasoi_rd02 (PyDeck) + ตารางประเมินรายสายทาง
# ==============================================================================
st.subheader(f"🗺️ แผนที่ถนนที่ได้รับผลกระทบและตารางประเมินรายสายทาง ({roads_source_label})")

col_map, col_road_tbl = st.columns([1.15, 1.0])

with col_map:
    station_pin_df = pd.DataFrame([{
        "name": "📍 สถานีตรวจวัดลานอเนกประสงค์ติดทะเล (จุดติดตั้งหัววัด)",
        "lon": 100.974854,
        "lat": 13.363404,
        "status_label": f"คาดการณ์สูงสุด {predicted_peak:.2f} ม. @ {time_peak_display}",
        "overflow_str": f"{warn_level:.2f} ม. (เฝ้าระวังสถานี)",
        "critical_str": f"{crit_level:.2f} ม. (วิกฤตสถานี)",
        "peak_str": f"{predicted_peak:.2f} ม.",
        "diff_str": f"{predicted_peak - crit_level:+.2f} ม.",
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
        data=station_pin_df,
        get_position=["lon", "lat"],
        get_fill_color=[2, 132, 199, 255],
        get_line_color=[255, 255, 255, 255],
        line_width_min_pixels=2,
        get_radius=45,
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=13.3635,
        longitude=100.9795,
        zoom=14.6,
        pitch=0,
    )

    map_tooltip = {
        "html": (
            "<b>{name}</b><br/>"
            "สถานะ: <b>{status_label}</b><br/>"
            "คาดการณ์สูงสุด: {peak_str}<br/>"
            "เกณฑ์เฝ้าระวัง (overflow_level): {overflow_str}<br/>"
            "เกณฑ์วิกฤต (critical_level): {critical_str}<br/>"
            "ส่วนต่างเกณฑ์ล้น: {diff_str}"
        ),
        "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "13px", "borderRadius": "6px"},
    }

    st.pydeck_chart(
        pdk.Deck(
            layers=[road_layer, station_layer],
            initial_view_state=view_state,
            tooltip=map_tooltip,
            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        ),
        use_container_width=True,
        height=440,
    )
    st.caption("สัญลักษณ์สีบนแผนที่: 🔴 วิกฤต (>= critical_level) | 🟠 เฝ้าระวัง/น้ำเริ่มล้น (>= overflow_level) | 🟢 ปกติ | 🔵 จุดติดตั้งหัววัด")

with col_road_tbl:
    display_roads_df = df_roads_eval.drop(columns=["_severity", "_status_code"])

    def highlight_road_rows(row):
        st_val = str(row["สถานะประเมิน"])
        if "วิกฤต" in st_val:
            return ["background-color: #FADBD8; color: #78281F; font-weight: 500;"] * len(row)
        elif "เฝ้าระวัง" in st_val:
            return ["background-color: #FCF3CF; color: #7D6608; font-weight: 500;"] * len(row)
        return [""] * len(row)

    st.dataframe(
        display_roads_df.style.apply(highlight_road_rows, axis=1),
        use_container_width=True,
        height=395,
        hide_index=True,
    )
    roads_csv_bytes = display_roads_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ ดาวน์โหลดผลประเมินถนนเสี่ยง bangplasoi_rd02 (.csv)",
        data=roads_csv_bytes,
        file_name=f"bangplasoi_rd02_impact_{selected_date}_{peak_time_hhmm.replace(':', '')}.csv",
        mime="text/csv",
    )

# ==============================================================================
# 12. ตารางข้อมูลเวลาและความสูงน้ำรายนาที + ไฮไลต์เกณฑ์เฝ้าระวัง/วิกฤต + ดาวน์โหลด
# ==============================================================================
with st.expander("📋 ตารางข้อมูลเวลาและความสูงน้ำจากค่าจริงและค่าพยากรณ์ (ทุก 1 นาที) — สถานีตำบลบางปลาสร้อย", expanded=True):
    st.markdown(
        f"""
        <div style="display:flex; gap:14px; flex-wrap:wrap; margin-bottom:10px; align-items:center;">
            <span style="font-weight:600;">คำอธิบายแถบสีเกณฑ์ระดับน้ำ (ต.บางปลาสร้อย):</span>
            <span style="background-color:#FCF3CF; color:#7D6608; border:1px solid #F1C40F; padding:4px 12px; border-radius:6px; font-weight:600; font-size:0.9rem;">
                ■ เกณฑ์เฝ้าระวัง (Warning: ≥ {warn_level:.2f} ม.)
            </span>
            <span style="background-color:#FADBD8; color:#78281F; border:1px solid #E74C3C; padding:4px 12px; border-radius:6px; font-weight:600; font-size:0.9rem;">
                ■ เกณฑ์วิกฤต (Critical: ≥ {crit_level:.2f} ม.)
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    date_rows, time_rows, actual_str_rows, forecast_str_rows, status_rows, eval_levels = [], [], [], [], [], []

    for m in range(301):
        d_label = date_strings_301[m] if m < len(date_strings_301) else selected_date
        t_label = full_times_301[m] if m < len(full_times_301) else f"นาทีที่ {m}"
        act_v = actual_map.get(m, np.nan)
        fc_v = forecast_map.get(m, np.nan)

        actual_str_rows.append(f"{act_v:.2f}" if not np.isnan(act_v) else "")
        forecast_str_rows.append(f"{fc_v:.2f}" if not np.isnan(fc_v) else "")

        active_lvl = fc_v if not np.isnan(fc_v) else act_v
        eval_levels.append(active_lvl)

        if not np.isnan(active_lvl) and active_lvl >= crit_level - 1e-9:
            status_rows.append("เกณฑ์วิกฤต")
        elif not np.isnan(active_lvl) and active_lvl >= warn_level - 1e-9:
            status_rows.append("เกณฑ์เฝ้าระวัง")
        else:
            status_rows.append("ปกติ")

        date_rows.append(d_label)
        time_rows.append(t_label)

    water_table_df = pd.DataFrame(
        {
            "วันที่ (Date)": date_rows,
            "เวลา (Time)": time_rows,
            "ระดับน้ำจริง (Actual, m)": actual_str_rows,
            "ระดับน้ำพยากรณ์ (Forecast, m)": forecast_str_rows,
            "สถานะเกณฑ์ระดับน้ำ": status_rows,
        }
    )

    def highlight_threshold_rows(row):
        lvl = eval_levels[row.name]
        if not np.isnan(lvl) and lvl >= crit_level - 1e-9:
            return ["background-color: #FADBD8; color: #78281F; font-weight: 500;"] * len(row)
        elif not np.isnan(lvl) and lvl >= warn_level - 1e-9:
            return ["background-color: #FCF3CF; color: #7D6608; font-weight: 500;"] * len(row)
        return [""] * len(row)

    st.dataframe(water_table_df.style.apply(highlight_threshold_rows, axis=1), use_container_width=True, height=360)

    csv_out = water_table_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ ดาวน์โหลดตารางข้อมูลเวลาและความสูงน้ำ ต.บางปลาสร้อย (.csv)",
        data=csv_out,
        file_name=f"water_level_forecast_bangplasoi_{selected_date}_{peak_time_hhmm.replace(':', '')}.csv",
        mime="text/csv",
    )

# ==============================================================================
# 13. ระบบ Auto-Refresh ดึงข้อมูล API อัตโนมัติทุก 5 นาที
# ==============================================================================
if auto_refresh and "API" in input_mode:
    st.caption("⏳ ระบบทำงานแบบ Real-Time — จะดึงข้อมูลใหม่จาก API บางปลาสร้อยอัตโนมัติทุก 5 นาที")
    time.sleep(300)
    st.rerun()
