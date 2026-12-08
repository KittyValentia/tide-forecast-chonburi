import base64
import glob
import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
import numpy as np
import pandas as pd

# รองรับความเข้ากันได้ระหว่าง Pandas 2.x กับ Altair 4.x
if not hasattr(pd.Series, "iteritems"):
    pd.Series.iteritems = pd.Series.items

import altair as alt
import streamlit as st

st.set_page_config(
    page_title="ระบบพยากรณ์ระดับน้ำทะเลหนุน (ต.บางปลาสร้อย)",
    page_icon="🌊",
    layout="wide",
)

PUBLISH_FILE = "published_forecast.json"
BPS_CONFIG_FILE = "bangplasoi_config.json"
TZ_TH = timezone(timedelta(hours=7))

# ค่าเริ่มต้น API Endpoint ของสถานีบางปลาสร้อย (สามารถแก้ไขเพิ่มเติมได้ผ่าน Secrets: BANGPLASOI_API_URL หรือเมนูเจ้าหน้าที่ในหน้าเว็บ)
DEFAULT_BPS_API_URL = "http://119.59.118.223/api/water-level/"

THAI_MONTHS_SHORT = [
    "", "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
]


def now_thailand():
    """คืนค่าวัน-เวลาปัจจุบันตามเวลาประเทศไทย (UTC+7)"""
    return datetime.now(TZ_TH).replace(tzinfo=None)


def format_thai_date(iso_date_str):
    """แปลง YYYY-MM-DD เป็นวันที่ภาษาไทย เช่น 2026-12-02 -> 2 ธ.ค. 2569"""
    try:
        dt = datetime.strptime(str(iso_date_str).strip()[:10], "%Y-%m-%d")
        return f"{dt.day} {THAI_MONTHS_SHORT[dt.month]} {dt.year + 543}"
    except Exception:
        return str(iso_date_str)


# ==============================================================================
# 1. ระบบจัดการสิทธิ์ผู้ใช้ & บันทึก/ดึงการตั้งค่า API และผลพยากรณ์กลาง
# ==============================================================================
def get_secret_safe(key, default=""):
    try:
        val = st.secrets.get(key, default)
        if val is not None and str(val).strip() != "":
            return str(val)
    except Exception:
        pass
    return os.environ.get(key, default)


def load_bangplasoi_api_config():
    """โหลด URL และ Token ของ API สถานีบางปลาสร้อยจาก Secrets, Env หรือไฟล์ Config (หากไม่มีให้ใช้ค่าเริ่มต้น)"""
    url_env = (
        get_secret_safe("BANGPLASOI_API_URL", "").strip()
        or get_secret_safe("BANGPLASOI_DATA_URL", "").strip()
    )
    tok_env = get_secret_safe("BANGPLASOI_API_TOKEN", "").strip()
    if url_env:
        return url_env, tok_env
    if os.path.exists(BPS_CONFIG_FILE):
        try:
            with open(BPS_CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                u = str(cfg.get("api_url") or cfg.get("data_url") or "").strip()
                t = str(cfg.get("api_token", "")).strip()
                if u:
                    return u, t
        except Exception:
            pass
    return DEFAULT_BPS_API_URL, tok_env


def save_bangplasoi_api_config(api_url, api_token=""):
    """บันทึกการตั้งค่า API Endpoint ของสถานีบางปลาสร้อย"""
    payload = {
        "api_url": str(api_url).strip(),
        "data_url": str(api_url).strip(),
        "api_token": str(api_token).strip(),
    }
    with open(BPS_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_all_published_forecasts():
    if os.path.exists(PUBLISH_FILE):
        try:
            with open(PUBLISH_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def make_json_safe(obj):
    """แปลงข้อมูลจาก Pandas / NumPy / Datetime ให้เป็นชนิดพื้นฐานที่ json.dumps รองรับ 100%"""
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, np.ndarray, pd.Series)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    if isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def compute_payload_signature(payload_dict):
    """สร้างลายนิ้วมือข้อมูลสำคัญ เพื่อตรวจสอบว่าผลพยากรณ์มีการเปลี่ยนแปลงจริงหรือไม่"""
    key_fields = make_json_safe({
        "date_label": payload_dict.get("date_label"),
        "peak_time": payload_dict.get("time_peak_display"),
        "m1_val": payload_dict.get("m1_val"),
        "m1_sub": payload_dict.get("m1_sub"),
        "m2_val": payload_dict.get("m2_val"),
        "alert_type": payload_dict.get("alert_type"),
    })
    raw = json.dumps(key_fields, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def save_published_forecast(payload_dict, force_github=False):
    """บันทึกผลพยากรณ์ล่าสุดของบางปลาสร้อยลงไฟล์กลาง และซิงก์ขึ้น GitHub อัตโนมัติ"""
    station_key = "bangplasoi"
    all_data = load_all_published_forecasts()
    existing_station = all_data.get(station_key, {})
    safe_payload = make_json_safe(payload_dict)
    new_sig = compute_payload_signature(safe_payload)
    old_sig = existing_station.get("_sig", "")

    payload_to_save = dict(safe_payload)
    payload_to_save["_sig"] = new_sig
    all_data[station_key] = payload_to_save
    json_str = json.dumps(all_data, ensure_ascii=False, indent=2, default=str)

    with open(PUBLISH_FILE, "w", encoding="utf-8") as f:
        f.write(json_str)

    if not force_github and new_sig == old_sig:
        return True, "ข้อมูลพยากรณ์ล่าสุดเป็นปัจจุบันอยู่แล้ว"

    gh_token = get_secret_safe("GITHUB_TOKEN", "").strip()
    gh_repo = get_secret_safe("GITHUB_REPO", "").strip()
    gh_repo = re.sub(r"^https?://github\.com/", "", gh_repo).removesuffix(".git").strip("/")
    gh_branch = get_secret_safe("GITHUB_BRANCH", "main").strip()

    if gh_token and gh_repo:
        api_url = f"https://api.github.com/repos/{gh_repo}/contents/{PUBLISH_FILE}"
        headers = {
            "Authorization": f"Bearer {gh_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "Streamlit-Tide-Dashboard",
        }
        sha = None
        try:
            req_get = urllib.request.Request(f"{api_url}?ref={gh_branch}", headers=headers)
            with urllib.request.urlopen(req_get, timeout=10) as resp:
                existing = json.loads(resp.read().decode("utf-8"))
                sha = existing.get("sha")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                return False, f"บันทึกในเซิร์ฟเวอร์สำเร็จ แต่ดึงสถานะ GitHub ไม่สำเร็จ (HTTP {e.code})"
        except Exception as e:
            return False, f"บันทึกในเซิร์ฟเวอร์สำเร็จ แต่เชื่อมต่อ GitHub ไม่ได้: {e}"

        body = {
            "message": "Auto-publish latest forecast for bangplasoi",
            "content": base64.b64encode(json_str.encode("utf-8")).decode("ascii"),
            "branch": gh_branch,
        }
        if sha:
            body["sha"] = sha

        try:
            req_put = urllib.request.Request(
                api_url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="PUT",
            )
            with urllib.request.urlopen(req_put, timeout=10) as resp:
                if resp.status in (200, 201):
                    return True, "✅ อัปเดตและเผยแพร่ผลพยากรณ์อัตโนมัติเรียบร้อยแล้ว"
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            return False, f"บันทึกในเซิร์ฟเวอร์สำเร็จ แต่ซิงก์ GitHub ไม่สำเร็จ: HTTP {e.code} -> {detail}"
        except Exception as e:
            return False, f"บันทึกในเซิร์ฟเวอร์สำเร็จ แต่ซิงก์ GitHub ไม่สำเร็จ: {e}"

    return True, "✅ อัปเดตและเผยแพร่ผลพยากรณ์อัตโนมัติเรียบร้อยแล้ว"


# ==============================================================================
# 2. สมการฮาร์มอนิก & อัลกอริทึม Rolling Anchor (สถานีบางปลาสร้อย)
# ==============================================================================
def harmonic_peak_locked(t, H0, A, T_half=360.0):
    return H0 + A * np.cos(np.pi * (t - 300.0) / T_half)


def harmonic_anchored(t, t_anchor, h_anchor, A_base, T_half=360.0):
    """สมการเส้นโค้งฮาร์มอนิกแบบตรึงจุดตรวจวัดล่าสุด (Anchored Harmonic Curve)"""
    return h_anchor + A_base * (
        np.cos(np.pi * (t - 300.0) / T_half) - np.cos(np.pi * (t_anchor - 300.0) / T_half)
    )


def compute_fresh_jump_rolling_anchor(
    t_obs,
    h_obs,
    A_base=0.84,
    H0_base=0.92,
    T_half=360.0,
    fresh_tol=0.005,
    spike_limit=0.80,
):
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

    t_anchor, h_anchor = valid_t[0], valid_h[0]
    for i in range(1, len(valid_h)):
        if abs(valid_h[i] - valid_h[i - 1]) > fresh_tol:
            t_anchor, h_anchor = valid_t[i], valid_h[i]
    return t_anchor, h_anchor, valid_t, valid_h, spike_count


# ==============================================================================
# 3. ฟังก์ชันจัดการวัน-เวลา และตัวแปลงข้อมูล API / CSV
# ==============================================================================
def normalize_date_str_flexible(val):
    """แปลงวันที่จาก tide_table.csv (รองรับทั้ง YYYY-MM-DD, DD/MM/YYYY และ พ.ศ.) เป็น YYYY-MM-DD"""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    m_iso = re.match(r"^(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})", s)
    if m_iso:
        y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if y > 2400:
            y -= 543
        try:
            return datetime(y, m, d).strftime("%Y-%m-%d")
        except ValueError:
            pass
    m_dmy = re.match(r"^(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})", s)
    if m_dmy:
        d, m, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if y > 2400:
            y -= 543
        try:
            return datetime(y, m, d).strftime("%Y-%m-%d")
        except ValueError:
            pass
    dt_p = pd.to_datetime(s, dayfirst=True, errors="coerce")
    if pd.notna(dt_p):
        y = dt_p.year - 543 if dt_p.year > 2400 else dt_p.year
        return f"{y:04d}-{dt_p.month:02d}-{dt_p.day:02d}"
    return s


def load_tide_table(filepath="tide_table.csv"):
    if not os.path.exists(filepath):
        return pd.DataFrame(
            {
                "date": ["2026-11-26", "2026-11-27", "2026-12-01", "2026-12-02"],
                "date_norm": ["2026-11-26", "2026-11-27", "2026-12-01", "2026-12-02"],
                "peak_round": [1, 1, 1, 1],
                "peak_time": ["07:30", "08:30", "11:10", "11:34"],
                "peak_time_clean": ["07:30", "08:30", "11:10", "11:34"],
            }
        )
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
        df_t["date_norm"] = df_t["date"].apply(normalize_date_str_flexible)
    else:
        df_t["date_norm"] = ""
    if "peak_round" not in df_t.columns and (df_t["date_norm"] != "").any():
        df_t["peak_round"] = df_t.groupby("date_norm").cumcount() + 1
    df_t["peak_time_clean"] = df_t["peak_time"].astype(str).str.strip()
    return df_t


def parse_time_dt(time_str):
    t_clean = str(time_str).strip().replace("น.", "").strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t_clean, fmt), fmt
        except ValueError:
            continue
    return None, "%H:%M"


def format_thai_time(time_str):
    t_clean = str(time_str).strip()
    return t_clean if t_clean.endswith("น.") else f"{t_clean} น."


def select_best_tide_round(df_tide_table, target_date_str, reference_dt=None):
    """เลือกรอบน้ำขึ้นสูงสุดที่เหมาะสมที่สุดจาก tide_table.csv"""
    if df_tide_table is None or df_tide_table.empty:
        return "08:11", 1, 1

    day_rows = df_tide_table[df_tide_table["date_norm"] == target_date_str]
    if day_rows.empty:
        return "08:11", 1, 1
    total_rounds = len(day_rows)
    if total_rounds == 1 or reference_dt is None:
        r0 = day_rows.iloc[0]
        return r0["peak_time_clean"], int(r0.get("peak_round", 1)), total_rounds

    for _, row in day_rows.iterrows():
        pt_dt, _ = parse_time_dt(row["peak_time_clean"])
        if pt_dt is None:
            continue
        peak_full = datetime.strptime(f"{target_date_str} {pt_dt.strftime('%H:%M')}", "%Y-%m-%d %H:%M")
        start_full = peak_full - timedelta(minutes=300)
        if (start_full - timedelta(minutes=60)) <= reference_dt <= (peak_full + timedelta(minutes=45)):
            return row["peak_time_clean"], int(row.get("peak_round", 1)), total_rounds

    for _, row in day_rows.iterrows():
        pt_dt, _ = parse_time_dt(row["peak_time_clean"])
        if pt_dt is None:
            continue
        peak_full = datetime.strptime(f"{target_date_str} {pt_dt.strftime('%H:%M')}", "%Y-%m-%d %H:%M")
        if peak_full >= reference_dt:
            return row["peak_time_clean"], int(row.get("peak_round", 1)), total_rounds

    r_last = day_rows.iloc[-1]
    return r_last["peak_time_clean"], int(r_last.get("peak_round", total_rounds)), total_rounds


THAI_MONTH_MAP = {
    "ม.ค.": 1, "มกราคม": 1,
    "ก.พ.": 2, "กุมภาพันธ์": 2,
    "มี.ค.": 3, "มีนาคม": 3,
    "เม.ย.": 4, "เมษายน": 4,
    "พ.ค.": 5, "พฤษภาคม": 5,
    "มิ.ย.": 6, "มิถุนายน": 6,
    "ก.ค.": 7, "กรกฎาคม": 7,
    "ส.ค.": 8, "สิงหาคม": 8,
    "ก.ย.": 9, "กันยายน": 9,
    "ต.ค.": 10, "ตุลาคม": 10,
    "พ.ย.": 11, "พฤศจิกายน": 11,
    "ธ.ค.": 12, "ธันวาคม": 12,
}


def parse_thai_or_iso_datetime(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (datetime, pd.Timestamp)):
        ts = pd.Timestamp(val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(TZ_TH)
        return ts.to_pydatetime().replace(tzinfo=None)
    if isinstance(val, (int, float)) and 30000 < float(val) < 80000:
        try:
            return (datetime(1899, 12, 30) + timedelta(days=float(val))).replace(microsecond=0)
        except Exception:
            pass

    raw_str = str(val).strip()
    if not raw_str or raw_str.lower() == "nan":
        return None

    # ISO 8601 ที่มี Timezone เช่น 2026-12-02T04:20:00Z หรือ +07:00
    if re.search(r"(Z|[+\-]\d{2}:?\d{2})$", raw_str) and re.match(r"^\d{4}-\d{2}-\d{2}", raw_str):
        try:
            ts_iso = pd.to_datetime(raw_str, utc=True)
            if pd.notna(ts_iso):
                return ts_iso.tz_convert(TZ_TH).to_pydatetime().replace(tzinfo=None)
        except Exception:
            pass

    s = raw_str.replace(",", " ").replace("T", " ")
    s = re.sub(r"\s+", " ", s).strip()

    # รูปแบบภาษาไทย เช่น "2 ธ.ค. 2569 11:20:00"
    m_th = re.match(r"^(\d{1,2})\s+([^\s\d]+)\s+(\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m_th:
        day, mon_th, year, hour, minute, sec = m_th.groups()
        mon_num = THAI_MONTH_MAP.get(mon_th.strip())
        if mon_num is not None:
            year_int = int(year)
            if year_int > 2400:
                year_int -= 543
            sec_int = int(sec) if sec is not None else 0
            try:
                return datetime(year_int, mon_num, int(day), int(hour), int(minute), sec_int)
            except ValueError:
                pass

    # รูปแบบ DD/MM/YYYY หรือ DD-MM-2569 HH:MM[:SS]
    m = re.match(r"^(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m:
        day, month, year, hour, minute, sec = m.groups()
        year_int = int(year)
        if year_int > 2400:
            year_int -= 543
        sec_int = int(sec) if sec is not None else 0
        try:
            return datetime(year_int, int(month), int(day), int(hour), int(minute), sec_int)
        except ValueError:
            pass

    # รูปแบบ YYYY-MM-DD HH:MM[:SS]
    m_iso = re.match(r"^(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m_iso:
        year, month, day, hour, minute, sec = m_iso.groups()
        year_int = int(year)
        if year_int > 2400:
            year_int -= 543
        sec_int = int(sec) if sec is not None else 0
        try:
            return datetime(year_int, int(month), int(day), int(hour), int(minute), sec_int)
        except ValueError:
            pass

    try:
        dt_fallback = pd.to_datetime(s, dayfirst=True, errors="coerce")
        if pd.notna(dt_fallback):
            dt_py = dt_fallback.to_pydatetime().replace(tzinfo=None)
            if dt_py.year > 2400:
                dt_py = dt_py.replace(year=dt_py.year - 543)
            return dt_py
    except Exception:
        pass
    return None


def normalize_header_if_needed(df):
    cols_joined = " ".join(str(c) for c in df.columns)
    if any(k in cols_joined for k in ("ระดับน้ำจริง", "Actual", "ระดับน้ำตรวจวัด", "วัน-เวลา", "timestamp", "Water", "water_level", "watet_level")):
        return df
    for r_idx in range(min(10, len(df))):
        row_vals = [str(v).strip() for v in df.iloc[r_idx].tolist()]
        row_joined = " ".join(row_vals)
        if any(k in row_joined for k in ("ระดับน้ำจริง", "Actual", "ระดับน้ำตรวจวัด", "วัน-เวลา", "timestamp", "Water", "water_level", "watet_level")):
            new_cols = [v if v and v.lower() != "nan" else f"Unnamed: {i}" for i, v in enumerate(row_vals)]
            df_new = df.iloc[r_idx + 1 :].copy().reset_index(drop=True)
            df_new.columns = new_cols
            return df_new
    return df


def find_matching_column(columns, exact_name, keywords):
    clean_map = {str(c).strip(): c for c in columns}
    if exact_name in clean_map:
        return clean_map[exact_name]
    for col in columns:
        c_low = str(col).strip().lower()
        if any(kw.lower() in c_low for kw in keywords):
            return col
    return None


def read_dataframe_from_bytes(raw_bytes, file_name):
    fn_lower = file_name.lower()
    if fn_lower.endswith(".csv"):
        for enc in ["utf-8-sig", "utf-8", "cp874", "tis-620"]:
            try:
                df_loaded = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            df_loaded = pd.read_csv(io.BytesIO(raw_bytes), errors="replace")
    else:
        xls = pd.ExcelFile(io.BytesIO(raw_bytes))
        sheet_name = "Real-Time Data" if "Real-Time Data" in xls.sheet_names else xls.sheet_names[0]
        df_loaded = pd.read_excel(xls, sheet_name=sheet_name)
    return normalize_header_if_needed(df_loaded)


def load_uploaded_file(uploaded_file):
    return read_dataframe_from_bytes(uploaded_file.getvalue(), uploaded_file.name)


def normalize_google_sheet_url(url):
    """แปลงลิงก์ Google Sheets ให้เป็นลิงก์ดาวน์โหลด CSV อัตโนมัติ"""
    u = url.strip()
    m = re.search(r"docs\.google\.com/spreadsheets/d/([a-zA-Z0-9-_]+)", u)
    if m and "export?format=csv" not in u and "gviz/tq" not in u:
        sheet_id = m.group(1)
        gid_m = re.search(r"gid=(\d+)", u)
        gid_param = f"&gid={gid_m.group(1)}" if gid_m else ""
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv{gid_param}"
    return u


def parse_telemetry_json_to_df(payload):
    """แปลงข้อมูล JSON API ของหัววัดบางปลาสร้อยให้เป็น DataFrame มาตรฐาน"""
    if isinstance(payload, dict):
        data_field = payload.get("data")
        if isinstance(data_field, list) and len(data_field) > 0 and isinstance(data_field[0], dict) and "dataPoints" in data_field[0]:
            series_map = {}
            for item in data_field:
                s_name = str(item.get("name", "")).strip()
                pts = item.get("dataPoints", [])
                if pts:
                    df_s = pd.DataFrame(pts)
                    if "label" in df_s.columns and "y" in df_s.columns:
                        df_s = df_s[["label", "y"]].rename(columns={"label": "วัน-เวลา", "y": s_name})
                        series_map[s_name] = df_s

            wl_key = next((k for k in series_map if "ระดับน้ำ" in k or "water" in k.lower() or "level" in k.lower()), None)
            if wl_key is not None:
                return series_map[wl_key].copy()

        if isinstance(data_field, dict) and "sensors" in data_field:
            rows = []
            for sensor in data_field.get("sensors", []):
                row_item = {}
                for param in sensor.get("parameters", []):
                    p_name = str(param.get("parameter_disp_name", "")).strip()
                    if param.get("date"):
                        row_item["วัน-เวลา"] = param.get("date")
                    if p_name:
                        row_item[p_name] = param.get("data")
                if row_item:
                    rows.append(row_item)
            if rows:
                return pd.DataFrame(rows)

        for list_key in ("data", "records", "items", "rows", "result", "logs", "values", "history"):
            if isinstance(payload.get(list_key), list) and len(payload[list_key]) > 0:
                return normalize_header_if_needed(pd.DataFrame(payload[list_key]))

        # รองรับกรณี API ส่งกลับเป็น JSON Object จุดล่าสุดเพียงรายการเดียว
        if any(k in payload for k in ("water_level", "watet_level", "ระดับน้ำ", "wl")):
            return normalize_header_if_needed(pd.DataFrame([payload]))

    elif isinstance(payload, list) and len(payload) > 0:
        return normalize_header_if_needed(pd.DataFrame(payload))

    return None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_bangplasoi_api_raw_df(url, api_token=""):
    """ดึงข้อมูลสดจาก API สถานีบางปลาสร้อย (รองรับ JSON API, CSV API และ Google Sheets)"""
    u_clean = str(url).strip()
    if not u_clean:
        raise ConnectionError("ไม่ได้ระบุ URL ของ API")

    target_url = normalize_google_sheet_url(u_clean)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TideForecastDashboard/2.1",
        "Accept": "application/json, text/csv, */*",
    }
    if api_token:
        headers["Authorization"] = api_token if api_token.lower().startswith("bearer ") else f"Bearer {api_token}"

    try:
        req = urllib.request.Request(target_url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_bytes = resp.read()
            content_type = resp.headers.get("Content-Type", "").lower()

        text_preview = raw_bytes[:500].decode("utf-8", errors="ignore").lstrip()
        if "application/json" in content_type or text_preview.startswith("{") or text_preview.startswith("["):
            payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            df_json = parse_telemetry_json_to_df(payload)
            if df_json is not None and not df_json.empty:
                return df_json
            raise ValueError("API ตอบกลับ JSON แต่ไม่มีรายการข้อมูลระดับน้ำ")

        df_csv = read_dataframe_from_bytes(raw_bytes, "live_api_feed.csv")
        if df_csv is not None and not df_csv.empty:
            return df_csv
        raise ValueError("ไฟล์ CSV จาก API ว่างเปล่า")
    except Exception as e:
        raise ConnectionError(f"{type(e).__name__}: {e}")


def extract_sensor_timeseries_df(raw_df, default_unit="cm"):
    """แยกคอลัมน์วัน-เวลา และระดับน้ำ (แปลงหน่วย ซม. -> ม. อัตโนมัติ) จากทั้งข้อมูล API และไฟล์ CSV"""
    if raw_df is None or raw_df.empty:
        return None
    df_clean = raw_df.dropna(how="all").copy()

    dt_col = find_matching_column(
        df_clean.columns,
        "วัน-เวลา",
        ["วัน-เวลา", "timestamp", "datetime", "date_time", "วันที่และเวลา", "label", "recorded_at", "created_at", "updated_at"],
    )
    # 1. ค้นหาคอลัมน์ระดับน้ำจริงก่อนเสมอ (ป้องกันไม่ให้ไปหยิบ measure_level หรือ ref_level)
    wl_col = None
    priority_wl_keys = [
        "water_level",
        "watet_level",
        "ระดับน้ำตรวจวัด (cm)",
        "ระดับน้ำ (ม.)",
        "ระดับน้ำตรวจวัด",
        "ระดับน้ำจริง",
        "ระดับน้ำ",
        "water",
        "actual",
        "wl",
    ]
    exclude_wl_keys = ["measure_level", "ref_level", "reference"]

    clean_cols = {str(c).strip().lower(): c for c in df_clean.columns}
    for key in priority_wl_keys:
        if key in clean_cols:
            wl_col = clean_cols[key]
            break

    if wl_col is None:
        for col in df_clean.columns:
            c_low = str(col).strip().lower()
            if any(ex in c_low for ex in exclude_wl_keys):
                continue
            if any(kw in c_low for kw in ["water_level", "watet_level", "ระดับน้ำ", "water", "actual", "wl", "level"]):
                wl_col = col
                break

    if dt_col is not None:
        df_clean["dt"] = df_clean[dt_col].apply(parse_thai_or_iso_datetime)
    else:
        d_only = find_matching_column(df_clean.columns, "วันที่", ["วันที่", "date"])
        t_only = find_matching_column(df_clean.columns, "เวลา", ["เวลา", "time"])
        if d_only is not None and t_only is not None:
            combined = df_clean[d_only].astype(str).str.strip() + " " + df_clean[t_only].astype(str).str.strip()
            df_clean["dt"] = combined.apply(parse_thai_or_iso_datetime)
        else:
            return None

    if wl_col is None:
        return None

    df_clean = df_clean[df_clean["dt"].notna()].sort_values("dt").reset_index(drop=True)
    if df_clean.empty:
        return None

    wl_num = pd.to_numeric(df_clean[wl_col], errors="coerce")
    wl_header_low = str(wl_col).strip().lower()

    # ตรวจสอบหน่วยเมตรที่ระบุชัดเจนในชื่อคอลัมน์ก่อน (เช่น เทมเพลตที่ระบุหน่วย ม. หรือ m MSL)
    if default_unit == "m" or any(u in wl_header_low for u in ("(m)", " m)", "(ม.)", " ม.)", "msl", "meters", "เมตร")):
        df_clean["wl_m"] = wl_num
    # บังคับแปลง ซม. -> ม. (หาร 100) สำหรับคีย์ water_level ของ API บางปลาสร้อย และไฟล์หน่วย cm
    elif (
        default_unit == "cm"
        or wl_header_low in ("water_level", "watet_level", "water_level_cm")
        or "(cm)" in wl_header_low
        or " cm)" in wl_header_low
        or "ซม" in wl_header_low
        or "_cm" in wl_header_low
    ):
        df_clean["wl_m"] = wl_num / 100.0
    else:
        med_val = wl_num.dropna().median() if wl_num.notna().any() else 0.0
        df_clean["wl_m"] = wl_num / 100.0 if med_val > 5.0 else wl_num

    df_valid = df_clean[df_clean["wl_m"].notna()].reset_index(drop=True)
    return df_valid if not df_valid.empty else None


def discover_local_bangplasoi_file():
    """ค้นหาไฟล์ CSV/Excel สำรองของสถานีบางปลาสร้อยในโฟลเดอร์โปรเจกต์"""
    candidates = []
    for pattern in ("*.csv", "*.xlsx", "*.xls"):
        for path in glob.glob(pattern):
            base = os.path.basename(path).lower()
            if base == "tide_table.csv":
                continue
            if not any(k in base for k in ("kosichang", "sichang", "kham", "เกาะสีชัง", "เกาะขาม")):
                candidates.append(path)

    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for path in candidates:
        try:
            with open(path, "rb") as f:
                df_test = read_dataframe_from_bytes(f.read(), path)
            parsed_df = extract_sensor_timeseries_df(df_test, default_unit="cm")
            if parsed_df is not None and len(parsed_df) > 0:
                return path, df_test
        except Exception:
            continue
    return None, None


# ==============================================================================
# 4. ฟังก์ชันคำนวณผลพยากรณ์สถานีตำบลบางปลาสร้อย
# ==============================================================================
def build_bangplasoi_forecast_payload(
    raw_df,
    df_tide_table,
    selected_date=None,
    H0_base=0.92,
    A_base=0.84,
    warn_level=1.86,
    crit_level=1.97,
    source_desc="อัปเดตอัตโนมัติจาก API",
    force_current_day=True,
    api_configured=True,
):
    now_th = now_thailand()
    today_str = now_th.strftime("%Y-%m-%d")

    df_clean = extract_sensor_timeseries_df(raw_df, default_unit="cm") if raw_df is not None else None
    avail_dates = (
        sorted(df_clean["dt"].dt.strftime("%Y-%m-%d").unique().tolist())
        if df_clean is not None and not df_clean.empty
        else []
    )
    latest_sensor_date = avail_dates[-1] if avail_dates else None
    latest_sensor_dt_str = (
        df_clean["dt"].max().strftime("%Y-%m-%d %H:%M")
        if df_clean is not None and not df_clean.empty
        else None
    )

    if selected_date is None:
        if force_current_day:
            selected_date = today_str
        elif today_str in avail_dates:
            selected_date = today_str
        elif avail_dates:
            selected_date = avail_dates[-1]
        else:
            selected_date = today_str

    day_df = (
        df_clean[df_clean["dt"].dt.strftime("%Y-%m-%d") == selected_date].copy()
        if df_clean is not None
        else pd.DataFrame()
    )
    ref_dt = now_th if selected_date == today_str else (day_df["dt"].max() if not day_df.empty else now_th)
    peak_time_raw, peak_round, total_rounds = select_best_tide_round(df_tide_table, selected_date, reference_dt=ref_dt)

    A_eff = 0.42 if (total_rounds >= 2 and peak_round >= 2 and abs(A_base - 0.84) < 1e-6) else A_base

    peak_dt_parsed, _ = parse_time_dt(peak_time_raw)
    peak_time_hhmm = peak_dt_parsed.strftime("%H:%M") if peak_dt_parsed else "08:11"
    t_peak_full = datetime.strptime(f"{selected_date} {peak_time_hhmm}", "%Y-%m-%d %H:%M")
    t_start_full = t_peak_full - timedelta(minutes=300)
    cycle_window_str = f"{t_start_full.strftime('%H:%M')} - {t_peak_full.strftime('%H:%M')} น."

    full_times_301 = [(t_start_full + timedelta(minutes=m)).strftime("%H:%M") for m in range(301)]
    dates_301 = [(t_start_full + timedelta(minutes=m)).strftime("%Y-%m-%d") for m in range(301)]

    t_all = np.arange(0, 301, 1, dtype=float)
    h_astro = harmonic_peak_locked(t_all, H0=H0_base, A=A_eff)
    astro_peak = float(H0_base + A_eff)
    time_peak_display = format_thai_time(peak_time_hhmm)
    thai_date_display = format_thai_date(selected_date)

    full_actual_map = {}
    if df_clean is not None and not df_clean.empty:
        win_df = df_clean[(df_clean["dt"] >= t_start_full) & (df_clean["dt"] <= t_peak_full)].copy()
        win_df["min_idx"] = (win_df["dt"] - t_start_full).dt.total_seconds() / 60.0
        win_df["min_round"] = win_df["min_idx"].round().astype(int)

        # เก็บค่าระดับน้ำจริงทั้งหมดในช่วงนาที 1-300 (กรอง Spike แล้ว) สำหรับโหมดเจ้าหน้าที่เปิดซ้อนเพื่อตรวจความแม่นยำ
        win_full = win_df[(win_df["min_round"] >= 1) & (win_df["min_round"] <= 300)].copy()
        if not win_full.empty:
            _, _, full_t, full_h, _ = compute_fresh_jump_rolling_anchor(
                win_full["min_idx"].tolist(), win_full["wl_m"].tolist(), A_base=A_eff, H0_base=H0_base
            )
            full_actual_map = {
                int(round(m)): float(v)
                for m, v in zip(full_t, full_h)
                if 1 <= int(round(m)) <= 300
            }

        # ค่าระดับน้ำจริงสำหรับคำนวณและแสดงผลหลัก: จำกัดเฉพาะนาที 1-180 เท่านั้น (ก่อนเวลาน้ำขึ้นสูงสุด 2 ชม.) เพื่อคงค่าพยากรณ์ไว้
        win_cut = win_df[(win_df["min_round"] >= 1) & (win_df["min_round"] <= 180)].copy()
    else:
        win_cut = pd.DataFrame(columns=["min_idx", "min_round", "wl_m"])

    has_live_data = len(win_cut) > 0 and win_cut["wl_m"].notna().any()

    if has_live_data:
        t_anchor, h_anchor, valid_t, valid_h, _ = compute_fresh_jump_rolling_anchor(
            win_cut["min_idx"].tolist(), win_cut["wl_m"].tolist(), A_base=A_eff, H0_base=H0_base
        )
        t_fc = np.arange(int(round(t_anchor)), 301, 1, dtype=float)
        h_fc = harmonic_anchored(t_fc, t_anchor, h_anchor, A_base=A_eff)
        predicted_peak = float(h_fc[-1])
        surge_diff = predicted_peak - astro_peak
        anchor_time_str = (t_start_full + timedelta(minutes=int(round(t_anchor)))).strftime("%H:%M")

        m1_label = "จุดตรึงล่าสุด (Rolling Anchor)"
        m1_val = f"{h_anchor:.3f} ม."
        m1_sub = f"ข้อมูลจริงเวลา {anchor_time_str} น. (นาทีที่ {int(round(t_anchor))}/180)"
        actual_map = {int(round(m)): float(v) for m, v in zip(valid_t, valid_h) if 1 <= int(round(m)) <= 180}
        forecast_map = {int(round(m)): float(v) for m, v in zip(t_fc, h_fc) if 0 <= int(round(m)) <= 300}
        data_status_note = f"{source_desc} (วันที่ {thai_date_display} | ตรึงค่าพยากรณ์จากช่วงนาที 1–180)"
    else:
        t_fc = t_all
        h_fc = h_astro
        predicted_peak = astro_peak
        surge_diff = 0.0
        actual_map = {}
        forecast_map = {int(m): float(h_astro[m]) for m in range(301)}

        m1_label = "สถานะข้อมูลหัววัดวันนี้"
        m1_val = "รอตั้งค่า API" if not api_configured else "รอข้อมูลสด"
        if not api_configured:
            m1_sub = "ยังไม่ได้ใส่ลิงก์ API บางปลาสร้อย"
            data_status_note = f"พยากรณ์ฐานประจำวัน {thai_date_display} (ยังไม่ได้ตั้งค่าลิงก์ API สถานีบางปลาสร้อย)"
        elif latest_sensor_date:
            m1_sub = f"ข้อมูลล่าสุดในระบบ: {latest_sensor_dt_str}"
            data_status_note = (
                f"พยากรณ์ฐานประจำวัน {thai_date_display} (ไม่พบข้อมูลในช่วงนาทีที่ 1–180 ของรอบ {cycle_window_str} | ล่าสุดใน API: {latest_sensor_dt_str})"
            )
        else:
            m1_sub = f"รอบเวลาเป้าหมาย {cycle_window_str}"
            data_status_note = f"พยากรณ์ฐานประจำวัน {thai_date_display} ({source_desc})"

    breach_idx = np.where(h_fc >= crit_level)[0]
    if len(breach_idx) > 0:
        b_str = (t_start_full + timedelta(minutes=int(round(t_fc[breach_idx[0]])))).strftime("%H:%M")
        alert_type = "critical"
        alert_msg = (
            f"🚨 **แจ้งเตือนวิกฤต (ต.บางปลาสร้อย | {thai_date_display}):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.3f} ม.** ({time_peak_display}) "
            f"เริ่มเกินเกณฑ์วิกฤต ({crit_level:.2f} ม.) เวลา **{b_str} น.**"
        )
    elif predicted_peak >= warn_level:
        alert_type = "warning"
        alert_msg = (
            f"⚠️ **เกณฑ์เฝ้าระวัง (ต.บางปลาสร้อย | {thai_date_display}):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.3f} ม.** ({time_peak_display})"
        )
    else:
        alert_type = "normal"
        alert_msg = (
            f"✅ **สถานการณ์ปกติ (ต.บางปลาสร้อย | {thai_date_display}):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.3f} ม.** ({time_peak_display})"
        )

    payload_bps = {
        "published_at": f"{now_th.strftime('%Y-%m-%d %H:%M:%S')} | {data_status_note}",
        "date_label": selected_date,
        "thai_date_label": thai_date_display,
        "has_live_data": has_live_data,
        "api_configured": api_configured,
        "cycle_window_str": cycle_window_str,
        "latest_sensor_date": latest_sensor_date,
        "latest_sensor_dt_str": latest_sensor_dt_str,
        "avail_dates": avail_dates,
        "decimals": 3,
        "warn_level": float(warn_level),
        "crit_level": float(crit_level),
        "predicted_peak": predicted_peak,
        "time_peak_display": time_peak_display,
        "m1_label": m1_label,
        "m1_val": m1_val,
        "m1_sub": m1_sub,
        "m2_label": f"พยากรณ์ระดับน้ำสูงสุด ({peak_time_hhmm} น.)",
        "m2_val": f"{predicted_peak:.3f} ม.",
        "m2_sub": f"วันที่ {thai_date_display} (รอบที่ {peak_round})",
        "m3_label": "มวลน้ำส่วนเพิ่ม (Surge Anomaly)",
        "m3_val": f"{surge_diff:+.3f} ม.",
        "m3_sub": f"เทียบฐานดาราศาสตร์ {astro_peak:.2f} ม.",
        "m4_label": "ส่วนต่างเกณฑ์วิกฤต",
        "m4_val": f"{predicted_peak - crit_level:+.3f} ม.",
        "m4_sub": f"เกณฑ์วิกฤต {crit_level:.2f} ม.",
        "alert_type": alert_type,
        "alert_msg": alert_msg,
        "chart_title": f"Bang Pla Soi 300-Minute Tide Forecast | Date: {selected_date} ({thai_date_display}) | Peak: {peak_time_hhmm}",
        "y_title": "ระดับน้ำ (Meters)",
        "harmonic_vals": h_astro.tolist(),
        "actual_map": {str(k): v for k, v in actual_map.items()},
        "full_actual_map": {str(k): v for k, v in full_actual_map.items()},
        "forecast_map": {str(k): v for k, v in forecast_map.items()},
        "dates_301": dates_301,
        "times_301": full_times_301,
        "short_times_301": full_times_301,
    }
    return payload_bps, None


def auto_refresh_bangplasoi_from_api(df_tide_table, params_override=None):
    """ดึงข้อมูลสดจาก API สถานีบางปลาสร้อย คำนวณพยากรณ์ และเผยแพร่อัตโนมัติ"""
    raw_df = None
    source_desc = ""
    api_error_msg = ""

    api_url, api_token = load_bangplasoi_api_config()
    api_configured = bool(api_url and api_url.strip())

    if api_configured:
        try:
            raw_df = fetch_bangplasoi_api_raw_df(api_url, api_token=api_token)
            source_desc = "ดึงข้อมูลสดจาก API อัตโนมัติ"
        except Exception as e:
            raw_df = None
            api_error_msg = f"เชื่อมต่อ API ไม่สำเร็จ ({e})"

    # หาก API ยังไม่มีข้อมูลหรือเชื่อมต่อไม่ได้ชั่วคราว ให้ค้นหาไฟล์ข้อมูลล่าสุดในโปรเจกต์เป็นตัวสำรอง
    if raw_df is None or raw_df.empty:
        local_path, local_df = discover_local_bangplasoi_file()
        if local_df is not None:
            raw_df = local_df
            source_desc = f"ซิงก์ไฟล์สำรองอัตโนมัติ ({os.path.basename(local_path)})"

    p = params_override or {}
    payload, _ = build_bangplasoi_forecast_payload(
        raw_df=raw_df,
        df_tide_table=df_tide_table,
        selected_date=None,
        H0_base=p.get("H0_base", 0.92),
        A_base=p.get("A_base", 0.84),
        warn_level=p.get("warn_level", 1.86),
        crit_level=p.get("crit_level", 1.97),
        source_desc=source_desc or (api_error_msg if api_error_msg else "ตารางน้ำขึ้น-น้ำลงประจำวัน"),
        force_current_day=True,
        api_configured=api_configured,
    )

    if payload is not None and not payload.get("has_live_data") and api_error_msg:
        published_all = load_all_published_forecasts()
        cached_today = published_all.get("bangplasoi")
        if (
            cached_today
            and cached_today.get("date_label") == payload.get("date_label")
            and cached_today.get("has_live_data")
        ):
            cached_copy = dict(cached_today)
            cached_copy["api_error_msg"] = f"{api_error_msg} — กำลังแสดงผลจากข้อมูลสดล่าสุดที่บันทึกไว้ก่อนหน้า"
            return cached_copy

    if payload is not None:
        payload["api_url_active"] = api_url
        payload["api_error_msg"] = api_error_msg
        save_published_forecast(payload, force_github=False)
        return payload

    published_all = load_all_published_forecasts()
    return published_all.get("bangplasoi")


# ==============================================================================
# 5. ฟังก์ชันวาดกราฟ Altair และตารางรายนาที
# ==============================================================================
def render_forecast_chart(
    chart_title,
    y_title,
    dates_301,
    times_301,
    short_times_301,
    harmonic_vals,
    actual_map,
    forecast_map,
    warn_level,
    crit_level,
    predicted_peak,
    peak_time_display,
    decimals=3,
    full_actual_map=None,
    show_actual_overlay=False,
):
    t_all = np.arange(0, 301, 1)
    fmt_str = f"{{:.{decimals}f}}"

    actual_label = "ระดับน้ำตรวจวัดจริง (นาที 1–180)"
    fc_label = f"เส้นพยากรณ์ระดับน้ำ (Peak {fmt_str.format(predicted_peak)} ม.)"
    base_label = "เส้นฐานโค้งฮาร์มอนิก (Harmonic Base)"
    overlay_label = "ระดับน้ำจริงตรวจซ้อน (นาที 1–300 ตรวจความแม่นยำ)"
    warn_label = f"เกณฑ์เฝ้าระวัง ({warn_level:.2f} ม.)"
    crit_label = f"เกณฑ์วิกฤต ({crit_level:.2f} ม.)"

    # กรองเฉพาะนาทีที่ 1-180 สำหรับเส้นระดับน้ำจริงหลัก
    actual_1_180 = {int(m): float(v) for m, v in actual_map.items() if 1 <= int(m) <= 180}

    data_cols = {
        "minute_idx": t_all,
        "วันที่": [dates_301[m] for m in t_all],
        "เวลา": [format_thai_time(times_301[m]) for m in t_all],
        base_label: harmonic_vals,
        actual_label: [actual_1_180.get(int(m), np.nan) for m in t_all],
        fc_label: [forecast_map.get(int(m), np.nan) for m in t_all],
    }

    series_cols = [base_label, actual_label, fc_label]
    range_colors = ["royalblue", "#1f77b4", "#d62728"]

    has_overlay_pts = bool(show_actual_overlay and full_actual_map)
    if has_overlay_pts:
        overlay_1_300 = {int(m): float(v) for m, v in full_actual_map.items() if 1 <= int(m) <= 300}
        data_cols[overlay_label] = [overlay_1_300.get(int(m), np.nan) for m in t_all]
        series_cols.append(overlay_label)
        range_colors.append("#2ca02c")

    domain_names = series_cols + [warn_label, crit_label]
    range_colors = range_colors + ["#E6B800", "darkorange"]

    chart_df = pd.DataFrame(data_cols)

    lines_long = chart_df.melt(
        id_vars=["minute_idx", "วันที่", "เวลา"],
        value_vars=series_cols,
        var_name="ชุดข้อมูล",
        value_name="ระดับน้ำ",
    ).dropna(subset=["ระดับน้ำ"])

    thresh_df = pd.DataFrame({"ระดับน้ำ": [warn_level, crit_level], "ชุดข้อมูล": [warn_label, crit_label]})
    phase_df = pd.DataFrame([{"x0": 0, "x1": 180}, {"x0": 180, "x1": 300}])

    if hasattr(alt, "selection_point"):
        hover = alt.selection_point(fields=["minute_idx"], nearest=True, on="mouseover", empty=False)
        add_sel = lambda c, s: c.add_params(s)
    else:
        hover = alt.selection_single(fields=["minute_idx"], nearest=True, on="mouseover", empty="none")
        add_sel = lambda c, s: c.add_selection(s)

    tick_vals = list(range(0, 301, 30))
    tick_map = {m: short_times_301[m] for m in tick_vals if m < len(short_times_301)}
    label_expr = " ".join([f"datum.value == {m} ? '{lbl}' :" for m, lbl in tick_map.items()]) + " ''"

    bg1 = alt.Chart(phase_df.iloc[[0]]).mark_rect(opacity=0.14, color="#87CEEB").encode(x="x0:Q", x2="x1:Q")
    bg2 = alt.Chart(phase_df.iloc[[1]]).mark_rect(opacity=0.14, color="#FA8072").encode(x="x0:Q", x2="x1:Q")

    main_lines = (
        alt.Chart(lines_long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X(
                "minute_idx:Q",
                title="เวลา (แสดงทุกๆ 30 นาที)",
                scale=alt.Scale(domain=[0, 305]),
                axis=alt.Axis(values=tick_vals, labelExpr=label_expr),
            ),
            y=alt.Y("ระดับน้ำ:Q", title=y_title, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "ชุดข้อมูล:N",
                scale=alt.Scale(domain=domain_names, range=range_colors),
                legend=alt.Legend(orient="bottom", direction="horizontal", title=None, columns=3),
            ),
            strokeDash=alt.condition(
                alt.datum["ชุดข้อมูล"] == base_label,
                alt.value([5, 5]),
                alt.value([0]),
            ),
        )
    )

    dot_series_names = [actual_label, overlay_label] if has_overlay_pts else [actual_label]
    actual_dots = (
        alt.Chart(lines_long[lines_long["ชุดข้อมูล"].isin(dot_series_names)])
        .mark_circle(size=50)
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

    hover_dict = {
        "minute_idx": t_all,
        "วันที่": chart_df["วันที่"],
        "เวลา": chart_df["เวลา"],
        "actual_txt": [f"{fmt_str.format(v)} ม." if pd.notna(v) else "-" for v in chart_df[actual_label]],
        "forecast_txt": [f"{fmt_str.format(v)} ม." if pd.notna(v) else "-" for v in chart_df[fc_label]],
        "base_txt": [f"{fmt_str.format(v)} ม." for v in chart_df[base_label]],
    }
    tooltip_items = [
        alt.Tooltip("วันที่:N", title="วันที่"),
        alt.Tooltip("เวลา:N", title="เวลา"),
        alt.Tooltip("actual_txt:N", title="ระดับน้ำจริง (1–180)"),
        alt.Tooltip("forecast_txt:N", title="ระดับน้ำพยากรณ์"),
    ]
    if has_overlay_pts:
        overlay_txts = []
        err_txts = []
        for ov_v, fc_v in zip(chart_df[overlay_label], chart_df[fc_label]):
            if pd.notna(ov_v):
                overlay_txts.append(f"{fmt_str.format(ov_v)} ม.")
                if pd.notna(fc_v):
                    err_txts.append(f"{(fc_v - ov_v) * 100.0:+.1f} ซม.")
                else:
                    err_txts.append("-")
            else:
                overlay_txts.append("-")
                err_txts.append("-")
        hover_dict["overlay_txt"] = overlay_txts
        hover_dict["err_txt"] = err_txts
        tooltip_items.append(alt.Tooltip("overlay_txt:N", title="ระดับน้ำจริงตรวจซ้อน"))
        tooltip_items.append(alt.Tooltip("err_txt:N", title="คลาดเคลื่อน (พยากรณ์-จริง)"))

    tooltip_items.append(alt.Tooltip("base_txt:N", title="เส้นฐานฮาร์มอนิก"))
    hover_df = pd.DataFrame(hover_dict)

    hover_rule = add_sel(
        alt.Chart(hover_df)
        .mark_rule(color="#444444", strokeDash=[3, 3])
        .encode(
            x="minute_idx:Q",
            opacity=alt.condition(hover, alt.value(0.85), alt.value(0)),
            tooltip=tooltip_items,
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
            "วันที่": [dates_301[-1]],
            "เวลา": [peak_time_display],
            "peak_txt": [f"{fmt_str.format(predicted_peak)} ม."],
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

    final_chart = alt.layer(
        bg1, bg2, main_lines, actual_dots, thresh_rules, hover_rule, hover_points, peak_point
    ).properties(
        height=450,
        title=chart_title,
    )
    st.altair_chart(final_chart, use_container_width=True)


def render_data_table_and_download(
    dates_301,
    times_301,
    actual_map,
    forecast_map,
    warn_level,
    crit_level,
    decimals,
    csv_filename,
    full_actual_map=None,
    show_actual_overlay=False,
):
    fmt_v = f"{{:.{decimals}f}}"
    actual_1_180 = {int(m): float(v) for m, v in actual_map.items() if 1 <= int(m) <= 180}
    overlay_1_300 = (
        {int(m): float(v) for m, v in full_actual_map.items() if 1 <= int(m) <= 300}
        if (show_actual_overlay and full_actual_map)
        else {}
    )

    rows_tbl, eval_lvls = [], []
    for m in range(301):
        act_v = actual_1_180.get(m, np.nan)
        fc_v = forecast_map.get(m, np.nan)
        eval_v = fc_v if not np.isnan(fc_v) else act_v
        eval_lvls.append(eval_v)

        if not np.isnan(eval_v) and eval_v >= crit_level - 1e-9:
            st_txt = "เกณฑ์วิกฤต"
        elif not np.isnan(eval_v) and eval_v >= warn_level - 1e-9:
            st_txt = "เกณฑ์เฝ้าระวัง"
        else:
            st_txt = "ปกติ"

        row_item = {
            "วันที่ (Date)": dates_301[m],
            "เวลา (Time)": times_301[m],
            "ระดับน้ำจริง (Actual 1–180, ม.)": fmt_v.format(act_v) if not np.isnan(act_v) else "",
            "ระดับน้ำพยากรณ์ (Forecast, ม.)": fmt_v.format(fc_v) if not np.isnan(fc_v) else "",
        }
        if show_actual_overlay:
            ov_v = overlay_1_300.get(m, np.nan)
            row_item["ระดับน้ำจริงตรวจซ้อน (1–300, ม.)"] = fmt_v.format(ov_v) if not np.isnan(ov_v) else ""
            row_item["ส่วนต่างพยากรณ์ - จริง (ซม.)"] = (
                f"{(fc_v - ov_v) * 100.0:+.1f}" if (not np.isnan(ov_v) and not np.isnan(fc_v)) else ""
            )
        row_item["สถานะระดับน้ำ"] = st_txt
        rows_tbl.append(row_item)

    df_tbl = pd.DataFrame(rows_tbl)

    def style_rows(row):
        lvl = eval_lvls[row.name]
        if not np.isnan(lvl) and lvl >= crit_level - 1e-9:
            return ["background-color: #FADBD8; color: #78281F; font-weight: 500;"] * len(row)
        elif not np.isnan(lvl) and lvl >= warn_level - 1e-9:
            return ["background-color: #FCF3CF; color: #7D6608; font-weight: 500;"] * len(row)
        return [""] * len(row)

    st.dataframe(df_tbl.style.apply(style_rows, axis=1), use_container_width=True, height=360)

    csv_bytes = df_tbl.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ ดาวน์โหลดตารางพยากรณ์ระดับน้ำ (.csv)",
        data=csv_bytes,
        file_name=csv_filename,
        mime="text/csv",
    )


def render_bangplasoi_dashboard_body(pub_data, is_staff=False):
    """แสดงผล Dashboard (แถบสถานะ การ์ดสรุป แจ้งเตือน กราฟ และตาราง) ของสถานีบางปลาสร้อย"""
    decimals = pub_data.get("decimals", 3)
    warn_level = float(pub_data["warn_level"])
    crit_level = float(pub_data["crit_level"])
    predicted_peak = float(pub_data["predicted_peak"])
    time_peak_display = pub_data["time_peak_display"]
    thai_d_lbl = pub_data.get("thai_date_label") or format_thai_date(pub_data.get("date_label", ""))

    col_cap, col_btn = st.columns([5, 1])
    with col_cap:
        st.caption(
            f"🟢 **รายงานพยากรณ์ประจำวันที่ {thai_d_lbl} ({pub_data.get('date_label', '-')})** | "
            f"อัปเดตเมื่อ: {pub_data.get('published_at', '-')}"
        )
    with col_btn:
        if st.button("🔄 รีเฟรชข้อมูลล่าสุด", key="btn_refresh_bangplasoi", use_container_width=True):
            fetch_bangplasoi_api_raw_df.clear()
            st.rerun()

    if pub_data.get("api_error_msg"):
        st.warning(f"⚠️ แจ้งเตือนการเชื่อมต่อ API: {pub_data['api_error_msg']} (ระบบกำลังใช้ข้อมูลสำรองหรือเส้นฐานประจำวัน)")

    if not pub_data.get("has_live_data", True):
        api_configured = pub_data.get("api_configured", True)
        cycle_win = pub_data.get("cycle_window_str", "-")
        latest_dt_s = pub_data.get("latest_sensor_dt_str")
        if not api_configured:
            st.info(
                f"ℹ️ **ยังไม่ได้ตั้งค่าลิงก์ API ของสถานีนี้** — ระบบกำลังแสดงผลพยากรณ์ฐานประจำวันปัจจุบัน ({thai_d_lbl}) "
                f"จาก `tide_table.csv` ร่วมกับเส้นฐานฮาร์มอนิก (เจ้าหน้าที่สามารถตั้งค่า API URL หรืออัปโหลดไฟล์ CSV ได้ที่เมนู **🔐 สำหรับเจ้าหน้าที่** ด้านซ้าย)"
            )
        else:
            extra_note = (
                f" | ข้อมูลล่าสุดที่มีใน API คือเวลา **{latest_dt_s}**"
                if latest_dt_s
                else ""
            )
            st.info(
                f"ℹ️ **กำลังแสดงผลพยากรณ์ฐานประจำวันปัจจุบัน ({thai_d_lbl})** โดยใช้รอบเวลาจุดสูงสุดจาก `tide_table.csv` "
                f"ร่วมกับเส้นฐานฮาร์มอนิก เนื่องจากไม่พบข้อมูลตรวจวัดสดในช่วงนาทีที่ 1–180 ของรอบปัจจุบัน (**{cycle_win}**){extra_note}"
            )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(pub_data["m1_label"], pub_data["m1_val"], pub_data["m1_sub"])
    c2.metric(pub_data["m2_label"], pub_data["m2_val"], pub_data["m2_sub"])
    c3.metric(pub_data["m3_label"], pub_data["m3_val"], pub_data["m3_sub"])
    c4.metric(pub_data["m4_label"], pub_data["m4_val"], pub_data["m4_sub"])

    alert_type = pub_data.get("alert_type", "normal")
    alert_msg = pub_data.get("alert_msg", "")
    if alert_type == "critical":
        st.error(alert_msg)
    elif alert_type == "warning":
        st.warning(alert_msg)
    else:
        st.success(alert_msg)

    actual_map = {int(k): float(v) for k, v in pub_data.get("actual_map", {}).items() if 1 <= int(k) <= 180}
    full_actual_map = {
        int(k): float(v)
        for k, v in pub_data.get("full_actual_map", pub_data.get("actual_map", {})).items()
        if 1 <= int(k) <= 300
    }
    forecast_map = {int(k): float(v) for k, v in pub_data["forecast_map"].items()}
    harmonic_vals = np.array(pub_data["harmonic_vals"], dtype=float)
    dates_301 = pub_data["dates_301"]
    times_301 = pub_data["times_301"]
    short_times_301 = pub_data["short_times_301"]

    # ปุ่ม Toggle เฉพาะโหมดเจ้าหน้าที่สำหรับเปิดซ้อนเส้นระดับน้ำจริงเพื่อตรวจสอบความแม่นยำ
    show_actual_overlay = False
    if is_staff:
        toggle_widget = getattr(st, "toggle", st.checkbox)
        show_actual_overlay = bool(
            toggle_widget(
                "🔍 เปิดซ้อนเส้นระดับน้ำจริงตลอดช่วง (นาที 1–300) เพื่อตรวจความแม่นยำ (เฉพาะเจ้าหน้าที่)",
                value=False,
                key="staff_toggle_actual_overlay",
                help="แสดงเส้นระดับน้ำตรวจวัดจริงช่วงนาทีที่ 181–300 ซ้อนทับบนกราฟพยากรณ์ โดยไม่เปลี่ยนแปลงค่าพยากรณ์ที่คำนวณไว้จากช่วงนาที 1–180",
            )
        )
        if show_actual_overlay:
            post_180_pts = {m: v for m, v in full_actual_map.items() if m > 180}
            if post_180_pts:
                obs_max_val = max(full_actual_map.values())
                obs_max_min = max(full_actual_map, key=full_actual_map.get)
                obs_max_time = times_301[obs_max_min] if 0 <= obs_max_min < len(times_301) else "-"
                overlap_errs = [
                    (forecast_map[m] - v) * 100.0
                    for m, v in post_180_pts.items()
                    if m in forecast_map
                ]
                mae_cm = float(np.mean(np.abs(overlap_errs))) if overlap_errs else 0.0
                st.info(
                    f"📊 **ผลตรวจสอบความแม่นยำ (ช่วงนาทีที่ 181–300 จำนวน {len(post_180_pts)} จุด):** "
                    f"ระดับน้ำจริงสูงสุดที่ตรวจวัดได้ **{obs_max_val:.3f} ม.** (เวลา {obs_max_time} น.) "
                    f"เทียบกับค่าพยากรณ์สูงสุด **{predicted_peak:.3f} ม.** (ส่วนต่าง **{(predicted_peak - obs_max_val) * 100.0:+.1f} ซม.** | "
                    f"ค่าคลาดเคลื่อนเฉลี่ย MAE ช่วงท้าย = **{mae_cm:.2f} ซม.**)"
                )
            else:
                st.info("ℹ️ ยังไม่มีข้อมูลระดับน้ำจริงในช่วงนาทีที่ 181–300 (ยังไม่ถึงช่วงเวลาดังกล่าว หรือยังไม่มีข้อมูลเข้าในระบบ)")

    render_forecast_chart(
        chart_title=pub_data["chart_title"],
        y_title=pub_data["y_title"],
        dates_301=dates_301,
        times_301=times_301,
        short_times_301=short_times_301,
        harmonic_vals=harmonic_vals,
        actual_map=actual_map,
        forecast_map=forecast_map,
        warn_level=warn_level,
        crit_level=crit_level,
        predicted_peak=predicted_peak,
        peak_time_display=time_peak_display,
        decimals=decimals,
        full_actual_map=full_actual_map,
        show_actual_overlay=show_actual_overlay,
    )

    st.subheader("📋 ตารางเวลาและระดับน้ำพยากรณ์รายนาที")
    render_data_table_and_download(
        dates_301=dates_301,
        times_301=times_301,
        actual_map=actual_map,
        forecast_map=forecast_map,
        warn_level=warn_level,
        crit_level=crit_level,
        decimals=decimals,
        csv_filename=f"tide_forecast_bangplasoi_{pub_data.get('date_label', 'latest')}.csv",
        full_actual_map=full_actual_map,
        show_actual_overlay=show_actual_overlay,
    )


# ==============================================================================
# 6. ส่วนควบคุมการสลับบทบาทผู้ใช้ (Public Viewer vs Staff Officer)
# ==============================================================================
if "is_staff" not in st.session_state:
    st.session_state["is_staff"] = False

STAFF_PASSWORD = get_secret_safe("STAFF_PASSWORD", "chonburi4200102")

with st.sidebar:
    st.header("👤 สถานะผู้ใช้งานระบบ")
    if not st.session_state["is_staff"]:
        st.info("🌐 **โหมดผู้ใช้ทั่วไป (ดูผลพยากรณ์อัตโนมัติ)**")
        with st.expander("🔐 สำหรับเจ้าหน้าที่ (ตั้งค่า API / อัปโหลดไฟล์ CSV)"):
            pwd_input = st.text_input("รหัสผ่านเจ้าหน้าที่", type="password", key="staff_pwd_input")
            if st.button("เข้าสู่ระบบเจ้าหน้าที่", use_container_width=True):
                if pwd_input == STAFF_PASSWORD:
                    st.session_state["is_staff"] = True
                    st.rerun()
                else:
                    st.error("รหัสผ่านไม่ถูกต้อง")
    else:
        st.success("🛡️ **โหมดเจ้าหน้าที่ (จัดการ API & อัปโหลด CSV)**")
        if st.button("🚪 ออกจากระบบ (กลับสู่หน้าผู้ใช้ทั่วไป)", use_container_width=True):
            st.session_state["is_staff"] = False
            st.rerun()
    st.divider()

is_staff = st.session_state["is_staff"]
df_tide_table = load_tide_table("tide_table.csv")

# ==============================================================================
# 7. ส่วนหัวเว็บ & การทำงานของสถานีตำบลบางปลาสร้อย
# ==============================================================================
st.title("🌊 ระบบติดตามและพยากรณ์ระดับน้ำทะเลหนุนล่วงหน้า — สถานีตำบลบางปลาสร้อย")
st.divider()

params_bps = {}
if is_staff:
    st.sidebar.header("⚙️ พารามิเตอร์ตำบลบางปลาสร้อย")
    params_bps["H0_base"] = st.sidebar.number_input("ค่าฐาน H₀ บางปลาสร้อย (ม.)", value=0.92, step=0.01, format="%.2f")
    params_bps["A_base"] = st.sidebar.number_input("แอมพลิจูดฐาน A บางปลาสร้อย (ม.)", value=0.84, step=0.01, format="%.2f")
    params_bps["warn_level"] = st.sidebar.number_input("เกณฑ์เฝ้าระวัง (Warning, ม.)", value=1.86, step=0.05, format="%.2f")
    params_bps["crit_level"] = st.sidebar.number_input("เกณฑ์วิกฤต (Critical, ม.)", value=1.97, step=0.05, format="%.2f")

# 1) ดึงข้อมูลสดจาก API ตำบลบางปลาสร้อยอัตโนมัติเป็นค่าหลัก
pub_bps = auto_refresh_bangplasoi_from_api(df_tide_table, params_override=params_bps)

# 2) เครื่องมือสำหรับเจ้าหน้าที่: ตั้งค่า API URL และฟังก์ชันเสริมอัปโหลดไฟล์ CSV เอง
if is_staff:
    with st.container(border=True):
        st.markdown("#### 🛠️ เครื่องมือเจ้าหน้าที่ — สถานีตำบลบางปลาสร้อย")
        bps_mode = st.radio(
            "เลือกแหล่งข้อมูลที่ใช้คำนวณและแสดงผล:",
            [
                "🌐 ดึงข้อมูลระดับน้ำอัตโนมัติจาก API สถานีโดยตรง (ค่าเริ่มต้น)",
                "📂 ฟังก์ชันเสริม: อัปโหลดไฟล์ระดับน้ำ CSV / Excel ด้วยตนเอง",
            ],
            horizontal=True,
            key="bps_data_mode",
        )

        cur_bps_url, cur_bps_tok = load_bangplasoi_api_config()
        with st.expander(
            "🔗 ตั้งค่าลิงก์ API สถานีตำบลบางปลาสร้อย (JSON / CSV Export URL)",
            expanded=(not bool(cur_bps_url)),
        ):
            new_bps_url = st.text_input(
                "API Endpoint URL สถานีตำบลบางปลาสร้อย",
                value=cur_bps_url,
                placeholder="เช่น http://119.59.118.223/api/water-level/ หรือลิงก์ CSV / Google Sheets",
                key="input_bps_api_url",
            )
            new_bps_tok = st.text_input(
                "API Token / Bearer Key (ถ้ามี)",
                value=cur_bps_tok,
                type="password",
                key="input_bps_api_tok",
            )
            if st.button("💾 บันทึกลิงก์ API และดึงข้อมูลสดทันที", key="save_bps_api_btn", use_container_width=True):
                save_bangplasoi_api_config(new_bps_url, new_bps_tok)
                fetch_bangplasoi_api_raw_df.clear()
                st.rerun()

        if bps_mode.startswith("📂"):
            uploaded_bps = st.file_uploader(
                "อัปโหลดไฟล์ระดับน้ำสถานีตำบลบางปลาสร้อย (.csv / .xlsx)",
                type=["csv", "xlsx", "xls"],
                key="staff_uploader_bps",
            )
            if uploaded_bps is not None:
                raw_up_df = load_uploaded_file(uploaded_bps).dropna(how="all").copy()
                parsed_up = extract_sensor_timeseries_df(raw_up_df, default_unit="cm")
                avail_d = (
                    sorted(parsed_up["dt"].dt.strftime("%Y-%m-%d").unique().tolist())
                    if parsed_up is not None and not parsed_up.empty
                    else []
                )
                today_th = now_thailand().strftime("%Y-%m-%d")
                date_choices = [f"วันปัจจุบัน ({today_th})"] + avail_d
                sel_choice = st.selectbox("เลือกวันที่พยากรณ์จากไฟล์", date_choices, index=0, key="bps_csv_date_sel")
                sel_d = today_th if sel_choice.startswith("วันปัจจุบัน") else sel_choice

                new_payload, err_msg = build_bangplasoi_forecast_payload(
                    raw_df=raw_up_df,
                    df_tide_table=df_tide_table,
                    selected_date=sel_d,
                    H0_base=params_bps.get("H0_base", 0.92),
                    A_base=params_bps.get("A_base", 0.84),
                    warn_level=params_bps.get("warn_level", 1.86),
                    crit_level=params_bps.get("crit_level", 1.97),
                    source_desc=f"อัปโหลดไฟล์ CSV โดยเจ้าหน้าที่ ({uploaded_bps.name})",
                    force_current_day=(sel_d == today_th),
                    api_configured=True,
                )
                if err_msg:
                    st.error(err_msg)
                elif new_payload is not None:
                    pub_bps = new_payload
                    if st.button(
                        "📤 เผยแพร่ผลจากไฟล์อัปโหลดนี้ขึ้นหน้าเว็บสาธารณะ",
                        type="primary",
                        key="pub_bps_csv_btn",
                        use_container_width=True,
                    ):
                        ok, msg = save_published_forecast(pub_bps, force_github=True)
                        st.success(msg) if ok else st.warning(msg)
            else:
                st.info("👆 กรุณาเลือกไฟล์ `.csv` หรือ `.xlsx` ของสถานีตำบลบางปลาสร้อยด้านบน (ระหว่างรอไฟล์ ระบบแสดงผลจาก API อัตโนมัติอยู่ด้านล่าง)")

if not pub_bps:
    st.warning("⏳ ไม่พบข้อมูลสำหรับ **สถานีตำบลบางปลาสร้อย**")
    st.stop()

render_bangplasoi_dashboard_body(pub_bps, is_staff=is_staff)
