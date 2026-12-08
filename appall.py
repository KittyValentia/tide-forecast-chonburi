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
    wl_
