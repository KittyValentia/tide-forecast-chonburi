import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# รองรับความเข้ากันได้ระหว่าง Pandas 2.x กับ Altair 4.x
if not hasattr(pd.Series, "iteritems"):
    pd.Series.iteritems = pd.Series.items

import altair as alt
import streamlit as st

st.set_page_config(
    page_title="ระบบพยากรณ์ระดับน้ำทะเลหนุน (เกาะสีชัง & ต.บางปลาสร้อย)",
    page_icon="🌊",
    layout="wide",
)

PUBLISH_FILE = "published_forecast.json"

# ==============================================================================
# 1. ระบบจัดการสิทธิ์ผู้ใช้ & บันทึก/ดึงผลพยากรณ์กลาง (Local + GitHub Sync)
# ==============================================================================
def get_secret_safe(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def load_all_published_forecasts():
    if os.path.exists(PUBLISH_FILE):
        try:
            with open(PUBLISH_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_published_forecast(station_key, payload_dict):
    """บันทึกผลพยากรณ์ล่าสุดลงไฟล์กลาง และซิงก์ขึ้น GitHub อัตโนมัติ"""
    all_data = load_all_published_forecasts()
    all_data[station_key] = payload_dict
    json_str = json.dumps(all_data, ensure_ascii=False, indent=2)

    with open(PUBLISH_FILE, "w", encoding="utf-8") as f:
        f.write(json_str)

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
            "message": f"Publish latest forecast for {station_key}",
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
                    return True, "✅ เผยแพร่ผลพยากรณ์และซิงก์ขึ้น GitHub เรียบร้อยแล้ว (ผู้ใช้ทั่วไปเห็นข้อมูลใหม่ทันที)"
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            return False, f"บันทึกในเซิร์ฟเวอร์สำเร็จ แต่ซิงก์ GitHub ไม่สำเร็จ: HTTP {e.code} ({gh_repo} @ {gh_branch}) -> {detail}"
        except Exception as e:
            return False, f"บันทึกในเซิร์ฟเวอร์สำเร็จ แต่ซิงก์ GitHub ไม่สำเร็จ: {e}"

    return True, "✅ เผยแพร่ผลพยากรณ์ขึ้นหน้าเว็บสาธารณะเรียบร้อยแล้ว"


# ==============================================================================
# 2. สมการฮาร์มอนิก & อัลกอริทึมเฉพาะสถานี
# ==============================================================================
def harmonic_peak_locked(t, H0, A, T_half=360.0):
    return H0 + A * np.cos(np.pi * (t - 300.0) / T_half)


def harmonic_anchored(t, t_anchor, h_anchor, A_base, T_half=360.0):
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
# 3. ฟังก์ชันจัดการวัน-เวลา และอ่านไฟล์ข้อมูล
# ==============================================================================
def load_tide_table(filepath="tide_table.csv"):
    if not os.path.exists(filepath):
        return pd.DataFrame(
            {
                "date": ["2026-11-26", "2026-11-27", "2026-11-27"],
                "date_norm": ["2026-11-26", "2026-11-27", "2026-11-27"],
                "peak_round": [1, 1, 2],
                "peak_time": ["07:39", "08:11", "19:45"],
                "peak_time_clean": ["07:39", "08:11", "19:45"],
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
        parsed_dates = pd.to_datetime(df_t["date"], errors="coerce")
        df_t["date_norm"] = np.where(
            parsed_dates.notna(),
            parsed_dates.dt.strftime("%Y-%m-%d"),
            df_t["date"].astype(str).str.strip(),
        )
    else:
        df_t["date_norm"] = ""
    if "peak_round" not in df_t.columns and (df_t["date_norm"] != "").any():
        df_t["peak_round"] = df_t.groupby("date_norm").cumcount() + 1
    df_t["peak_time_clean"] = df_t["peak_time"].astype(str).str.strip()
    return df_t


def extract_date_from_text(text):
    if not text or str(text).strip().lower() == "nan":
        return None
    m_iso = re.search(r"(\d{4}-\d{2}-\d{2})", str(text))
    if m_iso:
        return m_iso.group(1)
    m_dmy = re.search(r"(\d{1,2})[\s_-]+([A-Za-z]{3,9})[\s_-]+(\d{4})", str(text))
    if m_dmy:
        day, mon_str, year = m_dmy.groups()
        for fmt in ("%d %b %Y", "%d %B %Y"):
            try:
                return datetime.strptime(f"{int(day)} {mon_str.title()} {year}", fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
    return None


def parse_thai_or_iso_datetime(val):
    s = str(val).strip()
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m:
        day, month, year, hour, minute, sec = m.groups()
        year_int = int(year)
        if year_int > 2400:
            year_int -= 543
        sec_int = int(sec) if sec is not None else 0
        return datetime(year_int, int(month), int(day), int(hour), int(minute), sec_int)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def format_thai_time(time_str):
    t_clean = str(time_str).strip()
    return t_clean if t_clean.endswith("น.") else f"{t_clean} น."


def to_hhmm(time_str):
    t_clean = str(time_str).strip().replace("น.", "").strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t_clean, fmt).strftime("%H:%M")
        except ValueError:
            continue
    return t_clean


def parse_time_dt(time_str):
    t_clean = str(time_str).strip().replace("น.", "").strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t_clean, fmt), fmt
        except ValueError:
            continue
    return None, "%H:%M"


def compute_elapsed_minutes_from_time_col(series):
    dts, day_offset, prev_dt = [], 0, None
    for val in series:
        dt_parsed, _ = parse_time_dt(val)
        if dt_parsed is None:
            dts.append(None)
            continue
        cur_dt = dt_parsed + timedelta(days=day_offset)
        if prev_dt is not None and (cur_dt - prev_dt).total_seconds() < -12 * 3600:
            day_offset += 1
            cur_dt = dt_parsed + timedelta(days=day_offset)
        prev_dt = cur_dt
        dts.append(cur_dt)
    valid_dts = [d for d in dts if d is not None]
    if len(valid_dts) < 2:
        return None
    base_dt = valid_dts[0]
    return pd.Series(
        [int(round((d - base_dt).total_seconds() / 60.0)) if d is not None else np.nan for d in dts],
        index=series.index,
    )


def build_timeline_strings(df, time_col, peak_time_raw):
    time_map = {}
    if time_col and time_col in df.columns and df[time_col].notna().any():
        for _, row in df.iterrows():
            if pd.isna(row["minute_idx"]):
                continue
            m_idx = int(row["minute_idx"])
            t_val = str(row[time_col]).strip()
            if 0 <= m_idx <= 300 and t_val and t_val.lower() != "nan":
                time_map[m_idx] = t_val

    if len(time_map) >= 1:
        first_m = min(time_map.keys())
        base_dt, fmt_detected = parse_time_dt(time_map[first_m])
        if base_dt is not None:
            full_times = [
                time_map[m] if m in time_map else (base_dt + timedelta(minutes=(m - first_m))).strftime(fmt_detected)
                for m in range(301)
            ]
            return full_times, [to_hhmm(t) for t in full_times]

    base_peak_dt, fmt_detected = parse_time_dt(peak_time_raw)
    if base_peak_dt is None:
        base_peak_dt = datetime.strptime("08:00", "%H:%M")
        fmt_detected = "%H:%M"
    full_times = [(base_peak_dt - timedelta(minutes=(300 - m))).strftime(fmt_detected) for m in range(301)]
    return full_times, [to_hhmm(t) for t in full_times]


def build_date_strings_301(full_times_301, detected_date, date_label):
    base_str = detected_date or date_label
    base_dt = None
    if base_str and str(base_str).strip().lower() != "nan":
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y"):
            try:
                base_dt = datetime.strptime(str(base_str).strip(), fmt)
                break
            except ValueError:
                continue
    if base_dt is None:
        fallback = str(base_str).strip() if (base_str and str(base_str).strip().lower() != "nan") else "ไม่ระบุวันที่"
        return [fallback] * len(full_times_301)

    date_list, day_offset, prev_minutes = [], 0, None
    for t_str in full_times_301:
        t_clean = str(t_str).strip().replace("น.", "").strip()
        cur_minutes = None
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                dt_t = datetime.strptime(t_clean, fmt)
                cur_minutes = dt_t.hour * 60 + dt_t.minute
                break
            except ValueError:
                continue
        if cur_minutes is not None and prev_minutes is not None and cur_minutes < prev_minutes - 720:
            day_offset += 1
        if cur_minutes is not None:
            prev_minutes = cur_minutes
        date_list.append((base_dt + timedelta(days=day_offset)).strftime("%Y-%m-%d"))
    return date_list


def normalize_header_if_needed(df):
    cols_joined = " ".join(str(c) for c in df.columns)
    if any(k in cols_joined for k in ("ระดับน้ำจริง", "Actual", "ระดับน้ำตรวจวัด", "วัน-เวลา")):
        return df
    for r_idx in range(min(10, len(df))):
        row_vals = [str(v).strip() for v in df.iloc[r_idx].tolist()]
        row_joined = " ".join(row_vals)
        if any(k in row_joined for k in ("ระดับน้ำจริง", "Actual", "ระดับน้ำตรวจวัด", "วัน-เวลา")):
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


def load_uploaded_file(uploaded_file):
    file_name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if file_name.endswith(".csv"):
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


# ==============================================================================
# 4. ฟังก์ชันวาดกราฟ Altair ร่วมกัน (แสดงผลเหมือนกันทั้ง 2 กลุ่มผู้ใช้)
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
    decimals=2,
):
    t_all = np.arange(0, 301, 1)
    fmt_str = f"{{:.{decimals}f}}"

    actual_label = "ระดับน้ำตรวจวัดจริง (Actual)"
    fc_label = f"เส้นพยากรณ์ระดับน้ำ (Peak {fmt_str.format(predicted_peak)} ม.)"
    base_label = "เส้นฐานโค้งฮาร์มอนิก (Harmonic Base)"
    warn_label = f"เกณฑ์เฝ้าระวัง ({warn_level:.2f} ม.)"
    crit_label = f"เกณฑ์วิกฤต ({crit_level:.2f} ม.)"

    chart_df = pd.DataFrame(
        {
            "minute_idx": t_all,
            "วันที่": [dates_301[m] for m in t_all],
            "เวลา": [format_thai_time(times_301[m]) for m in t_all],
            base_label: harmonic_vals,
            actual_label: [actual_map.get(int(m), np.nan) for m in t_all],
            fc_label: [forecast_map.get(int(m), np.nan) for m in t_all],
        }
    )

    series_cols = [base_label, actual_label, fc_label]
    domain_names = series_cols + [warn_label, crit_label]
    range_colors = ["royalblue", "#1f77b4", "#d62728", "#E6B800", "darkorange"]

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

    actual_dots = (
        alt.Chart(lines_long[lines_long["ชุดข้อมูล"] == actual_label])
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

    hover_df = pd.DataFrame(
        {
            "minute_idx": t_all,
            "วันที่": chart_df["วันที่"],
            "เวลา": chart_df["เวลา"],
            "actual_txt": [f"{fmt_str.format(v)} ม." if pd.notna(v) else "-" for v in chart_df[actual_label]],
            "forecast_txt": [f"{fmt_str.format(v)} ม." if pd.notna(v) else "-" for v in chart_df[fc_label]],
            "base_txt": [f"{fmt_str.format(v)} ม." for v in chart_df[base_label]],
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
                alt.Tooltip("actual_txt:N", title="ระดับน้ำจริง"),
                alt.Tooltip("forecast_txt:N", title="ระดับน้ำพยากรณ์"),
                alt.Tooltip("base_txt:N", title="เส้นฐานฮาร์มอนิก"),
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
            "วันที่": [dates_301[-1]],
            "เวลา": [time_peak_display],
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

    final_chart = (bg1 + bg2 + main_lines + actual_dots + thresh_rules + hover_rule + hover_points + peak_point).properties(
        height=450,
        title=chart_title,
    )
    st.altair_chart(final_chart, use_container_width=True)


def render_data_table_and_download(dates_301, times_301, actual_map, forecast_map, warn_level, crit_level, decimals, csv_filename):
    fmt_v = f"{{:.{decimals}f}}"
    rows_tbl, eval_lvls = [], []
    for m in range(301):
        act_v = actual_map.get(m, np.nan)
        fc_v = forecast_map.get(m, np.nan)
        eval_v = fc_v if not np.isnan(fc_v) else act_v
        eval_lvls.append(eval_v)

        if not np.isnan(eval_v) and eval_v >= crit_level - 1e-9:
            st_txt = "เกณฑ์วิกฤต"
        elif not np.isnan(eval_v) and eval_v >= warn_level - 1e-9:
            st_txt = "เกณฑ์เฝ้าระวัง"
        else:
            st_txt = "ปกติ"

        rows_tbl.append(
            {
                "วันที่ (Date)": dates_301[m],
                "เวลา (Time)": times_301[m],
                "ระดับน้ำจริง (Actual, ม.)": fmt_v.format(act_v) if not np.isnan(act_v) else "",
                "ระดับน้ำพยากรณ์ (Forecast, ม.)": fmt_v.format(fc_v) if not np.isnan(fc_v) else "",
                "สถานะระดับน้ำ": st_txt,
            }
        )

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


# ==============================================================================
# 5. ส่วนควบคุมการสลับบทบาทผู้ใช้ (Public Viewer vs Staff Officer)
# ==============================================================================
if "is_staff" not in st.session_state:
    st.session_state["is_staff"] = False

STAFF_PASSWORD = get_secret_safe("STAFF_PASSWORD", "chonburi4200102")

with st.sidebar:
    st.header("👤 สถานะผู้ใช้งานระบบ")
    if not st.session_state["is_staff"]:
        st.info("🌐 **โหมดผู้ใช้ทั่วไป (ดูผลพยากรณ์)**")
        with st.expander("🔐 สำหรับเจ้าหน้าที่ (เข้าสู่ระบบอัปโหลดข้อมูล)"):
            pwd_input = st.text_input("รหัสผ่านเจ้าหน้าที่", type="password", key="staff_pwd_input")
            if st.button("เข้าสู่ระบบเจ้าหน้าที่", use_container_width=True):
                if pwd_input == STAFF_PASSWORD:
                    st.session_state["is_staff"] = True
                    st.rerun()
                else:
                    st.error("รหัสผ่านไม่ถูกต้อง")
    else:
        st.success("🛡️ **โหมดเจ้าหน้าที่ (อัปโหลด & เผยแพร่ข้อมูล)**")
        if st.button("🚪 ออกจากระบบ (กลับสู่หน้าผู้ใช้ทั่วไป)", use_container_width=True):
            st.session_state["is_staff"] = False
            st.rerun()
    st.divider()

is_staff = st.session_state["is_staff"]
df_tide_table = load_tide_table("tide_table.csv")

# ==============================================================================
# 6. ส่วนหัวเว็บ & เลือกสถานีตรวจวัด
# ==============================================================================
st.title("🌊 ระบบติดตามและพยากรณ์ระดับน้ำทะเลหนุนล่วงหน้า")

station_choice = st.radio(
    "📍 เลือกสถานีตรวจวัด:",
    [
        "🏝️ สถานีเกาะสีชัง (Ko Si Chang)",
        "🌊 สถานีตำบลบางปลาสร้อย (Bang Pla Soi)",
    ],
    horizontal=True,
)
station_key = "kosichang" if "เกาะสีชัง" in station_choice else "bangplasoi"
st.divider()

# ==============================================================================
# โหมดที่ 1: ผู้ใช้ทั่วไป (PUBLIC VIEWER — ดูผลการพยากรณ์เท่านั้น)
# ==============================================================================
if not is_staff:
    published_all = load_all_published_forecasts()
    pub = published_all.get(station_key)

    if not pub:
        st.warning(
            f"⏳ ขณะนี้ยังไม่มีข้อมูลพยากรณ์ที่เผยแพร่สำหรับ **{station_choice}** "
            "(กรุณารอเจ้าหน้าที่อัปเดตข้อมูลล่าสุด)"
        )
        st.stop()

    decimals = pub.get("decimals", 2)
    warn_level = float(pub["warn_level"])
    crit_level = float(pub["crit_level"])
    predicted_peak = float(pub["predicted_peak"])
    time_peak_display = pub["time_peak_display"]

    st.caption(
        f"🕒 **อัปเดตข้อมูลล่าสุดโดยเจ้าหน้าที่เมื่อ:** {pub.get('published_at', '-')} | "
        f"**รอบวันที่:** {pub.get('date_label', '-')}"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(pub["m1_label"], pub["m1_val"], pub["m1_sub"])
    c2.metric(pub["m2_label"], pub["m2_val"], pub["m2_sub"])
    c3.metric(pub["m3_label"], pub["m3_val"], pub["m3_sub"])
    c4.metric(pub["m4_label"], pub["m4_val"], pub["m4_sub"])

    alert_type = pub.get("alert_type", "normal")
    alert_msg = pub.get("alert_msg", "")
    if alert_type == "critical":
        st.error(alert_msg)
    elif alert_type == "warning":
        st.warning(alert_msg)
    else:
        st.success(alert_msg)

    actual_map = {int(k): float(v) for k, v in pub["actual_map"].items()}
    forecast_map = {int(k): float(v) for k, v in pub["forecast_map"].items()}
    harmonic_vals = np.array(pub["harmonic_vals"], dtype=float)
    dates_301 = pub["dates_301"]
    times_301 = pub["times_301"]
    short_times_301 = pub["short_times_301"]

    render_forecast_chart(
        chart_title=pub["chart_title"],
        y_title=pub["y_title"],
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
        csv_filename=f"tide_forecast_{station_key}_{pub.get('date_label', 'latest')}.csv",
    )

# ==============================================================================
# โหมดที่ 2: เจ้าหน้าที่ (STAFF MODE — อัปโหลดไฟล์ คำนวณ และกดเผยแพร่)
# ==============================================================================
else:
    if station_key == "kosichang":
        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "📂 [เจ้าหน้าที่] อัปโหลดไฟล์ข้อมูลระดับน้ำจริงสถานีเกาะสีชัง (.csv / .xlsx)",
                type=["csv", "xlsx", "xls"],
                key="staff_uploader_ksc",
            )

        if uploaded_file is not None:
            df_raw = load_uploaded_file(uploaded_file).dropna(how="all").copy()
            actual_col = find_matching_column(df_raw.columns, "ระดับน้ำจริง (Actual, m MSL)", ["ระดับน้ำจริง", "actual"])
            no_col = find_matching_column(df_raw.columns, "ลำดับ (No.)", ["ลำดับ", "no."])
            time_col = find_matching_column(df_raw.columns, "เวลา (Time)", ["เวลา", "time"])
            date_col = find_matching_column(df_raw.columns, "วันที่ (Date)", ["วันที่", "date"])

            if actual_col is None:
                st.error("ไม่พบคอลัมน์ระดับน้ำจริงในไฟล์ที่อัปโหลด")
                st.stop()

            df_raw["actual_num"] = pd.to_numeric(df_raw[actual_col], errors="coerce")
            time_elapsed = (
                compute_elapsed_minutes_from_time_col(df_raw[time_col])
                if time_col and df_raw[time_col].notna().any()
                else None
            )
            if no_col:
                df_raw["minute_idx"] = pd.to_numeric(df_raw[no_col], errors="coerce")
                if time_elapsed is not None and df_raw["minute_idx"].notna().sum() >= 2:
                    if df_raw["minute_idx"].dropna().diff().median() == 1 and time_elapsed.dropna().diff().median() == 5:
                        df_raw["minute_idx"] = time_elapsed
            elif time_elapsed is not None:
                df_raw["minute_idx"] = time_elapsed
            else:
                df_raw["minute_idx"] = np.arange(len(df_raw)) * (5 if len(df_raw) <= 37 else 1)

            df_raw = df_raw[df_raw["minute_idx"].notna()].copy()
            df_raw["minute_idx"] = df_raw["minute_idx"].astype(int)

            date_label = (
                str(df_raw[date_col].dropna().iloc[0]).strip()
                if date_col and df_raw[date_col].notna().any()
                else ""
            )
            detected_date = extract_date_from_text(date_label) or extract_date_from_text(uploaded_file.name)

            st.sidebar.header("⚙️ พารามิเตอร์เกาะสีชัง")
            table_options = [
                f"{r['date_norm']} | รอบที่ {r['peak_round']} | peak_time: {r['peak_time_clean']}"
                for _, r in df_tide_table.iterrows()
            ]
            default_idx = 0
            if detected_date and (df_tide_table["date_norm"] == detected_date).any():
                default_idx = int(df_tide_table.index[df_tide_table["date_norm"] == detected_date][0])
            chosen_opt = st.sidebar.selectbox("ตารางเวลาจุดสูงสุด (tide_table.csv)", table_options, index=default_idx)
            chosen_row = df_tide_table.iloc[table_options.index(chosen_opt)]
            peak_time_raw = chosen_row["peak_time_clean"]
            if not date_label:
                date_label = chosen_row["date_norm"]
            if not detected_date:
                detected_date = chosen_row["date_norm"]

            H0_base = st.sidebar.number_input("ระดับน้ำเฉลี่ยฐาน H₀ (ม.)", value=1.85, step=0.05, format="%.2f")
            A_base = st.sidebar.number_input("แอมพลิจูดฐาน A (ม.)", value=0.80, step=0.02, format="%.2f")
            T_half = st.sidebar.number_input("คาบเวลาน้ำขึ้น T/2 (นาที)", value=360.0, step=10.0, format="%.0f")
            warn_level = st.sidebar.number_input("เกณฑ์เฝ้าระวัง (Warning, ม.)", value=4.15, step=0.05, format="%.2f")
            crit_level = st.sidebar.number_input("เกณฑ์วิกฤต (Critical, ม.)", value=4.35, step=0.05, format="%.2f")

            obs_valid = df_raw[df_raw["actual_num"].notna() & (df_raw["minute_idx"] >= 0) & (df_raw["minute_idx"] <= 180)].copy()
            obs_valid = obs_valid.drop_duplicates(subset=["minute_idx"], keep="last").sort_values("minute_idx")
            obs_df = obs_valid[obs_valid["minute_idx"] % 5 == 0].copy()
            t_obs = obs_df["minute_idx"].values
            h_obs = obs_df["actual_num"].values

            full_times_301, short_times_301 = build_timeline_strings(df_raw, time_col, peak_time_raw)
            dates_301 = build_date_strings_301(full_times_301, detected_date, date_label)

            t_last = float(t_obs[-1])
            h_last = float(h_obs[-1])
            t_fc = np.arange(int(t_last), 301, 1)
            h_fc = np.round(harmonic_anchored(t_fc, t_last, h_last, A_base, T_half), 2)
            t_all = np.arange(0, 301, 1)
            h_curve_all = np.round(harmonic_anchored(t_all, t_last, h_last, A_base, T_half), 2)

            predicted_peak = float(h_fc[-1])
            astro_at_anchor = float(harmonic_peak_locked(t_last, H0_base, A_base, T_half))
            surge_offset = h_last - astro_at_anchor
            time_peak_display = format_thai_time(peak_time_raw)
            time_now_str = format_thai_time(full_times_301[min(int(t_last), 300)])

            breach_crit = t_fc[h_fc >= crit_level]
            breach_warn = t_fc[h_fc >= warn_level]
            if len(breach_crit) > 0:
                b_time = format_thai_time(full_times_301[min(int(breach_crit[0]), 300)])
                alert_type = "critical"
                alert_msg = f"🚨 **แจ้งเตือนระดับวิกฤต:** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** ({time_peak_display}) เริ่มแตะเกณฑ์วิกฤต ({crit_level:.2f} ม.) เวลา **{b_time}**"
            elif len(breach_warn) > 0:
                b_time = format_thai_time(full_times_301[min(int(breach_warn[0]), 300)])
                alert_type = "warning"
                alert_msg = f"⚠️ **แจ้งเตือนระดับเฝ้าระวัง:** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** ({time_peak_display}) เริ่มแตะเกณฑ์เฝ้าระวัง ({warn_level:.2f} ม.) เวลา **{b_time}**"
            else:
                alert_type = "normal"
                alert_msg = f"✅ **สถานการณ์ปกติ:** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.2f} ม.** ({time_peak_display}) ต่ำกว่าเกณฑ์เฝ้าระวัง"

            actual_map = {int(m): float(v) for m, v in zip(t_obs, h_obs)}
            forecast_map = {int(m): float(v) for m, v in zip(t_fc, h_fc)}

            payload_ksc = {
                "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "date_label": date_label,
                "decimals": 2,
                "warn_level": float(warn_level),
                "crit_level": float(crit_level),
                "predicted_peak": predicted_peak,
                "time_peak_display": time_peak_display,
                "m1_label": f"ระดับน้ำจริงล่าสุด (นาทีที่ {int(t_last)})",
                "m1_val": f"{h_last:.2f} ม.",
                "m1_sub": f"เวลา {time_now_str}",
                "m2_label": "พยากรณ์ระดับน้ำสูงสุด (นาทีที่ 300)",
                "m2_val": f"{predicted_peak:.2f} ม.",
                "m2_sub": f"เวลา {time_peak_display}",
                "m3_label": "มวลน้ำหนุนส่วนเพิ่ม (Surge Offset)",
                "m3_val": f"{surge_offset:+.2f} ม.",
                "m3_sub": f"เทียบฐานดาราศาสตร์ {astro_at_anchor:.2f} ม.",
                "m4_label": "เกณฑ์วิกฤต (Critical)",
                "m4_val": f"{crit_level:.2f} ม.",
                "m4_sub": f"เฝ้าระวัง {warn_level:.2f} ม.",
                "alert_type": alert_type,
                "alert_msg": alert_msg,
                "chart_title": f"Ko Si Chang Tide Surge Forecast | {short_times_301[0]} → Peak {peak_time_raw}",
                "y_title": "ระดับน้ำ (m MSL)",
                "harmonic_vals": h_curve_all.tolist(),
                "actual_map": {str(k): v for k, v in actual_map.items()},
                "forecast_map": {str(k): v for k, v in forecast_map.items()},
                "dates_301": dates_301,
                "times_301": full_times_301,
                "short_times_301": short_times_301,
            }

            if st.button("📤 เผยแพร่ผลพยากรณ์สถานีเกาะสีชังขึ้นหน้าเว็บสาธารณะ", type="primary", use_container_width=True):
                ok, msg = save_published_forecast("kosichang", payload_ksc)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(payload_ksc["m1_label"], payload_ksc["m1_val"], payload_ksc["m1_sub"])
            c2.metric(payload_ksc["m2_label"], payload_ksc["m2_val"], payload_ksc["m2_sub"])
            c3.metric(payload_ksc["m3_label"], payload_ksc["m3_val"], payload_ksc["m3_sub"])
            c4.metric(payload_ksc["m4_label"], payload_ksc["m4_val"], payload_ksc["m4_sub"])

            if alert_type == "critical":
                st.error(alert_msg)
            elif alert_type == "warning":
                st.warning(alert_msg)
            else:
                st.success(alert_msg)

            render_forecast_chart(
                chart_title=payload_ksc["chart_title"],
                y_title=payload_ksc["y_title"],
                dates_301=dates_301,
                times_301=full_times_301,
                short_times_301=short_times_301,
                harmonic_vals=h_curve_all,
                actual_map=actual_map,
                forecast_map=forecast_map,
                warn_level=warn_level,
                crit_level=crit_level,
                predicted_peak=predicted_peak,
                peak_time_display=time_peak_display,
                decimals=2,
            )

            st.subheader("📋 ตารางเวลาและระดับน้ำพยากรณ์รายนาที")
            render_data_table_and_download(
                dates_301=dates_301,
                times_301=full_times_301,
                actual_map=actual_map,
                forecast_map=forecast_map,
                warn_level=warn_level,
                crit_level=crit_level,
                decimals=2,
                csv_filename=f"kosichang_forecast_{detected_date}.csv",
            )
        else:
            st.info("👆 กรุณาอัปโหลดไฟล์ `.csv` หรือ `.xlsx` สถานีเกาะสีชัง เพื่อคำนวณและกดเผยแพร่ให้ผู้ใช้ทั่วไปดู")

    else:
        with st.container(border=True):
            uploaded_bps = st.file_uploader(
                "📂 [เจ้าหน้าที่] อัปโหลดไฟล์หัววัดตำบลบางปลาสร้อย (.csv / .xlsx)",
                type=["csv", "xlsx", "xls"],
                key="staff_uploader_bps",
            )

        if uploaded_bps is not None:
            raw_df = load_uploaded_file(uploaded_bps).dropna(how="all").copy()
            dt_matches = [c for c in raw_df.columns if "วัน-เวลา" in str(c)]
            wl_matches = [c for c in raw_df.columns if "ระดับน้ำตรวจวัด" in str(c)]
            if len(dt_matches) == 0 or len(wl_matches) == 0:
                st.error("รูปแบบไฟล์ไม่ตรงกับหัววัดตำบลบางปลาสร้อย (ต้องมี 'วัน-เวลา' และ 'ระดับน้ำตรวจวัด')")
                st.stop()

            raw_df["dt"] = raw_df[dt_matches[0]].apply(parse_thai_or_iso_datetime)
            raw_df = raw_df[raw_df["dt"].notna()].sort_values("dt").reset_index(drop=True)
            avail_dates = sorted(raw_df["dt"].dt.strftime("%Y-%m-%d").unique().tolist())

            st.sidebar.header("⚙️ พารามิเตอร์ตำบลบางปลาสร้อย")
            selected_date = st.sidebar.selectbox("วันที่พยากรณ์", avail_dates, index=len(avail_dates) - 1)
            day_records = df_tide_table[df_tide_table["date_norm"] == selected_date]
            peak_time_raw = day_records["peak_time_clean"].iloc[0] if len(day_records) > 0 else "08:11"

            H0_base = st.sidebar.number_input("ค่าฐาน H₀ บางปลาสร้อย (ม.)", value=0.92, step=0.01, format="%.2f")
            A_base = st.sidebar.number_input("แอมพลิจูดฐาน A บางปลาสร้อย (ม.)", value=0.84, step=0.01, format="%.2f")
            warn_level = st.sidebar.number_input("เกณฑ์เฝ้าระวัง (Warning, ม.)", value=1.86, step=0.05, format="%.2f")
            crit_level = st.sidebar.number_input("เกณฑ์วิกฤต (Critical, ม.)", value=1.97, step=0.05, format="%.2f")

            peak_dt_parsed, _ = parse_time_dt(peak_time_raw)
            peak_time_hhmm = peak_dt_parsed.strftime("%H:%M")
            t_peak_full = datetime.strptime(f"{selected_date} {peak_time_hhmm}", "%Y-%m-%d %H:%M")
            t_start_full = t_peak_full - timedelta(minutes=300)

            full_times_301 = [(t_start_full + timedelta(minutes=m)).strftime("%H:%M") for m in range(301)]
            dates_301 = [(t_start_full + timedelta(minutes=m)).strftime("%Y-%m-%d") for m in range(301)]

            raw_df["wl_m"] = pd.to_numeric(raw_df[wl_matches[0]], errors="coerce") / 100.0
            win_df = raw_df[(raw_df["dt"] >= t_start_full) & (raw_df["dt"] <= t_peak_full)].copy()
            win_df["min_idx"] = (win_df["dt"] - t_start_full).dt.total_seconds() / 60.0
            win_cut = win_df[win_df["min_idx"] <= 180]

            t_anchor, h_anchor, valid_t, valid_h, _ = compute_fresh_jump_rolling_anchor(
                win_cut["min_idx"].tolist(), win_cut["wl_m"].tolist(), A_base=A_base, H0_base=H0_base
            )
            t_fc = np.arange(int(round(t_anchor)), 301, 1, dtype=float)
            h_fc = harmonic_anchored(t_fc, t_anchor, h_anchor, A_base=A_base)
            t_all = np.arange(0, 301, 1, dtype=float)
            h_astro = harmonic_peak_locked(t_all, H0=H0_base, A=A_base)

            predicted_peak = float(h_fc[-1])
            astro_peak = float(H0_base + A_base)
            surge_diff = predicted_peak - astro_peak
            anchor_time_str = (t_start_full + timedelta(minutes=int(round(t_anchor)))).strftime("%H:%M")
            time_peak_display = format_thai_time(peak_time_hhmm)

            breach_idx = np.where(h_fc >= crit_level)[0]
            if len(breach_idx) > 0:
                b_str = (t_start_full + timedelta(minutes=int(round(t_fc[breach_idx[0]])))).strftime("%H:%M")
                alert_type = "critical"
                alert_msg = f"🚨 **แจ้งเตือนวิกฤต (ต.บางปลาสร้อย):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.3f} ม.** ({time_peak_display}) เริ่มเกินเกณฑ์วิกฤต ({crit_level:.2f} ม.) เวลา **{b_str} น.**"
            elif predicted_peak >= warn_level:
                alert_type = "warning"
                alert_msg = f"⚠️ **เกณฑ์เฝ้าระวัง (ต.บางปลาสร้อย):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.3f} ม.** ({time_peak_display})"
            else:
                alert_type = "normal"
                alert_msg = f"✅ **สถานการณ์ปกติ (ต.บางปลาสร้อย):** คาดการณ์ระดับน้ำสูงสุด **{predicted_peak:.3f} ม.** ({time_peak_display})"

            actual_map = {int(round(m)): float(v) for m, v in zip(valid_t, valid_h) if 0 <= int(round(m)) <= 300}
            forecast_map = {int(round(m)): float(v) for m, v in zip(t_fc, h_fc) if 0 <= int(round(m)) <= 300}

            payload_bps = {
                "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "date_label": selected_date,
                "decimals": 3,
                "warn_level": float(warn_level),
                "crit_level": float(crit_level),
                "predicted_peak": predicted_peak,
                "time_peak_display": time_peak_display,
                "m1_label": "จุดตรึงล่าสุด (Rolling Anchor)",
                "m1_val": f"{h_anchor:.3f} ม.",
                "m1_sub": f"เวลา {anchor_time_str} น.",
                "m2_label": f"พยากรณ์ระดับน้ำสูงสุด ({peak_time_hhmm} น.)",
                "m2_val": f"{predicted_peak:.3f} ม.",
                "m2_sub": f"เวลาจาก peak_time: {peak_time_hhmm} น.",
                "m3_label": "มวลน้ำส่วนเพิ่ม (Surge Anomaly)",
                "m3_val": f"{surge_diff:+.3f} ม.",
                "m3_sub": f"เทียบฐานดาราศาสตร์ {astro_peak:.2f} ม.",
                "m4_label": "ส่วนต่างเกณฑ์วิกฤต",
                "m4_val": f"{predicted_peak - crit_level:+.3f} ม.",
                "m4_sub": f"เกณฑ์วิกฤต {crit_level:.2f} ม.",
                "alert_type": alert_type,
                "alert_msg": alert_msg,
                "chart_title": f"Bang Pla Soi 300-Minute Tide Forecast | Date: {selected_date} | Peak: {peak_time_hhmm}",
                "y_title": "ระดับน้ำ (Meters)",
                "harmonic_vals": h_astro.tolist(),
                "actual_map": {str(k): v for k, v in actual_map.items()},
                "forecast_map": {str(k): v for k, v in forecast_map.items()},
                "dates_301": dates_301,
                "times_301": full_times_301,
                "short_times_301": full_times_301,
            }

            if st.button("📤 เผยแพร่ผลพยากรณ์สถานีบางปลาสร้อยขึ้นหน้าเว็บสาธารณะ", type="primary", use_container_width=True):
                ok, msg = save_published_forecast("bangplasoi", payload_bps)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(payload_bps["m1_label"], payload_bps["m1_val"], payload_bps["m1_sub"])
            c2.metric(payload_bps["m2_label"], payload_bps["m2_val"], payload_bps["m2_sub"])
            c3.metric(payload_bps["m3_label"], payload_bps["m3_val"], payload_bps["m3_sub"])
            c4.metric(payload_bps["m4_label"], payload_bps["m4_val"], payload_bps["m4_sub"])

            if alert_type == "critical":
                st.error(alert_msg)
            elif alert_type == "warning":
                st.warning(alert_msg)
            else:
                st.success(alert_msg)

            render_forecast_chart(
                chart_title=payload_bps["chart_title"],
                y_title=payload_bps["y_title"],
                dates_301=dates_301,
                times_301=full_times_301,
                short_times_301=full_times_301,
                harmonic_vals=h_astro,
                actual_map=actual_map,
                forecast_map=forecast_map,
                warn_level=warn_level,
                crit_level=crit_level,
                predicted_peak=predicted_peak,
                peak_time_display=time_peak_display,
                decimals=3,
            )

            st.subheader("📋 ตารางเวลาและระดับน้ำพยากรณ์รายนาที")
            render_data_table_and_download(
                dates_301=dates_301,
                times_301=full_times_301,
                actual_map=actual_map,
                forecast_map=forecast_map,
                warn_level=warn_level,
                crit_level=crit_level,
                decimals=3,
                csv_filename=f"bang_pla_soi_forecast_{selected_date}.csv",
            )
        else:
            st.info("👆 กรุณาอัปโหลดไฟล์ `.csv` หรือ `.xlsx` หัววัดตำบลบางปลาสร้อย เพื่อคำนวณและกดเผยแพร่ให้ผู้ใช้ทั่วไปดู")
