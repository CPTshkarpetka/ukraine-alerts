"""
Ukraine Air Raid Alert Time Pattern Analysis
============================================
Interactive Streamlit app visualising historical air raid alert patterns
across Ukrainian oblasts (Jan 2025 – present).

Data: https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset
"""

import io
import os
import json
import math
from datetime import date, timedelta

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🚨 Ukraine Air Raid Alert Patterns",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants & mappings
# ─────────────────────────────────────────────────────────────────────────────
DATASET_URL = (
    "https://raw.githubusercontent.com/Vadimkin/"
    "ukrainian-air-raid-sirens-dataset/main/datasets/official_data_en.csv"
)

OBLAST_TO_NE = {
    "Cherkaska oblast":        "Cherkasy",
    "Chernihivska oblast":     "Chernihiv",
    "Chernivetska oblast":     "Chernivtsi",
    "Dnipropetrovska oblast":  "Dnipropetrovs'k",
    "Donetska oblast":         "Donets'k",
    "Ivano-Frankivska oblast": "Ivano-Frankivs'k",
    "Kharkivska oblast":       "Kharkiv",
    "Khersonska oblast":       "Kherson",
    "Khmelnytska oblast":      "Khmel'nyts'kyy",
    "Kirovohradska oblast":    "Kirovohrad",
    "Kyiv City":               "Kiev City",
    "Kyivska oblast":          "Kiev",
    "Luhanska oblast":         "Luhans'k",
    "Lvivska oblast":          "L'viv",
    "Mykolaivska oblast":      "Mykolayiv",
    "Odeska oblast":           "Odessa",
    "Poltavska oblast":        "Poltava",
    "Rivnenska oblast":        "Rivne",
    "Sumska oblast":           "Sumy",
    "Ternopilska oblast":      "Ternopil'",
    "Vinnytska oblast":        "Vinnytsya",
    "Volynska oblast":         "Volyn",
    "Zakarpatska oblast":      "Transcarpathia",
    "Zaporizka oblast":        "Zaporizhzhya",
    "Zhytomyrska oblast":      "Zhytomyr",
}

DISPLAY_NAMES = {
    "Dnipropetrovs'k": "Dnipropetrovsk",
    "Donets'k":        "Donetsk",
    "Ivano-Frankivs'k":"Ivano-Frankivsk",
    "Khmel'nyts'kyy":  "Khmelnytskyi",
    "Kiev":            "Kyiv Oblast",
    "Kiev City":       "Kyiv City",
    "Luhans'k":        "Luhansk",
    "L'viv":           "Lviv",
    "Mykolayiv":       "Mykolaiv",
    "Odessa":          "Odesa",
    "Ternopil'":       "Ternopil",
    "Transcarpathia":  "Zakarpattia",
    "Vinnytsya":       "Vinnytsia",
    "Zaporizhzhya":    "Zaporizhzhia",
}

ALL_NE_NAMES = list(OBLAST_TO_NE.values())   # 25 Ukrainian oblasts (excl. Crimea)


def disp(ne_name: str) -> str:
    return DISPLAY_NAMES.get(ne_name, ne_name)


# ─────────────────────────────────────────────────────────────────────────────
# Theme
# ─────────────────────────────────────────────────────────────────────────────
def get_theme(hour: int) -> dict:
    if 0 <= hour < 5:
        return dict(bg="#05071a", card="#0d1030", text="#c8d0ff",
                    accent="#5566ff", label="🌙 Night (00–05)")
    elif 5 <= hour < 7:
        return dict(bg="#1a0a20", card="#2d1040", text="#ffd6a5",
                    accent="#ff6b35", label="🌅 Dawn (05–07)")
    elif 7 <= hour < 9:
        return dict(bg="#fff8f0", card="#fff0e0", text="#3d2b00",
                    accent="#f4a261", label="🌄 Morning (07–09)")
    elif 9 <= hour < 17:
        return dict(bg="#f0f7ff", card="#deeeff", text="#0a1a30",
                    accent="#1976D2", label="☀️ Day (09–17)")
    elif 17 <= hour < 19:
        return dict(bg="#fff8f0", card="#ffe8d0", text="#2d1500",
                    accent="#e65100", label="🌇 Evening (17–19)")
    elif 19 <= hour < 21:
        return dict(bg="#1a0f2e", card="#2d1a4e", text="#e8d0ff",
                    accent="#c77dff", label="🌆 Dusk (19–21)")
    else:
        return dict(bg="#05071a", card="#0d1030", text="#c8d0ff",
                    accent="#7788ff", label="🌃 Night (21–24)")


def inject_css(theme: dict) -> None:
    bg   = theme["bg"]
    card = theme["card"]
    text = theme["text"]
    acc  = theme["accent"]
    st.markdown(
        f"""<style>
        /* Background */
        .stApp {{ background-color: {bg}; transition: background-color 0.4s; }}
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {card};
            border-radius: 8px 8px 0 0;
            color: {text};
            padding: 8px 20px;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {acc} !important;
            color: white !important;
        }}
        /* Hide entire Streamlit header bar (Deploy button etc.) */
        header[data-testid="stHeader"] {{ display: none !important; }}
        [data-testid="stDecoration"] {{ display: none !important; }}
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        /* Shift content up since header is gone */
        .block-container {{ padding-top: 1.5rem !important; }}
        /* Slider accent colour */
        [data-baseweb="slider"] [role="slider"] {{
            background-color: {acc} !important;
            border-color: {acc} !important;
        }}
        [data-baseweb="slider"] [data-testid="stSliderTrackFill"] {{
            background-color: {acc} !important;
        }}
        </style>""",
        unsafe_allow_html=True,
    )


def _hex_to_rgba(hex_color: str, alpha: float = 0.16) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=3600)
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATASET_URL)
    df["started_at"]  = pd.to_datetime(df["started_at"],  utc=True)
    df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True, errors="coerce")
    df["started_kyiv"]  = df["started_at"].dt.tz_convert("Europe/Kiev")
    df["finished_kyiv"] = df["finished_at"].dt.tz_convert("Europe/Kiev")
    mask = df["level"] == "oblast"
    df = df[mask].copy()
    df["hour"]         = df["started_kyiv"].dt.hour
    df["date"]         = df["started_kyiv"].dt.date
    df["month"]        = df["started_kyiv"].dt.to_period("M").astype(str)
    df["duration_min"] = (df["finished_kyiv"] - df["started_kyiv"]).dt.total_seconds() / 60
    df["region_ne"]    = df["oblast"].map(OBLAST_TO_NE)
    return df


@st.cache_data(show_spinner=False)
def load_geojson() -> dict:
    geo_path = os.path.join(os.path.dirname(__file__), "ukraine_oblasts.geojson")
    with open(geo_path, encoding="utf-8") as f:
        return json.load(f)


def filter_df(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return df[(df["date"] >= start) & (df["date"] <= end)].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Stats
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def compute_stats(df_json: str):
    df = pd.read_json(io.StringIO(df_json), orient="split")
    total_days = df["date"].nunique()

    prob = (
        df.groupby(["region_ne", "hour"])["date"]
        .nunique()
        .reset_index(name="alert_days")
    )
    prob["probability"] = (prob["alert_days"] / total_days * 100).round(1)

    hourly_avg = prob.groupby("hour")["probability"].mean().reset_index()

    overall = (
        df.groupby("region_ne")["date"]
        .nunique()
        .reset_index(name="days_with_alert")
    )
    overall["prob_overall"] = (overall["days_with_alert"] / total_days * 100).round(1)

    duration = df.groupby("region_ne")["duration_min"].agg(["mean","median","max"]).reset_index()
    duration.columns = ["region_ne","avg_dur","med_dur","max_dur"]

    monthly = (
        df.groupby("month")["date"]
        .nunique()
        .reset_index(name="alert_days")
    )
    monthly["alerts"] = df.groupby("month")["started_at"].count().values

    return prob, hourly_avg, overall, duration, monthly, total_days


def hour_map_data(prob: pd.DataFrame, hour: int) -> pd.DataFrame:
    h = prob[prob["hour"] == hour][["region_ne", "probability"]].copy()
    full = pd.DataFrame({"region_ne": ALL_NE_NAMES})
    full = full.merge(h, on="region_ne", how="left").fillna({"probability": 0.0})
    full["display_name"] = full["region_ne"].apply(disp)
    return full


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────
def fig_choropleth(df_hour: pd.DataFrame, geojson: dict, theme: dict, hour: int) -> go.Figure:
    # Ukraine bounding box — extra lon padding so eastern/western oblasts don't clip
    LAT_MIN, LAT_MAX = 44.0, 52.8
    LON_MIN, LON_MAX = 18.5, 43.5

    # Separate Crimea from main GeoJSON for independent styling
    main_features   = [f for f in geojson["features"] if f["properties"].get("name") != "Crimea"]
    crimea_features = [f for f in geojson["features"] if f["properties"].get("name") == "Crimea"]
    main_geo   = {"type": "FeatureCollection", "features": main_features}
    crimea_geo = {"type": "FeatureCollection", "features": crimea_features}

    # Build custom hovertemplate
    df_hour = df_hour.copy()
    df_hour["hover_text"] = df_hour.apply(
        lambda r: f"<b>{r['display_name']}</b><br>Alert probability: <b>{r['probability']:.1f}%</b>",
        axis=1,
    )

    # --- Main choropleth ---
    fig = go.Figure()
    fig.add_trace(go.Choropleth(
        geojson=main_geo,
        locations=df_hour["region_ne"],
        featureidkey="properties.name",
        z=df_hour["probability"],
        text=df_hour["hover_text"],
        hovertemplate="%{text}<extra></extra>",
        colorscale=[
            [0.00, "#1b4332"],
            [0.20, "#52b788"],
            [0.40, "#ffd166"],
            [0.65, "#ef233c"],
            [1.00, "#7b0000"],
        ],
        zmin=0, zmax=70,
        marker_line_color="#333333",
        marker_line_width=0.8,
        colorbar=dict(
            title=dict(text="Alert %", font=dict(color=theme["text"])),
            tickfont=dict(color=theme["text"]),
            bgcolor="rgba(0,0,0,0)",
            thickness=14,
            len=0.7,
        ),
        name="",
    ))

    # --- Crimea: gray with TOT tooltip ---
    if crimea_features:
        fig.add_trace(go.Choropleth(
            geojson=crimea_geo,
            locations=["Crimea"],
            featureidkey="properties.name",
            z=[0],
            colorscale=[[0, "#9e9e9e"], [1, "#9e9e9e"]],
            showscale=False,
            hovertemplate=(
                "<b>Crimea / АР Крим</b><br>"
                "⚠️ Temporarily Occupied Territory since 2014<br>"
                "No Ukrainian alert data available.<extra></extra>"
            ),
            marker_line_color="#666666",
            marker_line_width=1.2,
            name="Crimea (TOT)",
        ))

    fig.update_geos(
        visible=False,
        bgcolor="rgba(0,0,0,0)",
        # Lock to Ukraine's actual proportions — no auto-fit squish
        projection_type="mercator",
        lataxis_range=[LAT_MIN, LAT_MAX],
        lonaxis_range=[LON_MIN, LON_MAX],
    )
    fig.update_layout(
        height=520,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme["text"]),
        showlegend=False,
        geo=dict(
            bgcolor="rgba(0,0,0,0)",
            lakecolor="rgba(0,0,0,0)",
            landcolor="rgba(0,0,0,0)",
            subunitcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def fig_hourly_line(hourly_avg: pd.DataFrame, hour: int, theme: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hourly_avg["hour"],
            y=hourly_avg["probability"],
            mode="lines+markers",
            line=dict(color=theme["accent"], width=3),
            marker=dict(size=7, color=theme["accent"]),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(theme["accent"], 0.16),
        )
    )
    row = hourly_avg[hourly_avg["hour"] == hour]
    if not row.empty:
        y_val = float(row["probability"].iloc[0])
        fig.add_vline(x=hour, line_color=theme["accent"], line_dash="dash", line_width=2)
        fig.add_annotation(
            x=hour, y=y_val,
            text=f"<b>{hour:02d}:00</b><br>{y_val:.1f}%",
            bgcolor=theme["accent"], font=dict(color="white", size=11),
            showarrow=True, arrowcolor=theme["accent"], arrowhead=2,
            xanchor="left" if hour < 20 else "right",
        )
    fig.update_layout(
        height=220,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font=dict(color=theme["text"]),
        xaxis=dict(title="Hour (Kyiv time)", tickmode="linear", dtick=3,
                   gridcolor="rgba(128,128,128,0.2)", tickfont=dict(color=theme["text"])),
        yaxis=dict(title="Avg alert %", gridcolor="rgba(128,128,128,0.2)",
                   tickfont=dict(color=theme["text"])),
    )
    return fig


def fig_top_regions(df_hour: pd.DataFrame, theme: dict) -> go.Figure:
    top = df_hour.nlargest(7, "probability").sort_values("probability")
    fig = px.bar(
        top, x="probability", y="display_name", orientation="h",
        color="probability",
        color_continuous_scale=["#52b788", "#ffd166", "#ef233c", "#7b0000"],
        range_color=[0, 70],
        labels={"probability": "%", "display_name": ""},
        text="probability",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=240,
        margin=dict(l=0, r=60, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        font=dict(color=theme["text"]),
        xaxis=dict(gridcolor="rgba(128,128,128,0.2)", tickfont=dict(color=theme["text"])),
        yaxis=dict(tickfont=dict(color=theme["text"])),
    )
    return fig


def fig_heatmap(prob: pd.DataFrame, theme: dict) -> go.Figure:
    pivot = (
        prob.pivot(index="region_ne", columns="hour", values="probability")
        .reindex(columns=range(24)).fillna(0)
    )
    pivot["_t"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("_t").drop(columns="_t")
    pivot.index = [disp(r) for r in pivot.index]

    fig = px.imshow(
        pivot,
        color_continuous_scale=[
            [0.00, "#1b4332"], [0.25, "#52b788"],
            [0.55, "#ffd166"], [0.80, "#ef233c"], [1.00, "#7b0000"],
        ],
        aspect="auto",
        labels={"x": "Hour (Kyiv)", "y": "Oblast", "color": "Alert %"},
        x=list(range(24)),
    )
    fig.update_xaxes(tickmode="linear", dtick=3, tickfont=dict(color=theme["text"]))
    fig.update_yaxes(tickfont=dict(color=theme["text"]))
    fig.update_layout(
        height=600,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme["text"]),
        coloraxis_colorbar=dict(
            tickfont=dict(color=theme["text"]),
            title=dict(font=dict(color=theme["text"])),
        ),
    )
    return fig


def fig_monthly_trend(monthly: pd.DataFrame, theme: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month"], y=monthly["alerts"],
        marker_color=theme["accent"],
        name="Total alerts",
        hovertemplate="%{x}<br>Alerts: %{y}<extra></extra>",
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme["text"]),
        xaxis=dict(tickfont=dict(color=theme["text"]), gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(tickfont=dict(color=theme["text"]), gridcolor="rgba(128,128,128,0.2)"),
        showlegend=False,
    )
    return fig


def fig_duration_bar(duration: pd.DataFrame, overall: pd.DataFrame, theme: dict) -> go.Figure:
    merged = overall.merge(duration, on="region_ne")
    merged["display"] = merged["region_ne"].apply(disp)
    merged = merged.sort_values("avg_dur", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=merged["avg_dur"], y=merged["display"], orientation="h",
        marker_color=theme["accent"], name="Avg duration",
        hovertemplate="%{y}<br>Avg: %{x:.0f} min<extra></extra>",
    ))
    fig.update_layout(
        height=480,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme["text"]),
        xaxis=dict(title="Minutes", tickfont=dict(color=theme["text"]),
                   gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(tickfont=dict(color=theme["text"])),
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# [REMOVED] Sun-path arc — replaced with standard slider
# ─────────────────────────────────────────────────────────────────────────────
def render_sun_arc_UNUSED(hour: int, theme: dict) -> str:
    """
    Returns an SVG string showing an elliptical sun-path arc.
    Hour 0 = left horizon, Hour 12 = zenith, Hour 23 = near right horizon.
    """
    W, H = 1000, 230
    cx, cy = 500, 218          # centre-bottom reference point
    rx, ry = 440, 175          # ellipse radii (wide × not-too-tall)

    # ── Marker definitions ──────────────────────────────────────────────────
    MARKERS = [
        (0,  "🌙", "00"),
        (3,  "🌙", "03"),
        (6,  "🌅", "06"),
        (9,  "🌤", "09"),
        (12, "☀️",  "12"),
        (15, "☀️",  "15"),
        (18, "🌇", "18"),
        (21, "🌃", "21"),
    ]

    # ── Moving icon based on time ────────────────────────────────────────────
    if hour < 6 or hour >= 21:
        dot_color, dot_icon = "#7788ff", "🌙"
    elif hour < 8 or hour >= 18:
        dot_color, dot_icon = "#ff8c42", "🌅" if hour < 12 else "🌇"
    else:
        dot_color, dot_icon = "#FFD700", "☀️"

    accent = theme["accent"]
    txt    = theme["text"]

    # ── Position helper ──────────────────────────────────────────────────────
    def pos(h, rx_=rx, ry_=ry):
        a = math.pi * (1 - h / 24)
        return cx + rx_ * math.cos(a), cy - ry_ * math.sin(a)

    lx, ly   = pos(0)
    rx2, ry2 = pos(24)
    cx2, cy2 = pos(hour)

    # ── SVG parts ────────────────────────────────────────────────────────────
    s = []
    s.append(f'<svg width="100%" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">')

    # Defs
    s.append(f'''<defs>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
    <feGaussianBlur stdDeviation="6" result="blur"/>
    <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
  <linearGradient id="arcProg" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%"   stop-color="#1a1a4e"/>
    <stop offset="25%"  stop-color="#ff8c42"/>
    <stop offset="50%"  stop-color="#FFD700"/>
    <stop offset="75%"  stop-color="#ff8c42"/>
    <stop offset="100%" stop-color="#1a1a4e"/>
  </linearGradient>
</defs>''')

    # Horizon dashed line
    s.append(f'<line x1="{lx:.1f}" y1="{cy}" x2="{rx2:.1f}" y2="{cy}" '
             f'stroke="{txt}33" stroke-width="1.5" stroke-dasharray="6,5"/>')

    # Background arc (full, faint)
    s.append(f'<path d="M {lx:.1f},{ly:.1f} A {rx},{ry} 0 0,1 {rx2:.1f},{ry2:.1f}" '
             f'fill="none" stroke="{txt}18" stroke-width="5" stroke-linecap="round"/>')

    # Progress arc up to current hour
    if hour > 0:
        laf = 0   # always < 180° for h in [0,23]
        s.append(f'<path d="M {lx:.1f},{ly:.1f} A {rx},{ry} 0 {laf},1 {cx2:.1f},{cy2:.1f}" '
                 f'fill="none" stroke="url(#arcProg)" stroke-width="5" '
                 f'stroke-linecap="round" opacity="0.85"/>')

    # ── Marker dots + icons + labels ─────────────────────────────────────────
    for h, icon, label in MARKERS:
        mx, my = pos(h)
        # icon sits outside the arc
        ox, oy = pos(h, rx + 30, ry + 26)
        # label sits inside the arc
        ix, iy = pos(h, rx - 28, ry - 24)

        # tiny tick on arc
        s.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3.5" fill="{txt}55"/>')
        # emoji icon
        s.append(f'<text x="{ox:.1f}" y="{oy:.1f}" '
                 f'text-anchor="middle" dominant-baseline="middle" font-size="15">'
                 f'{icon}</text>')
        # time label
        s.append(f'<text x="{ix:.1f}" y="{iy:.1f}" '
                 f'text-anchor="middle" dominant-baseline="middle" '
                 f'font-size="10" fill="{txt}77" font-family="monospace">'
                 f'{label}</text>')

    # ── Moving dot (current hour) ─────────────────────────────────────────────
    # Outer glow
    s.append(f'<circle cx="{cx2:.1f}" cy="{cy2:.1f}" r="18" '
             f'fill="{dot_color}" opacity="0.25" filter="url(#glow)"/>')
    # Solid core
    s.append(f'<circle cx="{cx2:.1f}" cy="{cy2:.1f}" r="11" fill="{dot_color}"/>')
    # Icon on dot
    s.append(f'<text x="{cx2:.1f}" y="{cy2:.1f}" '
             f'text-anchor="middle" dominant-baseline="middle" font-size="13">'
             f'{dot_icon}</text>')

    # Current time label above the dot (clamped so it doesn't clip edges)
    lbl_x = max(40, min(cx2, W - 40))
    lbl_y = max(12, cy2 - 22)
    s.append(f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" '
             f'text-anchor="middle" font-size="12" font-weight="bold" '
             f'fill="{accent}" font-family="monospace">'
             f'{hour:02d}:00</text>')

    s.append('</svg>')
    return '\n'.join(s)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # Load raw data
    with st.spinner("📡 Loading air raid alert data…"):
        df_raw  = load_raw()
        geojson = load_geojson()

    # ── Period selector ───────────────────────────────────────────────────────
    data_min = df_raw["date"].min()
    data_max = df_raw["date"].max()

    st.markdown("### 📅 Analysis period")
    col_s, col_e, col_info = st.columns([2, 2, 4])
    with col_s:
        start_date = st.date_input("From", value=date(2025, 1, 1),
                                   min_value=data_min, max_value=data_max)
    with col_e:
        end_date = st.date_input("To", value=data_max,
                                 min_value=data_min, max_value=data_max)

    if start_date >= end_date:
        st.error("'From' date must be before 'To' date.")
        return

    df = filter_df(df_raw, start_date, end_date)

    with col_info:
        n_days   = (end_date - start_date).days + 1
        n_alerts = len(df)
        st.markdown(
            f"<div style='padding-top:28px;color:#888;font-size:0.9rem;'>"
            f"📊 {n_days:,} days · {n_alerts:,} oblast-level alerts</div>",
            unsafe_allow_html=True,
        )

    # Compute stats for filtered period
    stats = compute_stats(df.to_json(orient="split", date_format="iso"))
    prob, hourly_avg, overall, duration, monthly, total_days = stats

    # ── Theme / title ─────────────────────────────────────────────────────────
    # We read from a temp variable before the slider so we can style the title
    _prev_hour = st.session_state.get("hour", 12)
    theme = get_theme(_prev_hour)
    inject_css(theme)

    _pac = theme["accent"]
    st.markdown(
        f"<h1 style='color:{_pac};margin-bottom:2px;'>"
        f"🚨 Ukraine Air Raid Alert Patterns</h1>",
        unsafe_allow_html=True,
    )

    # ── Time slider with emoji tick labels ────────────────────────────────────
    TICK_MARKS = [
        (0,  "🌙 00"),
        (3,  "🌙 03"),
        (6,  "🌅 06"),
        (9,  "🌤 09"),
        (12, "☀️ 12"),
        (15, "☀️ 15"),
        (18, "🌇 18"),
        (21, "🌃 21"),
        (23, "🌙 23"),
    ]

    hour = st.slider(
        "Select hour (local Kyiv time)",
        min_value=0, max_value=23,
        value=_prev_hour,
        step=1,
        format="%d:00",
        label_visibility="collapsed",
        key="hour",
    )

    # Build proportional tick-label row (accounts for ~8px slider padding each side)
    tick_html_parts = []
    for h, lbl in TICK_MARKS:
        pct = h / 23 * 100
        tick_html_parts.append(
            f"<span style='position:absolute;left:{pct:.2f}%;transform:translateX(-50%);"
            f"font-size:0.72rem;opacity:0.65;white-space:nowrap;'>{lbl}</span>"
        )
    _ac = theme["accent"]
    tick_html = (
        f"<div style='position:relative;height:22px;margin:2px 6px 10px 6px;"
        f"color:{_ac};'>"
        + "".join(tick_html_parts)
        + "</div>"
    )
    st.markdown(tick_html, unsafe_allow_html=True)

    theme = get_theme(hour)   # refresh theme for actual hour (CSS already injected above)

    _tc = theme["text"]; _ac = theme["accent"]; _lb = theme["label"]
    st.markdown(
        f"<p style='color:{_tc};margin:0 0 14px 0;font-size:0.95rem;'>"
        f"{_lb} &nbsp;·&nbsp; "
        f"<b style='color:{_ac}'>{hour:02d}:00</b> Kyiv time"
        f"&nbsp;·&nbsp; <span style='color:{_tc}88;font-size:0.85rem;'>"
        f"drag the sun ☀️ to change time</span></p>",
        unsafe_allow_html=True,
    )

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_main, tab_heat, tab_stats = st.tabs(["🗺️ Main", "🔥 Heatmap", "📊 Detailed Statistics"])

    with tab_main:
        df_hour = hour_map_data(prob, hour)
        _txt = theme["text"]
        st.markdown(f"<h3 style='color:{_txt};'>🗺️ Alert probability at {hour:02d}:00 Kyiv time</h3>",
                    unsafe_allow_html=True)
        st.plotly_chart(fig_choropleth(df_hour, geojson, theme, hour),
                        use_container_width=True, config={"displayModeBar": False})
        col_line, col_top = st.columns(2, gap="large")
        with col_line:
            st.markdown(f"<h4 style='color:{_txt};'>📈 Avg hourly probability (all Ukraine)</h4>",
                        unsafe_allow_html=True)
            st.plotly_chart(fig_hourly_line(hourly_avg, hour, theme),
                            use_container_width=True, config={"displayModeBar": False})
        with col_top:
            st.markdown(f"<h4 style='color:{_txt};'>🏆 Top regions at {hour:02d}:00</h4>",
                        unsafe_allow_html=True)
            st.plotly_chart(fig_top_regions(df_hour, theme),
                            use_container_width=True, config={"displayModeBar": False})

    with tab_heat:
        _txt = theme["text"]
        st.markdown(f"<h3 style='color:{_txt};'>🔥 Alert probability — all oblasts × all hours</h3>",
                    unsafe_allow_html=True)
        st.caption("Colour = % of days in the selected period when an alert occurred "
                   "in that oblast during that hour (Kyiv time).")
        st.plotly_chart(fig_heatmap(prob, theme),
                        use_container_width=True, config={"displayModeBar": False})

    with tab_stats:
        _txt = theme["text"]
        st.markdown(f"<h3 style='color:{_txt};'>📊 Detailed Statistics</h3>",
                    unsafe_allow_html=True)
        st.markdown(f"<h4 style='color:{_txt};'>📅 Monthly alert count</h4>",
                    unsafe_allow_html=True)
        st.plotly_chart(fig_monthly_trend(monthly, theme),
                        use_container_width=True, config={"displayModeBar": False})
        col_dur, col_tbl = st.columns([2, 3], gap="large")
        with col_dur:
            st.markdown(f"<h4 style='color:{_txt};'>⏱️ Avg alert duration per oblast</h4>",
                        unsafe_allow_html=True)
            st.plotly_chart(fig_duration_bar(duration, overall, theme),
                            use_container_width=True, config={"displayModeBar": False})
        with col_tbl:
            st.markdown(f"<h4 style='color:{_txt};'>📋 Oblast summary table</h4>",
                        unsafe_allow_html=True)
            tbl = overall.merge(duration, on="region_ne")
            tbl["Oblast"]             = tbl["region_ne"].apply(disp)
            tbl["Days with alert"]    = tbl["days_with_alert"]
            tbl["Overall prob (%)"]   = tbl["prob_overall"]
            tbl["Avg duration (min)"] = tbl["avg_dur"].round(0).astype(int)
            tbl["Median dur (min)"]   = tbl["med_dur"].round(0).astype(int)
            tbl["Max dur (min)"]      = tbl["max_dur"].round(0).astype(int)
            st.dataframe(
                tbl[["Oblast","Days with alert","Overall prob (%)","Avg duration (min)","Median dur (min)","Max dur (min)"]]
                .sort_values("Overall prob (%)", ascending=False)
                .reset_index(drop=True),
                use_container_width=True, height=440,
            )

    _ac2 = theme["accent"]; _tc2 = theme["text"]
    st.markdown(
        f"<hr style='border-color:{_ac2}33;margin-top:2rem;'>"
        f"<p style='color:{_tc2}66;font-size:0.8rem;text-align:center;'>"
        f"Data: <a href='https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset' "
        f"style='color:{_ac2};'>Vadimkin / ukrainian-air-raid-sirens-dataset</a>"
        f" · Boundaries: Natural Earth · Kyiv local time (UTC+2/+3)</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
