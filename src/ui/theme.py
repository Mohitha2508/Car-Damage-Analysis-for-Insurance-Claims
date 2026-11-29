"""Visual design system for the Streamlit app: CSS tokens + Plotly template."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

NAVY = "#0B2545"
NAVY_2 = "#13315C"
BLUE = "#1D6FD8"
SKY = "#8DA9C4"
SURFACE = "#FFFFFF"
BG = "#F4F6FA"
BORDER = "#E3E8EF"
MUTED = "#5B6573"
TEXT = "#17202E"

SEVERITY_COLORS = {"MINOR": "#2E7D32", "MODERATE": "#E08600", "SEVERE": "#C62828", "NONE": "#7A8594"}
STATUS_COLORS = {"Pending Review": "#B7791F", "Under Review": "#1D6FD8", "Approved": "#2E7D32", "Rejected": "#C62828"}
CHART_SEQUENCE = ["#0B2545", "#1D6FD8", "#5AA9E6", "#8DA9C4", "#13315C", "#7FC8F8", "#3E5C76", "#B8C5D6"]

CSS = f"""
<style>
:root {{
  --navy: {NAVY}; --navy-2: {NAVY_2}; --blue: {BLUE}; --surface: {SURFACE}; --bg: {BG};
  --border: {BORDER}; --muted: {MUTED}; --text: {TEXT};
  --radius: 14px;
  --shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 16px rgba(16,24,40,.05);
}}
html, body, [class*="css"], .stApp {{
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
}}
.stApp {{ background: var(--bg); }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }}
.stAppDeployButton, [data-testid="stStatusWidget"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Sidebar */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, {NAVY} 0%, {NAVY_2} 100%);
  border-right: none;
}}
section[data-testid="stSidebar"] * {{ color: #E7EEF7; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{ border-radius: 10px; margin: 2px 6px; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{ background: rgba(255,255,255,.14); }}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{ color: #9FB3CC !important; letter-spacing: .08em; }}
.cda-side-card {{ background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12); border-radius: 12px;
  padding: 10px 12px; margin: 6px 0; font-size: .82rem; line-height: 1.4; }}
.cda-side-card b {{ color: #FFFFFF; }}

/* Bordered containers become cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  background: var(--surface); border: 1px solid var(--border) !important; border-radius: var(--radius) !important;
  box-shadow: var(--shadow);
}}

/* Page header */
.cda-header {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 1.1rem; }}
.cda-header h1 {{ font-size: 1.65rem; font-weight: 650; color: var(--navy); margin: 0; padding: 0; letter-spacing: -.01em; }}
.cda-header p {{ color: var(--muted); margin: .2rem 0 0 0; font-size: .93rem; }}
.cda-eyebrow {{ font-size: .72rem; font-weight: 600; letter-spacing: .12em; color: var(--blue); text-transform: uppercase; }}

/* KPI cards */
.cda-kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  box-shadow: var(--shadow); padding: 16px 18px; height: 100%; }}
.cda-kpi .label {{ font-size: .74rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }}
.cda-kpi .label {{ overflow-wrap: normal; word-break: normal; hyphens: none; }}
.cda-kpi .value {{ font-size: clamp(1.15rem, 1.8vw, 1.7rem); font-weight: 650; color: var(--navy); margin-top: 4px;
  line-height: 1.15; white-space: nowrap; }}
.cda-kpi .hint {{ font-size: .78rem; color: var(--muted); margin-top: 4px; }}
.cda-kpi .bar {{ height: 3px; width: 36px; border-radius: 3px; background: var(--blue); margin-bottom: 10px; }}

/* Badges */
.cda-badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .74rem; font-weight: 600;
  letter-spacing: .02em; border: 1px solid transparent; white-space: nowrap; }}

/* Banners */
.cda-banner {{ border-radius: 12px; padding: 12px 16px; margin: 0 0 1rem 0; font-size: .9rem; display: flex; gap: 10px; align-items: flex-start; }}
.cda-banner.demo {{ background: #FFF6E0; border: 1px solid #F1C66B; color: #6B4A00; }}
.cda-banner.info {{ background: #EAF2FD; border: 1px solid #B9D3F5; color: #13315C; }}
.cda-banner.warn {{ background: #FDECEC; border: 1px solid #F3B7B7; color: #7A1D1D; }}
.cda-banner.ok {{ background: #EAF6EC; border: 1px solid #B5DDB9; color: #1D4D21; }}

.cda-section-title {{ font-size: 1.02rem; font-weight: 650; color: var(--navy); margin: .2rem 0 .6rem 0; }}
.cda-muted {{ color: var(--muted); font-size: .85rem; }}
.cda-empty {{ text-align: center; padding: 42px 20px; color: var(--muted); }}
.cda-empty .icon {{ font-size: 2.2rem; }}
.cda-empty h3 {{ color: var(--navy); font-size: 1.1rem; margin: .4rem 0; }}
.cda-reason {{ font-size: .84rem; color: #334155; margin: 2px 0; }}
.cda-total {{ font-size: 1.9rem; font-weight: 700; color: var(--navy); }}

/* Widgets */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ border-radius: 10px; font-weight: 600; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
  background: var(--navy); border-color: var(--navy); }}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{ background: var(--navy-2); border-color: var(--navy-2); }}
.stButton > button[kind="primary"]:disabled, .stFormSubmitButton > button[kind="primary"]:disabled {{
  background: #C9D3E0; border-color: #C9D3E0; color: #FFFFFF; opacity: 1; }}
[data-testid="stDataFrame"] {{ border-radius: 10px; overflow: hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background: #F8FAFD; border: 1.5px dashed #B8C5D6; border-radius: 12px; }}
[data-testid="stExpander"] details {{ border-radius: 12px; border-color: var(--border); background: var(--surface); }}
[data-testid="stMetricValue"] {{ color: var(--navy); }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 8px 8px 0 0; }}
img {{ border-radius: 10px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _register_plotly_template() -> None:
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CHART_SEQUENCE,
        margin=dict(l=10, r=10, t=36, b=10),
        title=dict(font=dict(size=14, color=NAVY), x=0, xanchor="left"),
        xaxis=dict(gridcolor="#EDF1F6", zerolinecolor="#EDF1F6", linecolor=BORDER),
        yaxis=dict(gridcolor="#EDF1F6", zerolinecolor="#EDF1F6", linecolor=BORDER),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(color=TEXT)),
    )
    pio.templates["cda"] = template
    pio.templates.default = "cda"


_register_plotly_template()
