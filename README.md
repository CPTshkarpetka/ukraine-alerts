# Ukraine Air Raid Alert Patterns

An interactive Streamlit app that visualizes **when** and **where** air raid alerts occur across Ukrainian oblasts — based on real historical data from 2022 to the present.

Built for KSE Agentic AI Summer School 2026 — Stage 2.

---

## What the app does

The app answers one question: **at what time of day, and in which region, are air raid alerts most likely?**

It shows three views:

- **Main** — a choropleth map of Ukraine colored by alert probability at the selected hour, plus an hourly trend chart and top-risk regions bar chart
- **Heatmap** — a full 25-oblast x 24-hour probability matrix
- **Detailed Statistics** — per-oblast alert duration analysis and a sortable summary table

The background theme shifts automatically with the selected hour (night, dawn, day, dusk, etc.).

---

## How to use

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
python -m streamlit run app.py
```

> On first run the app downloads a Natural Earth shapefile (~15 MB) and generates `ukraine_oblasts.geojson`. This takes ~20 seconds once and is cached automatically.

### 3. Explore

- Use the **time slider** at the top to select an hour (Kyiv local time). Tick marks show emoji cues for the time of day.
- Use the **date range selectors** to narrow the analysis period (default: 2025-01-01 to present).
- Switch between tabs to explore the map, heatmap, and detailed stats.
- Crimea is shown in gray — it is Temporarily Occupied Territory with no Ukrainian alert data available.

---

## Data sources

| Source | Description |
|--------|-------------|
| [Vadimkin/ukrainian-air-raid-sirens-dataset](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset) | Oblast-level air raid alert records with start/end timestamps (UTC), from March 2022 |
| [Natural Earth ADM1](https://www.naturalearthdata.com/) | Ukraine administrative boundaries (oblast level) |

All timestamps are converted to **Kyiv local time** (Europe/Kiev, UTC+2/+3).

---

## Methodology

For each (oblast, hour) pair:

```
P(alert at hour h in oblast r) = days with at least one alert at hour h / total days in selected period
```

This is an empirical frequency — not a forecast. The result shows "on what fraction of days did an alert occur at this time in this region?"

---

## Key findings

- **Night hours (01:00-05:00)** show the highest average alert probability across all regions
- **Eastern oblasts** (Kharkiv, Donetsk, Luhansk, Sumy) show consistently higher probabilities at all hours
- **Western oblasts** (Zakarpattia, Chernivtsi, Ivano-Frankivsk) show significantly lower and more time-concentrated risk

---

## File structure

```
ukraine-alerts/
├── app.py                     # Main Streamlit application
├── ukraine_oblasts.geojson    # Pre-generated Ukraine oblast boundaries
├── requirements.txt
└── README.md
```
