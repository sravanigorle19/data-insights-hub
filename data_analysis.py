"""
IT Operations Data Analysis & Visualization
=============================================
Analyzes structured operational datasets to detect
anomalies, trends, and performance patterns.
Generates visual reports using Matplotlib.

Author: Gorle Sravani
GitHub: https://github.com/sravanigorle19
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/GitHub use
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import random
from datetime import datetime, timedelta

# ── 1. Generate dataset ───────────────────────────────────────────────────────
def generate_dataset(n=120):
    categories = ["Network", "Application", "Hardware", "Security", "Database"]
    regions    = ["North", "South", "East", "West"]
    base       = datetime(2026, 1, 1)
    rows = []
    for i in range(n):
        date = base + timedelta(days=random.randint(0, 89))
        rows.append({
            "date":            date.strftime("%Y-%m-%d"),
            "month":           date.strftime("%Y-%m"),
            "category":        random.choice(categories),
            "region":          random.choice(regions),
            "incidents":       random.randint(1, 15),
            "resolution_hrs":  round(random.uniform(0.5, 48), 1),
            "downtime_mins":   random.randint(0, 240),
            "satisfaction":    random.randint(2, 5),
            "cost_usd":        round(random.uniform(500, 8000), 2),
        })
    return pd.DataFrame(rows)

# ── 2. Analysis functions ─────────────────────────────────────────────────────
def detect_anomalies(df):
    mean = df["resolution_hrs"].mean()
    std  = df["resolution_hrs"].std()
    df["anomaly"] = df["resolution_hrs"] > (mean + 2 * std)
    anomalies = df[df["anomaly"]]
    print(f"\n🔍 Anomaly Detection: {len(anomalies)} outliers found (resolution > {mean+2*std:.1f} hrs)")
    return df, anomalies

def analyze_trends(df):
    monthly = df.groupby("month").agg(
        total_incidents=("incidents", "sum"),
        avg_resolution=("resolution_hrs", "mean"),
        avg_satisfaction=("satisfaction", "mean"),
        total_cost=("cost_usd", "sum")
    ).reset_index()

    category = df.groupby("category").agg(
        total_incidents=("incidents", "sum"),
        avg_resolution=("resolution_hrs", "mean"),
        avg_downtime=("downtime_mins", "mean")
    ).reset_index().sort_values("total_incidents", ascending=False)

    region = df.groupby("region").agg(
        total_incidents=("incidents", "sum"),
        avg_satisfaction=("satisfaction", "mean")
    ).reset_index()

    return monthly, category, region

# ── 3. Visualization ──────────────────────────────────────────────────────────
def generate_visualizations(df, monthly, category, region, anomalies):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("IT Operations — Data Analysis & Performance Report",
                 fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # 1. Monthly incident trend
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(monthly["month"], monthly["total_incidents"],
             marker='o', color='#2196F3', linewidth=2, markersize=6)
    ax1.fill_between(range(len(monthly)), monthly["total_incidents"],
                     alpha=0.1, color='#2196F3')
    ax1.set_title("Monthly Incident Trend", fontweight='bold')
    ax1.set_xlabel("Month"); ax1.set_ylabel("Total Incidents")
    ax1.set_xticks(range(len(monthly)))
    ax1.set_xticklabels(monthly["month"], rotation=45, ha='right', fontsize=8)
    ax1.grid(axis='y', alpha=0.3)

    # 2. Category distribution (pie)
    ax2 = fig.add_subplot(gs[0, 2])
    colors = ['#2196F3','#4CAF50','#FF9800','#F44336','#9C27B0']
    ax2.pie(category["total_incidents"], labels=category["category"],
            autopct='%1.1f%%', colors=colors, startangle=90)
    ax2.set_title("Incidents by Category", fontweight='bold')

    # 3. Avg resolution by category (bar)
    ax3 = fig.add_subplot(gs[1, 0])
    bars = ax3.bar(category["category"], category["avg_resolution"],
                   color=colors, alpha=0.85)
    ax3.set_title("Avg Resolution Time (hrs)", fontweight='bold')
    ax3.set_xlabel("Category"); ax3.set_ylabel("Hours")
    ax3.tick_params(axis='x', rotation=30)
    for bar, val in zip(bars, category["avg_resolution"]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    # 4. Region satisfaction (horizontal bar)
    ax4 = fig.add_subplot(gs[1, 1])
    region_sorted = region.sort_values("avg_satisfaction")
    ax4.barh(region_sorted["region"], region_sorted["avg_satisfaction"],
             color='#4CAF50', alpha=0.8)
    ax4.set_title("Avg Satisfaction by Region", fontweight='bold')
    ax4.set_xlabel("Satisfaction (1-5)")
    ax4.axvline(x=3, color='red', linestyle='--', alpha=0.5, label='Threshold')
    ax4.legend(fontsize=8)

    # 5. Anomaly detection scatter
    ax5 = fig.add_subplot(gs[1, 2])
    normal   = df[~df["anomaly"]]
    ax5.scatter(range(len(normal)), normal["resolution_hrs"],
                alpha=0.4, color='#2196F3', s=20, label='Normal')
    ax5.scatter([df.index.get_loc(i) for i in anomalies.index],
                anomalies["resolution_hrs"],
                color='#F44336', s=60, zorder=5, label=f'Anomaly ({len(anomalies)})')
    ax5.set_title("Anomaly Detection", fontweight='bold')
    ax5.set_xlabel("Record Index"); ax5.set_ylabel("Resolution Hrs")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.3)

    plt.savefig("it_operations_analysis.png", dpi=150, bbox_inches='tight')
    print("✅ Chart saved: it_operations_analysis.png")

# ── 4. Summary report ─────────────────────────────────────────────────────────
def generate_report(df, monthly, category, anomalies):
    top_cat  = category.iloc[0]
    report = f"""
==================================================
  IT OPERATIONS DATA ANALYSIS REPORT
  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
==================================================

DATASET OVERVIEW
-----------------
Total Records      : {len(df)}
Date Range         : {df['date'].min()} to {df['date'].max()}
Total Incidents    : {df['incidents'].sum()}
Avg Resolution Hrs : {df['resolution_hrs'].mean():.1f}
Avg Satisfaction   : {df['satisfaction'].mean():.2f} / 5
Anomalies Detected : {len(anomalies)}

TOP INCIDENT CATEGORY
----------------------
Category         : {top_cat['category']}
Total Incidents  : {int(top_cat['total_incidents'])}
Avg Resolution   : {top_cat['avg_resolution']:.1f} hrs
Avg Downtime     : {top_cat['avg_downtime']:.0f} mins

CATEGORY BREAKDOWN
-------------------
{category[['category','total_incidents','avg_resolution','avg_downtime']].to_string(index=False)}

RECOMMENDED ACTIONS
--------------------
- Investigate {len(anomalies)} anomalous resolution times exceeding 2 standard deviations.
- Focus optimization efforts on {top_cat['category']} — highest incident volume.
- Review satisfaction scores in low-performing regions.
==================================================
"""
    print(report)
    with open("analysis_report.txt", "w") as f:
        f.write(report)
    print("✅ Report saved: analysis_report.txt")

# ── Export CSV ────────────────────────────────────────────────────────────────
def export_csv(df):
    df.to_csv("it_operations_data.csv", index=False)
    print("✅ Dataset saved: it_operations_data.csv")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  IT OPERATIONS DATA ANALYSIS")
    print("  Anomaly Detection & Visualization")
    print("=" * 50)

    print("\n📦 Generating dataset...")
    df = generate_dataset(120)
    export_csv(df)

    print("\n🔍 Running analysis...")
    df, anomalies = detect_anomalies(df)
    monthly, category, region = analyze_trends(df)

    print("\n📊 Generating visualizations...")
    generate_visualizations(df, monthly, category, region, anomalies)
    generate_report(df, monthly, category, anomalies)

    print("\n✅ All outputs generated successfully!")
