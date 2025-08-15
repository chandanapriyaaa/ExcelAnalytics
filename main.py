# Install dependencies first:
# pip install streamlit pandas plotly scikit-learn numpy

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="Power BI Style Analytics", layout="wide", initial_sidebar_state="expanded")
st.title("📊 Power BI Style Analytics Dashboard")

# -------------------------
# Load Data
# -------------------------
@st.cache_data
def load_data():
    try:
        # Load data with proper date parsing for DD/MM/YYYY format
        df = pd.read_csv("train.csv")
        
        # Convert dates properly - the format is DD/MM/YYYY
        df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y', errors='coerce')
        df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y', errors='coerce')
        
        # Remove rows with invalid dates
        df = df.dropna(subset=['Order Date'])
        
        # Add derived columns for better analysis
        df['Year'] = df['Order Date'].dt.year
        df['Month'] = df['Order Date'].dt.month
        df['Quarter'] = df['Order Date'].dt.quarter
        df['Month Name'] = df['Order Date'].dt.strftime('%B')
        df['Year-Month'] = df['Order Date'].dt.strftime('%Y-%m')
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

df = load_data()

if df is None:
    st.stop()

# -------------------------
# Power BI Style Sidebar Filters
# -------------------------
st.sidebar.header("🔍 Filters & Slicers")

# Date Range Filter
st.sidebar.subheader("📅 Date Range")
min_date = df['Order Date'].min()
max_date = df['Order Date'].max()
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Category Filter
st.sidebar.subheader("📦 Category")
all_categories = ['All'] + df['Category'].unique().tolist()
selected_category = st.sidebar.selectbox("Select Category", all_categories)

# Region Filter
st.sidebar.subheader("🌍 Region")
all_regions = ['All'] + df['Region'].unique().tolist()
selected_region = st.sidebar.selectbox("Select Region", all_regions)

# Segment Filter
st.sidebar.subheader("👥 Segment")
all_segments = ['All'] + df['Segment'].unique().tolist()
selected_segment = st.sidebar.selectbox("Select Segment", all_segments)

# Ship Mode Filter
st.sidebar.subheader("🚚 Ship Mode")
all_ship_modes = ['All'] + df['Ship Mode'].unique().tolist()
selected_ship_mode = st.sidebar.selectbox("Select Ship Mode", all_ship_modes)

# Year Filter
st.sidebar.subheader("📊 Year")
all_years = ['All'] + sorted(df['Year'].unique().tolist())
selected_year = st.sidebar.selectbox("Select Year", all_years)

# Apply Filters
def apply_filters(data):
    filtered_data = data.copy()
    
    # Date range filter
    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered_data = filtered_data[
            (filtered_data['Order Date'].dt.date >= start_date) &
            (filtered_data['Order Date'].dt.date <= end_date)
        ]
    
    # Category filter
    if selected_category != 'All':
        filtered_data = filtered_data[filtered_data['Category'] == selected_category]
    
    # Region filter
    if selected_region != 'All':
        filtered_data = filtered_data[filtered_data['Region'] == selected_region]
    
    # Segment filter
    if selected_segment != 'All':
        filtered_data = filtered_data[filtered_data['Segment'] == selected_segment]
    
    # Ship mode filter
    if selected_ship_mode != 'All':
        filtered_data = filtered_data[filtered_data['Ship Mode'] == selected_ship_mode]
    
    # Year filter
    if selected_year != 'All':
        filtered_data = filtered_data[filtered_data['Year'] == int(selected_year)]
    
    return filtered_data

filtered_df = apply_filters(df)

# -------------------------
# Data Overview in Sidebar
# -------------------------
st.sidebar.header("📈 Data Overview")
st.sidebar.write(f"**Total Records:** {len(filtered_df):,}")
st.sidebar.write(f"**Total Sales:** ${filtered_df['Sales'].sum():,.2f}")
st.sidebar.write(f"**Avg Order Value:** ${filtered_df['Sales'].mean():.2f}")
st.sidebar.write(f"**Unique Customers:** {filtered_df['Customer ID'].nunique():,}")

# -------------------------
# Main Dashboard Layout
# -------------------------

# Row 1: KPIs
st.subheader("📊 Key Performance Indicators")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    total_sales = filtered_df['Sales'].sum()
    st.metric("Total Sales", f"${total_sales:,.2f}")
    
with col2:
    total_orders = len(filtered_df)
    st.metric("Total Orders", f"{total_orders:,}")
    
with col3:
    avg_order_value = filtered_df['Sales'].mean()
    st.metric("Avg Order Value", f"${avg_order_value:.2f}")
    
with col4:
    unique_customers = filtered_df['Customer ID'].nunique()
    st.metric("Unique Customers", f"{unique_customers:,}")
    
with col5:
    if len(filtered_df) > 0:
        sales_growth = ((filtered_df['Sales'].sum() - df['Sales'].sum()) / df['Sales'].sum()) * 100
        st.metric("Sales vs Total", f"{sales_growth:.1f}%")

# Row 2: Sales Trend and Category Distribution
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Sales Trend")
    monthly_sales = filtered_df.groupby('Year-Month')['Sales'].sum().reset_index()
    monthly_sales['Year-Month'] = pd.to_datetime(monthly_sales['Year-Month'] + '-01')
    monthly_sales = monthly_sales.sort_values('Year-Month')
    
    fig_trend = px.line(
        monthly_sales, x='Year-Month', y='Sales',
        title="Monthly Sales Trend",
        markers=True
    )
    fig_trend.update_layout(height=400)
    st.plotly_chart(fig_trend, use_container_width=True)

with col2:
    st.subheader("📦 Sales by Category")
    category_sales = filtered_df.groupby('Category')['Sales'].sum().reset_index()
    
    fig_category = px.pie(
        category_sales, values='Sales', names='Category',
        title="Category Distribution"
    )
    fig_category.update_layout(height=400)
    st.plotly_chart(fig_category, use_container_width=True)

# Row 3: Regional and Segment Analysis
col1, col2 = st.columns(2)

with col1:
    st.subheader("🌍 Regional Performance")
    region_sales = filtered_df.groupby('Region')['Sales'].sum().reset_index()
    region_sales = region_sales.sort_values('Sales', ascending=False)
    
    fig_region = px.bar(
        region_sales, x='Region', y='Sales',
        title="Sales by Region",
        color='Sales',
        color_continuous_scale='viridis'
    )
    fig_region.update_layout(height=400)
    st.plotly_chart(fig_region, use_container_width=True)

with col2:
    st.subheader("👥 Segment Analysis")
    segment_sales = filtered_df.groupby('Segment')['Sales'].sum().reset_index()
    
    fig_segment = px.pie(
        segment_sales, values='Sales', names='Segment',
        title="Sales by Segment"
    )
    fig_segment.update_layout(height=400)
    st.plotly_chart(fig_segment, use_container_width=True)

# Row 4: Top Products and Sub-Categories
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏆 Top 10 Products")
    top_products = filtered_df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False).head(10).reset_index()
    
    fig_products = px.bar(
        top_products, x='Sales', y='Product Name',
        title="Top Products by Sales",
        orientation='h',
        color='Sales',
        color_continuous_scale='plasma'
    )
    fig_products.update_layout(height=400, yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_products, use_container_width=True)

with col2:
    st.subheader("📦 Top Sub-Categories")
    top_subcategories = filtered_df.groupby('Sub-Category')['Sales'].sum().sort_values(ascending=False).head(10).reset_index()
    
    fig_subcategories = px.bar(
        top_subcategories, x='Sales', y='Sub-Category',
        title="Top Sub-Categories by Sales",
        orientation='h',
        color='Sales',
        color_continuous_scale='viridis'
    )
    fig_subcategories.update_layout(height=400, yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_subcategories, use_container_width=True)

# Row 5: Heatmap and Ship Mode Analysis
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔥 Sales Heatmap")
    heatmap_data = filtered_df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
    heatmap_pivot = heatmap_data.pivot(index='Month', columns='Year', values='Sales')
    
    fig_heatmap = px.imshow(
        heatmap_pivot,
        title="Sales Heatmap by Month and Year",
        color_continuous_scale='viridis',
        aspect='auto'
    )
    fig_heatmap.update_layout(height=400)
    st.plotly_chart(fig_heatmap, use_container_width=True)

with col2:
    st.subheader("🚚 Ship Mode Analysis")
    ship_mode_sales = filtered_df.groupby('Ship Mode')['Sales'].sum().reset_index()
    ship_mode_sales = ship_mode_sales.sort_values('Sales', ascending=False)
    
    fig_ship = px.bar(
        ship_mode_sales, x='Ship Mode', y='Sales',
        title="Sales by Ship Mode",
        color='Sales',
        color_continuous_scale='viridis'
    )
    fig_ship.update_layout(height=400)
    st.plotly_chart(fig_ship, use_container_width=True)

# Row 6: Drill-down Analysis
st.subheader("🔍 Drill-down Analysis")

# Drill-down selector
drill_options = ['Category → Sub-Category', 'Region → State', 'Segment → Category']
selected_drill = st.selectbox("Select Drill-down Analysis", drill_options)

if selected_drill == 'Category → Sub-Category':
    drill_data = filtered_df.groupby(['Category', 'Sub-Category'])['Sales'].sum().reset_index()
    drill_data = drill_data.sort_values('Sales', ascending=False)
    
    fig_drill = px.treemap(
        drill_data, path=['Category', 'Sub-Category'], values='Sales',
        title="Category → Sub-Category Drill-down",
        color='Sales',
        color_continuous_scale='viridis'
    )
    st.plotly_chart(fig_drill, use_container_width=True)

elif selected_drill == 'Region → State':
    drill_data = filtered_df.groupby(['Region', 'State'])['Sales'].sum().reset_index()
    drill_data = drill_data.sort_values('Sales', ascending=False)
    
    fig_drill = px.treemap(
        drill_data, path=['Region', 'State'], values='Sales',
        title="Region → State Drill-down",
        color='Sales',
        color_continuous_scale='plasma'
    )
    st.plotly_chart(fig_drill, use_container_width=True)

elif selected_drill == 'Segment → Category':
    drill_data = filtered_df.groupby(['Segment', 'Category'])['Sales'].sum().reset_index()
    drill_data = drill_data.sort_values('Sales', ascending=False)
    
    fig_drill = px.treemap(
        drill_data, path=['Segment', 'Category'], values='Sales',
        title="Segment → Category Drill-down",
        color='Sales',
        color_continuous_scale='viridis'
    )
    st.plotly_chart(fig_drill, use_container_width=True)

# Row 7: Data Table
st.subheader("📋 Detailed Data View")
if st.checkbox("Show Filtered Data Table"):
    st.dataframe(
        filtered_df[['Order Date', 'Category', 'Sub-Category', 'Product Name', 'Region', 'Segment', 'Sales']].head(100),
        use_container_width=True
    )

# -------------------------
# Export Options
# -------------------------
st.sidebar.header("💾 Export Options")
if st.sidebar.button("Export Filtered Data"):
    csv = filtered_df.to_csv(index=False)
    st.sidebar.download_button(
        label="Download CSV",
        data=csv,
        file_name=f"filtered_sales_data_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

# -------------------------
# Reset Filters
# -------------------------
if st.sidebar.button("🔄 Reset All Filters"):
    st.rerun()
