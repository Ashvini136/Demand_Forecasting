import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from functions import (

 prepare_features, generate_forecasts, load_model_and_metadata
)
from preprocessing import load_and_clean_data,handle_outliers,normalize_features,detect_and_handle_anomalies
from datetime import timedelta


st.set_page_config(page_title="Demand Forecasting", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for styling
st.markdown("""
    <style>
    /* Light orange overall background */
    [data-testid="stAppViewContainer"] {
        background-color: #fff3e0;
    }

    /* Main section background */
    main {
        background-color: #fff8e1;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    /* Button styling */
    .stButton > button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: bold;
        width: 100%;
        margin-bottom: 10px;
        border: 1px solid #388e3c;
    }

    .stButton > button:hover {
        background-color: #45a049;
        border-color: #2e7d32;
    }

    /* Select box styling */
    div[data-testid="stSelectbox"] {
        background-color: #ffffff;
        border: 1px solid #d0e3ff;
        border-radius: 8px;
        padding: 5px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    /* Highlighted Forecast Period selectbox */
    div[data-testid="stSelectbox"][id*="forecast_period"] {
        background-color: #fff7e6;
        border: 3px solid #ff9100;
        border-radius: 8px;
        padding: 10px;
        font-size: 18px;
        width: 100%;
        height: 60px;
        box-shadow: 0 0 8px rgba(255, 145, 0, 0.3);
        transition: all 0.3s ease;
    }

    div[data-testid="stSelectbox"][id*="forecast_period"] select {
        font-weight: bold;
        color: #2c3e50;
    }

    div[data-testid="stSelectbox"][id*="forecast_period"]:hover {
        box-shadow: 0 0 12px rgba(255, 145, 0, 0.5);
    }

    /* Highlighted title */
    h1 {
        color: #2c3e50;
        font-family: 'Arial', sans-serif;
        background-color: #ffe0b2;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border: 2px solid #ffca28;
    }

    h2, h3 {
        color: #2c3e50;
        font-family: 'Arial', sans-serif;
    }

    /* Sidebar background */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e0e0e0;
        padding: 10px;
    }

    /* Metric cards styling */
    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #ddd;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 10px;
        text-align: center;
    }

    /* Table styling with borders and background effect */
    .stDataFrame {
        border: 2px solid #d0d0d0;
        border-radius: 8px;
        background: linear-gradient(180deg, #ffffff 0%, #f5f5f5 100%);
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        padding: 10px;
    }

    /* Table header styling */
    .stDataFrame th {
        background-color: #ffe0b2;
        color: #2c3e50;
        font-weight: bold;
        border-bottom: 2px solid #d0d0d0;
        padding: 8px;
    }

    /* Table cell styling */
    .stDataFrame td {
        border: 1px solid #e0e0e0;
        padding: 8px;
        background-color: #ffffff;
    }

    /* Plotly chart container */
    .element-container:has(div.js-plotly-plot) {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 10px;
        background-color: #fff;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar with company logo and analysis buttons
with st.sidebar:
    # # st.image("company.png")
    # st.markdown("<h3 style='text-align: center;'>Demand Forecasting</h3>", unsafe_allow_html=True)
    # st.write("Explore demand forecasts and analyze data using the options below.")
    
    # Analysis buttons
    st.markdown("### 📊 Analysis Tools")
    show_summary = st.button("Summary Statistics", key="summary_button")
    show_correlation = st.button("Correlation Analysis", key="correlation_button")
    show_distribution = st.button("Data Distribution", key="distribution_button")
    show_anomalies = st.button("View Detected Anomalies", key="anomalies_button")

# Title with emoji and styled header
st.markdown("<h1>📊 Demand Forecasting</h1>", unsafe_allow_html=True)

# File upload
uploaded_file = "data/final.csv"

if uploaded_file is not None:
    # Load and preprocess data
    df = pd.read_csv(uploaded_file)
    
    # Add filtering options with improved layout
    st.markdown("<h2 style='margin-top: 20px;'>🔍 Filter Data</h2>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    
    with col1:
        store_options = sorted(df['store'].unique().tolist())+['All']
        selected_store = st.selectbox("Select Store", store_options, help="Choose a store to filter the data.")
    
    with col2:
        category_options = sorted(df['category'].unique().tolist())
        selected_category = st.selectbox("Select Product Category", category_options, help="Choose a product category.")
    
    # Apply store and category filters for product selection
    filtered_for_products = df.copy()
    if selected_store != 'All':
        filtered_for_products = filtered_for_products[filtered_for_products['store'] == selected_store]
    if selected_category != 'All':
        filtered_for_products = filtered_for_products[filtered_for_products['category'] == selected_category]
    
    with col3:
        product_options = sorted(filtered_for_products['product_name'].unique().tolist())
        selected_product = st.selectbox("Select Product", product_options, help="Choose a specific product.")
    
    # Apply all filters to the main DataFrame
    filtered_df = df.copy()
    if selected_store != 'All':
        filtered_df = filtered_df[filtered_df['store'] == selected_store]
    if selected_category != 'All':
        filtered_df = filtered_df[filtered_df['category'] == selected_category]
    if selected_product != 'All':
        filtered_df = filtered_df[filtered_df['product_name'] == selected_product]
    
    # Check if filtered data is empty
    if filtered_df.empty:
        st.error("🚫 No data available for the selected filters. Please adjust your selections.")
    else:
        # Load pre-trained model for the selected product
        if selected_product != 'All':
            try:
                best_model, scaler, numerical_features = load_model_and_metadata(selected_product)
                best_model_name = best_model[0]
                st.markdown(f"<div class='metric-card'>✅ Loaded pre-trained model for product <b>{selected_product}</b>: {best_model_name}</div>", unsafe_allow_html=True)
            except FileNotFoundError as e:
                st.error(f"❌ {str(e)}")
                st.stop()
        else:
            st.error("⚠️ Please select a specific product to load a pre-trained model.")
            st.stop()
        
        # Handle outliers
        numerical_columns = filtered_df.select_dtypes(include=['int64', 'float64']).columns
        filtered_df = handle_outliers(filtered_df, numerical_columns)
        
        # Check if data is still available after removing outliers
        if filtered_df.empty:
            st.error("🚫 No data available after removing outliers. Please adjust your filters or dataset.")
            st.stop()
        
        # Normalize features
        filtered_df, _ = normalize_features(filtered_df, numerical_columns, target_column='quantity', scaler=scaler)
        
        # Detect and handle anomalies
        filtered_df = detect_and_handle_anomalies(filtered_df, numerical_columns)
        
        # Prepare features
        filtered_df, numerical_features = prepare_features(filtered_df)
        
        # Sidebar analysis: Summary Statistics
        if show_summary:
            st.markdown("<h2>📋 Summary Statistics</h2>", unsafe_allow_html=True)
            st.write("Summary of numerical columns in the filtered data:")
            st.dataframe(filtered_df[numerical_columns].describe().style.format("{:.2f}"), use_container_width=True)
        
        # Sidebar analysis: Correlation Analysis
        if show_correlation:
            st.markdown("<h2>🔗 Correlation Analysis</h2>", unsafe_allow_html=True)
            pass
            # corr_matrix = filtered_df[numerical_columns].corr()
            # fig = px.heatmap(corr_matrix, text_auto=True, color_continuous_scale='RdBu_r', 
            #                 title="Correlation Matrix of Numerical Features")
            # st.plotly_chart(fig, use_container_width=True)
        
        # Sidebar analysis: Data Distribution
        if show_distribution:
            st.markdown("<h2>📈 Data Distribution</h2>", unsafe_allow_html=True)
            pass
            # for col in numerical_columns:
            #     fig = px.histogram(filtered_df, x=col, nbins=30, title=f"Distribution of {col}")
            #     st.plotly_chart(fig, use_container_width=True)
        
        # Sidebar analysis: Detected Anomalies
        if show_anomalies:
            st.markdown("<h2>🕵️‍♂️ Detected Anomalies</h2>", unsafe_allow_html=True)
            anomalies = filtered_df[filtered_df['is_anomaly'] == 1]
            st.markdown(f"<div class='metric-card'>Number of anomalies detected: {len(anomalies)}</div>", unsafe_allow_html=True)
            if not anomalies.empty:
                st.dataframe(anomalies, use_container_width=True)
            else:
                st.info("No anomalies detected in the filtered data.")
        
        # Generate forecasts
        st.markdown("<h2 style='margin-top: 20px;'>📈 Demand Forecast</h2>", unsafe_allow_html=True)
        forecast_periods = {
            # '...': 0,  # Placeholder option
            'Daily': 7,
            'Weekly': 28,
            'Monthly': 90,
            'Yearly': 365
        }
        
        period = st.selectbox("Select Forecast Period", list(forecast_periods.keys()), index=0, key="forecast_period", help="Choose the forecasting horizon.")
        
        if period != '...':
            # Prepare features for forecasting
            X = filtered_df[numerical_features + [col for col in filtered_df.columns if col.startswith(('seasonality_', 'weather_', 'day_of_week_name_'))]]
            X = X.drop('quantity', axis=1, errors='ignore')
            
            forecasts = generate_forecasts(best_model[1], best_model[0], X, forecast_periods[period])
            
            # Create forecast DataFrame
            forecast_dates = pd.date_range(start=filtered_df['date'].max() + pd.Timedelta(days=1), 
                                        periods=forecast_periods[period])
            forecast_df = pd.DataFrame({
                'Date': forecast_dates,
                'Forecasted Quantity': forecasts
            })
            
            # Filter historical data based on the selected period
            latest_date = filtered_df['date'].max()
            if period in ['Daily', 'Weekly']:
                cutoff_date = latest_date - timedelta(days=30)
                historical_label = "Historical (Last 30 Days)"
            elif period == 'Monthly':
                cutoff_date = latest_date - timedelta(days=90)
                historical_label = "Historical (Last 3 Months)"
            else:
                cutoff_date = latest_date - timedelta(days=3*365)
                historical_label = "Historical (Last 3 Years)"
            
            plot_df = filtered_df[filtered_df['date'] >= cutoff_date]
            
            if plot_df.empty:
                st.warning(f"⚠️ No historical data available in the {historical_label.lower()} for plotting.")
            else:
                # Plot forecasts with filtered historical data
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=plot_df['date'], y=plot_df['quantity'], 
                                      mode='lines', name=historical_label, line=dict(color='#2c3e50')))
                fig.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecasted Quantity'],
                                      mode='lines', name='Forecast', line=dict(color='#e67e22')))
                fig.update_layout(
                    title=f"{period} Demand Forecast for {selected_product}",
                    xaxis_title='Date',
                    yaxis_title='Quantity',
                    template='plotly_white',
                    margin=dict(l=40, r=40, t=80, b=40)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Display forecast table
            st.markdown("<h3>Forecast Results</h3>", unsafe_allow_html=True)
            st.dataframe(forecast_df.style.format({'Forecasted Quantity': '{:.2f}'}), use_container_width=True)

else:
    st.info("📂 Please upload a CSV file to begin.")