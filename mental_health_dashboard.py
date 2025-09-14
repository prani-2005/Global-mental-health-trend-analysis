import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.api import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from keras.models import Sequential
from keras.layers import LSTM, Dense

# Set page configuration
st.set_page_config(
    page_title="Global Mental Health Trends",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #3366ff;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #6699ff;
        margin-bottom: 1rem;
    }
    .insight-box {
        background-color: #e0f7ff !important;  /* Light cyan background */
        color: #000000 !important;             /* Force black text */
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .recommendation-box {
        background-color: #cceeff !important;  /* Light blue */
        color: #000000 !important;             /* Force black text */
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #3366ff !important;
    }
    .metric-container {
        display: flex;
        justify-content: space-between;
    }
    .stMetric {
    background-color: #1e1e1e !important; /* Dark gray for dark mode */
    color: #ffffff !important;           /* White text */
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(255,255,255,0.1);
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)

# Title and introduction
st.markdown("<h1 class='main-header'>Global Mental Health Trends Analysis</h1>", unsafe_allow_html=True)

st.markdown("""
This dashboard provides insights into mental health trends across the globe, focusing on depression prevalence
and its correlation with socioeconomic factors. It also offers forecasts and recommendations for policymakers
and healthcare providers.
""")

# Function to load data
@st.cache_data
def load_data():
    try:
        # For demo, you can replace this with your actual file name
        df = pd.read_csv("global_mental_health_dataset_1GB.csv")
        df.columns = df.columns.str.strip().str.replace(" ", "_")  # Normalize column names
        return df
    except FileNotFoundError:
        # Provide sample data for demonstration
        years = list(range(2000, 2024))
        countries = ['USA', 'India', 'China', 'UK', 'Brazil', 'Nigeria', 'Japan', 'Australia', 'Germany', 'South Africa']
        
        # Generate sample data
        data = []
        for country in countries:
            for year in years:
                # Simulate depression prevalence with an increasing trend and some randomness
                base_depression = 0.1 + (year - 2000) * 0.002
                depression = base_depression + np.random.normal(0, 0.02)
                depression = max(0.05, min(0.5, depression))  # Keep within reasonable bounds
                
                # Simulate GDP based on country and with an increasing trend
                country_factor = {'USA': 5, 'India': 2, 'China': 3, 'UK': 4, 'Brazil': 2.5, 
                                 'Nigeria': 1.5, 'Japan': 4.5, 'Australia': 4, 'Germany': 4.5, 'South Africa': 2}.get(country, 3)
                gdp = country_factor * 10000 * (1 + (year - 2000) * 0.03) * (1 + np.random.normal(0, 0.05))
                
                # Simulate Unemployment_rate
                unemployment = 5 + np.random.normal(0, 2)
                unemployment = max(1, min(15, unemployment))
                
                # Add some correlation between mental health and socioeconomic factors
                if gdp < 20000:
                    depression += 0.05
                if unemployment > 10:
                    depression += 0.03
                    
                # Add region/continent information
                region_mapping = {
                    'USA': 'North America', 'India': 'Asia', 'China': 'Asia', 'UK': 'Europe',
                    'Brazil': 'South America', 'Nigeria': 'Africa', 'Japan': 'Asia',
                    'Australia': 'Oceania', 'Germany': 'Europe', 'South Africa': 'Africa'
                }
                
                data.append({
                    'Country': country,
                    'Year': year,
                    'Region': region_mapping.get(country, 'Other'),
                    'Depression_Prevalence': depression,
                    'GDP_per_capita': gdp,
                    'Unemployment_rate': unemployment,
                    'Mental_Health_Budget_Percentage': np.random.uniform(0.5, 5.0),
                    'Healthcare_expenditure': np.random.uniform(30, 95),
                    'Suicide_Rate': np.random.uniform(5, 20) * depression
                })
                
        return pd.DataFrame(data)

# Load data
df = load_data()

# Add sidebar with filtering options
st.sidebar.markdown("<h2>Filters</h2>", unsafe_allow_html=True)

# Year range filter
year_range = st.sidebar.slider(
    "Select Year Range",
    min_value=min(df['Year']),
    max_value=max(df['Year']),
    value=(min(df['Year']), max(df['Year']))
)

# Country multiselect filter
# Country multiselect filter
available_countries = sorted(df['Country'].unique())

# Check if default countries exist in available_countries
default_countries = [country for country in ["USA", "India", "China"] if country in available_countries]

# If none of the default countries exist, use the first available country
if not default_countries and available_countries:
    default_countries = [available_countries[0]]

selected_countries = st.sidebar.multiselect(
    "Select Countries",
    options=available_countries,
    default=default_countries if default_countries else None
)
# Region filter
available_regions = sorted(df['Region'].unique())
selected_regions = st.sidebar.multiselect(
    "Select Regions",
    options=available_regions,
    default=available_regions
)

# Filter data based on selections
filtered_df = df[
    (df['Year'] >= year_range[0]) & 
    (df['Year'] <= year_range[1]) &
    (df['Country'].isin(selected_countries) if selected_countries else True) &
    (df['Region'].isin(selected_regions) if selected_regions else True)
]

# Check if filtered data is empty
if filtered_df.empty:
    st.warning("No data available with the selected filters. Please adjust your selection.")
else:
    # Dashboard tabs
    tabs = st.tabs(["Overview", "Country Analysis", "Trend Analysis", "Predictions", "Recommendations"])
    
    # Tab 1: Overview
    with tabs[0]:
        st.markdown("<h2 class='sub-header'>Global Overview</h2>", unsafe_allow_html=True)
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        avg_depression = filtered_df['Depression_Prevalence'].mean() * 100
        max_depression_country = filtered_df.groupby('Country')['Depression_Prevalence'].mean().idxmax()
        min_depression_country = filtered_df.groupby('Country')['Depression_Prevalence'].mean().idxmin()
        avg_health_budget = filtered_df['Mental_Health_Budget_Percentage'].mean()

        
        col1.metric("Avg. Depression Prevalence", f"{avg_depression:.2f}%", 
                  f"{'+' if avg_depression > 10 else ''}{avg_depression - 10:.2f}%" if avg_depression != 10 else "0%")
        col2.metric("Highest Prevalence", max_depression_country)
        col3.metric("Lowest Prevalence", min_depression_country)
        col4.metric("Avg. Mental Health Budget", f"{avg_health_budget:.2f}%")
        
        # Global map of depression prevalence
        st.markdown("<h3>Depression Prevalence by Country</h3>", unsafe_allow_html=True)
        
        # Get the most recent year data for each country
        map_df = filtered_df.sort_values('Year').groupby('Country').last().reset_index()
        
        # Create choropleth map
        fig = px.choropleth(
            map_df,
            locations="Country",
            locationmode="country names",
            color="Depression_Prevalence",
            hover_name="Country",
            color_continuous_scale="RdBu_r",
            range_color=[0, map_df['Depression_Prevalence'].max()],
            title="Depression Prevalence by Country (Latest Year)",
            labels={"Depression_Prevalence": "Depression Rate"}
        )
        
        fig.update_layout(
            margin=dict(l=0, r=0, t=50, b=0),
            coloraxis_colorbar=dict(title="Prevalence", tickformat=".0%")
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Correlation matrix
        st.markdown("<h3>Correlation Between Mental Health and Socioeconomic Factors</h3>", unsafe_allow_html=True)
        correlation_cols = ['GDP_per_capita', 'Unemployment_rate', 'Mental_Health_Budget_Percentage',
                             'Healthcare_expenditure']

        
        corr_matrix = filtered_df[correlation_cols].corr()
        
        fig = px.imshow(
            corr_matrix,
            x=correlation_cols,
            y=correlation_cols,
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1,
            text_auto=True
        )
        
        fig.update_layout(
            title="Correlation Heatmap",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display insights
        st.markdown("<div class='insight-box'>", unsafe_allow_html=True)
        st.markdown("#### Key Insights")
        st.markdown("""
        - Countries with lower GDP_per_capita tend to have higher depression prevalence
        - Higher Unemployment_rates correlate with increased depression rates
        - Increased mental health budget is associated with better healthcare access
        - There's significant regional variation in depression prevalence
        </div>
        """, unsafe_allow_html=True)
    
    # Tab 2: Country Analysis
    with tabs[1]:
        st.markdown("<h2 class='sub-header'>Country-Specific Analysis</h2>", unsafe_allow_html=True)
        
        # Country selection for detailed analysis
        country_for_analysis = st.selectbox(
            "Select a country for detailed analysis",
            options=sorted(filtered_df['Country'].unique()),
            index=0
        )
        
        # Filter data for selected country
        country_data = filtered_df[filtered_df['Country'] == country_for_analysis].sort_values('Year')
        
        if not country_data.empty:
            # Country metrics
            col1, col2, col3 = st.columns(3)
            
            latest_year = country_data['Year'].max()
            latest_data = country_data[country_data['Year'] == latest_year].iloc[0]
            
            col1.metric(
                "Depression Prevalence", 
                f"{latest_data['Depression_Prevalence']*100:.2f}%",
                f"{(latest_data['Depression_Prevalence'] - country_data[country_data['Year'] == latest_year-1]['Depression_Prevalence'].values[0])*100:.2f}%" 
                if latest_year > country_data['Year'].min() else None
            )
            
            col2.metric(
                "GDP_per_capita", 
                f"${latest_data['GDP_per_capita']:,.0f}",
                f"{(latest_data['GDP_per_capita'] / country_data[country_data['Year'] == latest_year-1]['GDP_per_capita'].values[0] - 1)*100:.1f}%"
                if latest_year > country_data['Year'].min() else None
            )
            
            col3.metric(
                label="Mental Health Budget",
                value= f"{latest_data['Mental_Health_Budget_Percentage']:.2f}%",
                delta=f"{(latest_data['Mental_Health_Budget_Percentage'] - country_data[country_data['Year'] == latest_year-1]['Mental_Health_Budget_Percentage'].values[0]):.2f}%",
                delta_color="normal"
            )
            
            # Depression trend over time
            st.markdown("<h3>Depression Prevalence Trend</h3>", unsafe_allow_html=True)
            
            fig = px.line(
                country_data,
                x='Year',
                y='Depression_Prevalence',
                title=f"Depression Prevalence in {country_for_analysis} (2000-{latest_year})",
                labels={"Depression_Prevalence": "Depression Rate", "Year": "Year"}
            )
            
            fig.update_layout(
                xaxis=dict(tickmode='linear'),
                yaxis=dict(tickformat=".0%"),
                hovermode="x unified"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Socioeconomic factors vs Depression
            st.markdown("<h3>Socioeconomic Factors vs Depression</h3>", unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            # GDP vs Depression
            fig1 = px.scatter(
                country_data,
                x='GDP_per_capita',
                y='Depression_Prevalence',
                size='Year',
                color='Year',
                hover_name='Year',
                title=f"GDP vs Depression in {country_for_analysis}",
                labels={"Depression_Prevalence": "Depression Rate", "GDP_per_capita": "GDP_per_capita ($)", "Year": "Year"}
            )
            
            fig1.update_layout(
                yaxis=dict(tickformat=".0%"),
                coloraxis_colorbar=dict(title="Year")
            )
            
            col1.plotly_chart(fig1, use_container_width=True)
            
            # Unemployment vs Depression
            fig2 = px.scatter(
                country_data,
                x='Unemployment_rate',
                y='Depression_Prevalence',
                size='Year',
                color='Year',
                hover_name='Year',
                title=f"Unemployment vs Depression in {country_for_analysis}",
                labels={"Depression_Prevalence": "Depression Rate", "Unemployment_rate": "Unemployment_rate (%)", "Year": "Year"}
            )
            
            fig2.update_layout(
                yaxis=dict(tickformat=".0%"),
                coloraxis_colorbar=dict(title="Year")
            )
            
            col2.plotly_chart(fig2, use_container_width=True)
            
            # Country-specific insights
            st.markdown("<div class='insight-box'>", unsafe_allow_html=True)
            st.markdown(f"#### Insights for {country_for_analysis}")
            
            # Generate some insights based on the data
            recent_data = country_data.sort_values('Year').tail(5)
            depression_trend = recent_data['Depression_Prevalence'].diff().mean()
            gdp_correlation = country_data[['Depression_Prevalence', 'GDP_per_capita']].corr().iloc[0, 1]
            unemployment_correlation = country_data[['Depression_Prevalence', 'Unemployment_rate']].corr().iloc[0, 1]
            budget_trend = recent_data['Mental_Health_Budget_Percentage'].diff().mean()
            insights = []
            
            if depression_trend > 0:
                insights.append(f"Depression prevalence has been *increasing* in {country_for_analysis} over the past 5 years by approximately {depression_trend*100:.2f}% per year.")
            elif depression_trend < 0:
                insights.append(f"Depression prevalence has been *decreasing* in {country_for_analysis} over the past 5 years by approximately {-depression_trend*100:.2f}% per year.")
            else:
                insights.append(f"Depression prevalence has remained *relatively stable* in {country_for_analysis} over the past 5 years.")
                
            if abs(gdp_correlation) > 0.3:
                relationship = "positive" if gdp_correlation > 0 else "negative"
                insights.append(f"There is a *{relationship} correlation* (r={gdp_correlation:.2f}) between GDP_per_capita and depression prevalence.")
                
            if abs(unemployment_correlation) > 0.3:
                relationship = "positive" if unemployment_correlation > 0 else "negative"
                insights.append(f"There is a *{relationship} correlation* (r={unemployment_correlation:.2f}) between Unemployment_rate and depression prevalence.")
                
            if budget_trend > 0:
                insights.append(f"Mental health budget allocation has been *increasing* by approximately {budget_trend:.2f}% per year.")
            elif budget_trend < 0:
                insights.append(f"Mental health budget allocation has been *decreasing* by approximately {-budget_trend:.2f}% per year.")
                
            for insight in insights:
                st.markdown(f"- {insight}")
                
            st.markdown("</div>", unsafe_allow_html=True)
    
    # Tab 3: Trend Analysis
    with tabs[2]:
        st.markdown("<h2 class='sub-header'>Trend Analysis</h2>", unsafe_allow_html=True)
        
        # Global trends over time
        st.markdown("<h3>Global Depression Trends by Region</h3>", unsafe_allow_html=True)
        
        # Region trends
        region_data = filtered_df.groupby(['Region', 'Year'])['Depression_Prevalence'].mean().reset_index()
        
        fig = px.line(
            region_data,
            x='Year',
            y='Depression_Prevalence',
            color='Region',
            title="Depression Prevalence by Region Over Time",
            labels={"Depression_Prevalence": "Depression Rate", "Year": "Year"}
        )
        
        fig.update_layout(
            xaxis=dict(tickmode='linear'),
            yaxis=dict(tickformat=".0%"),
            hovermode="x unified"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Decomposition analysis
        st.markdown("<h3>Time Series Decomposition</h3>", unsafe_allow_html=True)
        
        # Country selection for decomposition
        decomposition_country = st.selectbox(
            "Select a country for time series decomposition",
            options=sorted(filtered_df['Country'].unique()),
            index=0,
            key="decomposition_country"
        )
        
        country_ts_data = filtered_df[filtered_df['Country'] == decomposition_country].sort_values('Year')
        
        if len(country_ts_data) >= 10:  # Need sufficient data for decomposition
            # Setting up time series
            ts = country_ts_data.set_index('Year')['Depression_Prevalence']
            
            # STL Decomposition
            try:
                stl = STL(ts, seasonal=5, period=12)
                res = stl.fit()
                
                # Create decomposition plot
                fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 8))
                
                ax1.plot(ts.index, ts.values)
                ax1.set_title('Original Time Series')
                
                ax2.plot(ts.index, res.trend)
                ax2.set_title('Trend Component')
                
                ax3.plot(ts.index, res.seasonal)
                ax3.set_title('Seasonal Component')
                
                ax4.plot(ts.index, res.resid)
                ax4.set_title('Residual Component')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Provide insights on decomposition
                st.markdown("<div class='insight-box'>", unsafe_allow_html=True)
                st.markdown(f"#### Time Series Decomposition Insights for {decomposition_country}")
                
                # Generate insights based on decomposition
                trend_change = res.trend.iloc[-1] - res.trend.iloc[0]
                seasonality_importance = res.seasonal.var() / ts.var()
                residual_variance = res.resid.var()
                
                if trend_change > 0:
                    st.markdown(f"- The *long-term trend* shows an *increase* of {trend_change*100:.2f}% in depression prevalence.")
                else:
                    st.markdown(f"- The *long-term trend* shows a *decrease* of {-trend_change*100:.2f}% in depression prevalence.")
                    
                st.markdown(f"- *Seasonal variations* account for approximately {seasonality_importance*100:.2f}% of the total variance.")
                st.markdown(f"- The *residual variance* is {residual_variance:.6f}, indicating the level of randomness not explained by trend or seasonality.")
                
                st.markdown("</div>", unsafe_allow_html=True)
            except:
                st.warning("Could not perform decomposition analysis. This may be due to insufficient or irregular time series data.")
        else:
            st.warning("Not enough data points for time series decomposition. Please select a country with more years of data.")
            
        # Compare factors across regions
        st.markdown("<h3>Factor Comparison Across Regions</h3>", unsafe_allow_html=True)
        
        factor_options = ['Depression_Prevalence', 'GDP_per_capita', 'Unemployment_rate', 
                         'Mental_Health_Budget_Percentage', 'Healthcare_expenditure', 'Suicide_Rate']
        
        selected_factor = st.selectbox(
            "Select a factor to compare across regions",
            options=factor_options,
            index=0
        )
        
        # Get the latest year data for each region
        latest_region_data = filtered_df.sort_values('Year').groupby(['Region', 'Country']).last().reset_index()
        
        # Calculate region averages
        region_avg = latest_region_data.groupby('Region')[selected_factor].mean().reset_index()
        
        fig = px.bar(
            region_avg,
            x='Region',
            y=selected_factor,
            title=f"{selected_factor.replace('_', ' ')} by Region (Latest Year)",
            color='Region'
        )
        
        if selected_factor == 'Depression_Prevalence':
            fig.update_layout(yaxis=dict(tickformat=".0%"))
            
        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 4: Predictions
    with tabs[3]:
        st.markdown("<h2 class='sub-header'>Predictions & Forecasts</h2>", unsafe_allow_html=True)
        
        # Country selection for prediction
        prediction_country = st.selectbox(
            "Select a country for prediction",
            options=sorted(filtered_df['Country'].unique()),
            index=0,
            key="prediction_country"
        )
        
        # Forecast horizon
        forecast_years = st.slider("Forecast Horizon (Years)", min_value=1, max_value=10, value=5)
        
        # Get time series data for the selected country
        country_pred_data = filtered_df[filtered_df['Country'] == prediction_country].sort_values('Year')
        
        if len(country_pred_data) >= 10:  # Need sufficient data for prediction
            ts = country_pred_data.set_index('Year')['Depression_Prevalence']
            
            # Model selection
            model_option = st.radio(
                "Select Forecasting Model",
                options=["ARIMA", "Holt-Winters Exponential Smoothing", "LSTM"],
                horizontal=True
            )
            
            # Create placeholder for model plot
            model_fig_container = st.empty()
            
            # Fit the selected model
            future_years = list(range(max(ts.index) + 1, max(ts.index) + forecast_years + 1))
            
            if model_option == "ARIMA":
                try:
                    model_arima = ARIMA(ts, order=(1, 1, 1))
                    result_arima = model_arima.fit()
                    forecast_arima = result_arima.forecast(steps=forecast_years)
                    
                    # Create figure
                    fig = go.Figure()
                    
                    # Add historical data
                    fig.add_trace(go.Scatter(
                        x=ts.index,
                        y=ts.values,
                        mode='lines+markers',
                        name='Historical Data',
                        line=dict(color='blue')
                    ))
                    
                    # Add forecast
                    fig.add_trace(go.Scatter(
                        x=future_years,
                        y=forecast_arima,
                        mode='lines+markers',
                        name='ARIMA Forecast',
                        line=dict(color='red', dash='dot')
                    ))
                    
                    # Add confidence intervals (approximate)
                    forecast_std = np.std(ts) * np.sqrt(np.arange(1, forecast_years + 1)) * 1.96
                    
                    fig.add_trace(go.Scatter(
                        x=future_years + future_years[::-1],
                        y=list(forecast_arima + forecast_std) + list(forecast_arima - forecast_std)[::-1],
                        fill='toself',
                        fillcolor='rgba(255, 0, 0, 0.1)',
                        line=dict(color='rgba(255, 0, 0, 0)'),
                        name='95% Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title=f"ARIMA Forecast for {prediction_country}",
                        xaxis_title="Year",
                        yaxis_title="Depression Prevalence",
                        yaxis=dict(tickformat=".0%"),
                        hovermode="x unified"
                    )
                    
                    model_fig_container.plotly_chart(fig, use_container_width=True)
                    
                    # Model evaluation
                    st.markdown("<h3>Model Evaluation</h3>", unsafe_allow_html=True)
                    
                    # # Calculate AIC and BIC
                    # aic = result_arima.aic
                    # bic = result_arima.bic
                    
                    # # Display metrics
                    # col1, col2, col3 = st.columns(3)
                    # col1.metric("AIC", f"{aic:.2f}")
                    # col2.metric("BIC", f"{bic:.2f}")
                    col3.metric("Forecast Mean", f"{forecast_arima.mean()*100:.2f}%")
                    
                    # Forecast values
                    st.markdown("<h3>Forecast Values</h3>", unsafe_allow_html=True)
                    
                    forecast_df = pd.DataFrame({
                        'Year': future_years,
                        'Depression_Prevalence': forecast_arima,
                        'Lower_CI': forecast_arima - forecast_std,
                        'Upper_CI': forecast_arima + forecast_std
                    })
                    
                    forecast_df['Depression_Prevalence'] = forecast_df['Depression_Prevalence'].map('{:.2%}'.format)
                    forecast_df['Lower_CI'] = forecast_df['Lower_CI'].map('{:.2%}'.format)
                    forecast_df['Upper_CI'] = forecast_df['Upper_CI'].map('{:.2%}'.format)
                    
                    st.dataframe(forecast_df.set_index('Year'), use_container_width=True)
                    
                except:
                    st.warning("Could not fit ARIMA model. Try selecting a different country with more historical data.")
                    
            elif model_option == "Holt-Winters Exponential Smoothing":
                try:
                    model_hw = ExponentialSmoothing(ts, trend='add', seasonal='add', seasonal_periods=5)
                    result_hw = model_hw.fit()
                    forecast_hw = result_hw.forecast(forecast_years)
                    
                    # Create figure
                    fig = go.Figure()
                    
                    # Add historical data
                    fig.add_trace(go.Scatter(
                        x=ts.index,
                        y=ts.values,
                        mode='lines+markers',
                        name='Historical Data',
                        line=dict(color='blue')
                    ))
                    
                    # Add forecast
                    fig.add_trace(go.Scatter(
                        x=future_years,
                        y=forecast_hw,
                        mode='lines+markers',
                        name='Holt-Winters Forecast',
                        line=dict(color='green', dash='dot')
                    ))
                    
                    # Add confidence intervals (approximate)
                    forecast_std = np.std(ts) * np.sqrt(np.arange(1, forecast_years + 1)) * 1.96
                    
                    fig.add_trace(go.Scatter(
                        x=future_years + future_years[::-1],
                        y=list(forecast_hw + forecast_std) + list(forecast_hw - forecast_std)[::-1],
                        fill='toself',
                        fillcolor='rgba(0, 128, 0, 0.1)',
                        line=dict(color='rgba(0, 128, 0, 0)'),
                        name='95% Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title=f"Holt-Winters Forecast for {prediction_country}",
                        xaxis_title="Year",
                        yaxis_title="Depression Prevalence",
                        yaxis=dict(tickformat=".0%"),
                        hovermode="x unified"
                    )
                    
                    model_fig_container.plotly_chart(fig, use_container_width=True)
                    
                    # Model evaluation
                    st.markdown("<h3>Model Evaluation</h3>", unsafe_allow_html=True)
                    
                    # Calculate metrics
                    sse = result_hw.sse
                    forecast_df = pd.DataFrame({
                        'Year': future_years,
                        'Depression_Prevalence': forecast_hw
                    })
                    
                    # Display metrics
                    col1, col2 = st.columns(2)
                    col1.metric("RMSE", f"{sse:.4f}")
                    col2.metric("Forecast Mean", f"{forecast_hw.mean()*100:.2f}%")
                    
                    # Forecast values
                    st.markdown("<h3>Forecast Values</h3>", unsafe_allow_html=True)
                    forecast_df = pd.DataFrame({
                        'Year': future_years,
                        'Depression_Prevalence': forecast_hw,
                        'Lower_CI': forecast_hw - forecast_std,
                        'Upper_CI': forecast_hw + forecast_std
                    })
                    
                    forecast_df['Depression_Prevalence'] = forecast_df['Depression_Prevalence'].map('{:.2%}'.format)
                    forecast_df['Lower_CI'] = forecast_df['Lower_CI'].map('{:.2%}'.format)
                    forecast_df['Upper_CI'] = forecast_df['Upper_CI'].map('{:.2%}'.format)
                    
                    st.dataframe(forecast_df.set_index('Year'), use_container_width=True)
                    
                except:
                    st.warning("Could not fit Holt-Winters model. Try selecting a different country with more historical data.")
            
            elif model_option == "LSTM":
                try:
                    # Helper to create sequences
                    def create_sequences(data, window_size=2):
                        X, y = [], []
                        for i in range(len(data) - window_size):
                            X.append(data[i:i+window_size])
                            y.append(data[i+window_size])
                        return np.array(X), np.array(y)

                    # 1. Check if time series is valid
                    if ts.isnull().any():
                        st.warning("Data contains missing values. Please choose a country with a clean time series.")
                        st.stop()
                    if len(ts) < 5:
                        st.warning("Not enough historical data to train an LSTM. Try selecting a different country.")
                        st.stop()

                    # 2. Scale the data
                    scaler = MinMaxScaler()
                    ts_values = ts.values.reshape(-1, 1)
                    ts_scaled = scaler.fit_transform(ts_values)

                    # 3. Set a dynamic window size (not too large)
                    window_size = min(5, max(2, len(ts) // 4))

                    # 4. Create sequences
                    X_lstm, y_lstm = create_sequences(ts_scaled, window_size)
                    if len(X_lstm) == 0:
                        st.warning("Not enough data points to form sequences for LSTM.")
                        st.stop()

                    X_lstm = X_lstm.reshape((X_lstm.shape[0], X_lstm.shape[1], 1))

                    # 5. Build and train model
                    model_lstm = Sequential()
                    model_lstm.add(LSTM(20, activation='relu', input_shape=(X_lstm.shape[1], 1)))
                    model_lstm.add(Dense(1))
                    model_lstm.compile(optimizer='adam', loss='mse')
                    model_lstm.fit(X_lstm, y_lstm, epochs=50, verbose=0)

                    # 6. Forecast recursively
                    last_sequence = ts_scaled[-window_size:].reshape(1, window_size, 1)
                    forecast_scaled = []
                    for _ in range(forecast_years):
                        next_val = model_lstm.predict(last_sequence, verbose=0)[0, 0]
                        forecast_scaled.append(next_val)
                        last_sequence = np.append(last_sequence[:, 1:, :], [[[next_val]]], axis=1)

                    # 7. Inverse scaling
                    forecast_lstm = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1)).flatten()

                    # 8. Plot
                    fig = go.Figure()

                    # Historical
                    fig.add_trace(go.Scatter(
                        x=ts.index,
                        y=ts.values,
                        mode='lines+markers',
                        name='Historical Data',
                        line=dict(color='blue')
                    ))

                    # Forecast
                    fig.add_trace(go.Scatter(
                        x=future_years,
                        y=forecast_lstm,
                        mode='lines+markers',
                        name='LSTM Forecast',
                        line=dict(color='purple', dash='dot')
                    ))

                    # Approximate Confidence Interval
                    forecast_std = np.std(ts) * np.sqrt(np.arange(1, forecast_years + 1)) * 1.5
                    fig.add_trace(go.Scatter(
                        x=future_years + future_years[::-1],
                        y=list(forecast_lstm + forecast_std) + list(forecast_lstm - forecast_std)[::-1],
                        fill='toself',
                        fillcolor='rgba(128, 0, 128, 0.1)',
                        line=dict(color='rgba(128, 0, 128, 0)'),
                        name='Approximate Confidence Interval'
                    ))

                    fig.update_layout(
                        title=f"LSTM Forecast for {prediction_country}",
                        xaxis_title="Year",
                        yaxis_title="Depression Prevalence",
                        yaxis=dict(tickformat=".0%"),
                        hovermode="x unified"
                    )
                    model_fig_container.plotly_chart(fig, use_container_width=True)

                    # 9. Forecast Table
                    st.markdown("<h3>Forecast Values</h3>", unsafe_allow_html=True)

                    forecast_df = pd.DataFrame({
                        'Year': future_years,
                        'Depression_Prevalence': forecast_lstm,
                        'Lower_CI': forecast_lstm - forecast_std,
                        'Upper_CI': forecast_lstm + forecast_std
                    })

                    forecast_df['Depression_Prevalence'] = forecast_df['Depression_Prevalence'].map('{:.2%}'.format)
                    forecast_df['Lower_CI'] = forecast_df['Lower_CI'].map('{:.2%}'.format)
                    forecast_df['Upper_CI'] = forecast_df['Upper_CI'].map('{:.2%}'.format)

                    st.dataframe(forecast_df.set_index('Year'), use_container_width=True)

                except Exception as e:
                    st.error(f"Could not fit LSTM model due to: {str(e)}")

            
            # Impact factors
            st.markdown("<h3>Impact of Socioeconomic Factors on Future Mental Health</h3>", unsafe_allow_html=True)
            
            # Create an interactive scenario builder
            st.markdown("#### Scenario Builder")
            st.markdown("Adjust the factors below to see how they might affect future depression prevalence:")
            
            col1, col2 = st.columns(2)
            
            gdp_change = col1.slider(
                "GDP Change (%)",
                min_value=-20.0,
                max_value=20.0,
                value=2.0,
                step=0.5
            )
            
            unemployment_change = col2.slider(
                "Unemployment_rate Change (%)",
                min_value=-10.0,
                max_value=10.0,
                value=0.0,
                step=0.5
            )
            
            col3, col4 = st.columns(2)
            
            budget_change = col3.slider(
                "Mental Health Budget Change (%)",
                min_value=-5.0,
                max_value=15.0,
                value=1.0,
                step=0.5
            )
            
            access_change = col4.slider(
                "Healthcare Access Change (%)",
                min_value=-10.0,
                max_value=20.0,
                value=2.0,
                step=0.5
            )
            
            # Calculate simplified impact
            # This is a simplified model - in a real application, you'd use a trained ML model
            latest_data = country_pred_data.iloc[-1]
            
            # Simple linear approximation of effects based on correlations in the data
            # These weights would ideally come from a trained regression model
            gdp_effect = -0.02 * gdp_change / 100  # Negative correlation
            unemployment_effect = 0.03 * unemployment_change / 100  # Positive correlation
            budget_effect = -0.01 * budget_change / 100  # Negative correlation
            access_effect = -0.015 * access_change / 100  # Negative correlation
            
            # Combined effect
            total_effect = gdp_effect + unemployment_effect + budget_effect + access_effect
            
            # Apply to forecast
            if 'forecast_arima' in locals():
                adjusted_forecast = forecast_arima * (1 + total_effect)
            elif 'forecast_hw' in locals():
                adjusted_forecast = forecast_hw * (1 + total_effect)
            elif 'forecast_lstm' in locals():
                adjusted_forecast = forecast_lstm * (1 + total_effect)
            else:
                # Create a dummy forecast if no model was run
                last_value = ts.iloc[-1]
                trend = (ts.iloc[-1] - ts.iloc[0]) / len(ts)
                adjusted_forecast = np.array([last_value + trend * i for i in range(1, forecast_years + 1)])
            
            # Create comparison chart
            fig = go.Figure()
            
            # Original forecast
            if 'forecast_arima' in locals():
                fig.add_trace(go.Scatter(
                    x=future_years,
                    y=forecast_arima,
                    mode='lines',
                    name='Original Forecast',
                    line=dict(color='blue')
                ))
            elif 'forecast_hw' in locals():
                fig.add_trace(go.Scatter(
                    x=future_years,
                    y=forecast_hw,
                    mode='lines',
                    name='Original Forecast',
                    line=dict(color='blue')
                ))
            elif 'forecast_lstm' in locals():
                fig.add_trace(go.Scatter(
                    x=future_years,
                    y=forecast_lstm,
                    mode='lines',
                    name='Original Forecast',
                    line=dict(color='blue')
                ))
            
            # Adjusted forecast
            fig.add_trace(go.Scatter(
                x=future_years,
                y=adjusted_forecast,
                mode='lines',
                name='Adjusted Forecast',
                line=dict(color='orange')
            ))
            
            fig.update_layout(
                title="Impact of Socioeconomic Changes on Depression Prevalence",
                xaxis_title="Year",
                yaxis_title="Depression Prevalence",
                yaxis=dict(tickformat=".0%"),
                hovermode="x unified"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Effect summary
            st.markdown("<h3>Effect Summary</h3>", unsafe_allow_html=True)
            
            effect_summary = pd.DataFrame({
                'Factor': ['GDP Change', 'Unemployment Change', 'Budget Change', 'Healthcare Access Change', 'Total Effect'],
                'Change (%)': [f"{gdp_change:.1f}%", f"{unemployment_change:.1f}%", f"{budget_change:.1f}%", f"{access_change:.1f}%", "-"],
                'Impact on Depression': [f"{gdp_effect*100:.2f}%", f"{unemployment_effect*100:.2f}%", f"{budget_effect*100:.2f}%", f"{access_effect*100:.2f}%", f"{total_effect*100:.2f}%"]
            })
            
            st.dataframe(effect_summary, use_container_width=True)
            
            # Provide an explanation of the impact
            impact_direction = "increase" if total_effect > 0 else "decrease"
            
            st.markdown(f"""
            Based on the scenario you've created, depression prevalence in {prediction_country} is projected to *{impact_direction} by {abs(total_effect*100):.2f}%* 
            compared to the original forecast. The largest contributing factor appears to be {"GDP Change" if abs(gdp_effect) == max(abs(gdp_effect), abs(unemployment_effect), abs(budget_effect), abs(access_effect)) else "Unemployment Change" if abs(unemployment_effect) == max(abs(gdp_effect), abs(unemployment_effect), abs(budget_effect), abs(access_effect)) else "Budget Change" if abs(budget_effect) == max(abs(gdp_effect), abs(unemployment_effect), abs(budget_effect), abs(access_effect)) else "Healthcare Access Change"}.
            """)
            
        else:
            st.warning("Not enough data points for prediction. Please select a country with more years of data.")
    
    # Tab 5: Recommendations
    with tabs[4]:
        st.markdown("<h2 class='sub-header'>Policy Recommendations</h2>", unsafe_allow_html=True)
        
        # Country selection for recommendations
        rec_country = st.selectbox(
            "Select a country for policy recommendations",
            options=sorted(filtered_df['Country'].unique()),
            index=0,
            key="rec_country"
        )
        
        # Get data for the selected country
        country_rec_data = filtered_df[filtered_df['Country'] == rec_country].sort_values('Year')
        
        if not country_rec_data.empty:
            # Latest data
            latest_data = country_rec_data.iloc[-1]
            
            # Calculate trends and key metrics
            trend_period = 5
            if len(country_rec_data) >= trend_period:
                recent_data = country_rec_data.tail(trend_period)
                
                depression_trend = recent_data['Depression_Prevalence'].diff().mean()
                budget_trend = recent_data['Mental_Health_Budget_Percentage'].diff().mean()
                gdp_trend = recent_data['GDP_per_capita'].diff().mean() / recent_data['GDP_per_capita'].mean()

                # Get regional averages for comparison
                region = latest_data['Region']
                region_data = filtered_df[filtered_df['Region'] == region].sort_values('Year')
                region_latest = region_data.groupby('Country').last().reset_index()
                
                region_avg_depression = region_latest['Depression_Prevalence'].mean()
                region_avg_budget = region_latest['Mental_Health_Budget_Percentage'].mean()
                region_avg_access = region_latest['Healthcare_expenditure'].mean()

                
                # Create recommendation cards
                st.markdown("<h3>Key Insights</h3>", unsafe_allow_html=True)
                
                # Depression status compared to region
                col1, col2, col3 = st.columns(3)
                
                col1.metric(
                    f"Depression vs {region} Avg", 
                    f"{latest_data['Depression_Prevalence']*100:.2f}%", 
                    f"{(latest_data['Depression_Prevalence'] - region_avg_depression)*100:.2f}%"
                )
                
                col2.metric(
                    f"Budget vs {region} Avg", 
                    f"{latest_data['Mental_Health_Budget_Percentage']:.2f}%", 
                    f"{(latest_data['Mental_Health_Budget_Percentage'] - region_avg_budget):.2f}%"
                )
                
                col3.metric(
                    f"Healthcare Access vs {region} Avg", 
                    f"{latest_data['Healthcare_expenditure']:.1f}", 
                    f"{(latest_data['Healthcare_expenditure'] - region_avg_access):.1f}"
                )
                
                # Primary recommendations
                st.markdown("<h3>Policy Recommendations</h3>", unsafe_allow_html=True)
                
                # Generate recommendations based on the country's data
                recommendations = []
                
                # Check depression trend
                if depression_trend > 0:
                    recommendations.append({
                        "title": "Address Rising Depression Rates",
                        "content": f"""
                        <p>Depression prevalence in {rec_country} has been increasing by approximately {depression_trend*100:.2f}% annually over the past {trend_period} years.
                        This upward trend requires immediate attention and targeted interventions.</p>
                        
                        <p><strong>Suggested Actions:</strong></p>
                        <ul>
                            <li>Launch public awareness campaigns targeting mental health stigma</li>
                            <li>Expand access to mental health screening in primary healthcare settings</li>
                            <li>Implement community-based intervention programs in high-risk areas</li>
                            <li>Develop digital mental health support systems for broader reach</li>
                        </ul>
                        """
                    })
                
                # Check budget allocation
                if latest_data['Mental_Health_Budget_Percentage'] < region_avg_budget:
                    recommendations.append({
                        "title": "Increase Mental Health Budget Allocation",
                        "content": f"""
                        <p>{rec_country}'s mental health budget ({latest_data['Mental_Health_Budget_Percentage']:.2f}% of healthcare budget) is below the 
                        {region} average of {region_avg_budget:.2f}%.</p>
                        
                        <p><strong>Suggested Actions:</strong></p>
                        <ul>
                            <li>Gradually increase the mental health budget to at least match regional average</li>
                            <li>Redirect a portion of existing healthcare funds to mental health initiatives</li>
                            <li>Implement cost-effective mental health interventions that show high ROI</li>
                            <li>Develop public-private partnerships to supplement public funding</li>
                        </ul>
                        """
                    })
                
                # Check healthcare access
                if latest_data['Healthcare_expenditure'] < region_avg_access:
                    recommendations.append({
                        "title": "Improve Mental Healthcare Access",
                        "content": f"""
                        <p>{rec_country}'s healthcare access index ({latest_data['Healthcare_expenditure']:.1f}) is below the 
                        {region} average of {region_avg_access:.1f}, potentially limiting mental health service delivery.</p>
                        
                        <p><strong>Suggested Actions:</strong></p>
                        <ul>
                            <li>Train more mental health professionals, especially in underserved areas</li>
                            <li>Integrate mental health services into primary healthcare</li>
                            <li>Implement telemedicine solutions for mental health consultation</li>
                            <li>Reduce cost barriers to mental healthcare through insurance reforms</li>
                        </ul>
                        """
                    })
                
                # Check socioeconomic factors
                if latest_data['Unemployment_rate'] > 8:
                    recommendations.append({
                        "title": "Address Socioeconomic Risk Factors",
                        "content": f"""
                        <p>The high Unemployment_rate in {rec_country} ({latest_data['Unemployment_rate']:.1f}%) may be contributing to mental health issues.
                        Economic factors have strong correlations with depression prevalence.</p>
                        
                        <p><strong>Suggested Actions:</strong></p>
                        <ul>
                            <li>Implement job creation initiatives targeting vulnerable populations</li>
                            <li>Provide mental health support specifically for unemployed individuals</li>
                            <li>Develop financial security programs that reduce economic anxiety</li>
                            <li>Offer vocational training aligned with local job market needs</li>
                        </ul>
                        """
                    })
                
                # If Suicide_Rate is high
                if 'Suicide_Rate' in latest_data and latest_data['Suicide_Rate'] > 15:
                    recommendations.append({
                        "title": "Suicide Prevention Strategy",
                        "content": f"""
                        <p>{rec_country} has a concerning Suicide_Rate ({latest_data['Suicide_Rate']:.1f} per 100,000), indicating the need for
                        targeted prevention strategies.</p>
                        
                        <p><strong>Suggested Actions:</strong></p>
                        <ul>
                            <li>Develop a comprehensive national suicide prevention strategy</li>
                            <li>Restrict access to common means of suicide (context-specific)</li>
                            <li>Establish crisis intervention centers and hotlines</li>
                            <li>Train healthcare workers and community gatekeepers in suicide risk identification</li>
                            <li>Implement evidence-based school programs for young people</li>
                        </ul>
                        """
                    })
                
                # If no specific issues, provide general recommendations
                if not recommendations:
                    recommendations.append({
                        "title": "Maintain and Enhance Current Strategies",
                        "content": f"""
                        <p>{rec_country} is performing relatively well in mental health indicators compared to regional averages,
                        but continued focus is required to further improve outcomes.</p>
                        
                        <p><strong>Suggested Actions:</strong></p>
                        <ul>
                            <li>Monitor mental health trends through regular surveillance</li>
                            <li>Continue investing in mental health awareness and education</li>
                            <li>Evaluate and scale up successful existing interventions</li>
                            <li>Share best practices with other countries in the {region} region</li>
                        </ul>
                        """
                    })
                
                # Display recommendation cards
                for i, rec in enumerate(recommendations):
                    with st.container():
                        st.markdown(f"<div class='recommendation-box'>", unsafe_allow_html=True)
                        st.markdown(f"<h4>{rec['title']}</h4>", unsafe_allow_html=True)
                        st.markdown(rec['content'], unsafe_allow_html=True)
                        st.markdown("</div>", unsafe_allow_html=True)
                
                # Potential impact analysis
                st.markdown("<h3>Potential Impact Analysis</h3>", unsafe_allow_html=True)
                
                # Simple impact model
                baseline_depression = latest_data['Depression_Prevalence']
                budget_impact = -0.005 if 'Increase Mental Health Budget Allocation' in [r['title'] for r in recommendations] else 0
                access_impact = -0.008 if 'Improve Mental Healthcare Access' in [r['title'] for r in recommendations] else 0
                socio_impact = -0.003 if 'Address Socioeconomic Risk Factors' in [r['title'] for r in recommendations] else 0
                
                total_impact = budget_impact + access_impact + socio_impact
                
                # Create impact timeline
                years = list(range(latest_data['Year'] + 1, latest_data['Year'] + 6))
                no_action = [baseline_depression * (1 + 0.01 * i) for i in range(5)]  # Assuming 1% annual increase if no action
                with_action = [baseline_depression * (1 + 0.01 * i + total_impact * min(i, 3)) for i in range(5)]  # Full impact after 3 years
                
                # Plot impact
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=years,
                    y=no_action,
                    mode='lines+markers',
                    name='No Intervention',
                    line=dict(color='red')
                ))
                
                fig.add_trace(go.Scatter(
                    x=years,
                    y=with_action,
                    mode='lines+markers',
                    name='With Recommended Interventions',
                    line=dict(color='green')
                ))
                
                fig.update_layout(
                    title="Projected Impact of Recommendations on Depression Prevalence",
                    xaxis_title="Year",
                    yaxis_title="Depression Prevalence",
                    yaxis=dict(tickformat=".0%"),
                    hovermode="x unified"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # ROI Analysis
                st.markdown("<h3>Return on Investment Analysis</h3>", unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                
                # Estimated costs
                cost_data = {
                    'Intervention': [
                        'Public Awareness Campaigns',
                        'Healthcare Professional Training',
                        'Community Support Programs',
                        'Digital Mental Health Tools',
                        'Policy Implementation'
                    ],
                    'Estimated Cost (% of GDP)': [0.02, 0.05, 0.08, 0.03, 0.01],
                    'Potential Impact': ['Medium', 'High', 'High', 'Medium', 'Low']
                }
                
                cost_df = pd.DataFrame(cost_data)
                col1.dataframe(cost_df, use_container_width=True)
                
                # Benefits data
                benefit_data = {
                    'Benefit Category': [
                        'Reduced Healthcare Costs',
                        'Increased Productivity',
                        'Reduced Disability Claims',
                        'Quality of Life Improvements',
                        'Social Cohesion Benefits'
                    ],
                    'Estimated Value (% of GDP)': [0.10, 0.15, 0.07, 0.12, 0.05],
                    'Timeframe': ['Medium-term', 'Long-term', 'Medium-term', 'Long-term', 'Long-term']
                }
                
                benefit_df = pd.DataFrame(benefit_data)
                col2.dataframe(benefit_df, use_container_width=True)
                
                # ROI summary
                total_cost = sum(cost_data['Estimated Cost (% of GDP)'])
                total_benefit = sum(benefit_data['Estimated Value (% of GDP)'])
                roi = (total_benefit - total_cost) / total_cost * 100
                
                st.markdown(f"""
                <div class='insight-box'>
                <h4>ROI Summary</h4>
                <p>The estimated total cost of interventions is approximately <strong>{total_cost:.2f}% of GDP</strong>, 
                while the potential benefits are estimated at <strong>{total_benefit:.2f}% of GDP</strong>.</p>
                
                <p>This represents an estimated ROI of <strong>{roi:.1f}%</strong> over a 5-10 year period. While there are 
                initial costs to implementing these recommendations, the long-term economic and social benefits substantially 
                outweigh these investments.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Implementation timeline
                st.markdown("<h3>Implementation Timeline</h3>", unsafe_allow_html=True)
                
                timeline_data = {
                    'Phase': ['Short-term (0-12 months)', 'Medium-term (1-3 years)', 'Long-term (3-5 years)'],
                    'Key Activities': [
                        'Awareness campaigns, Budget reallocations, Crisis response services',
                        'Professional training, Telemedicine infrastructure, Integration with primary care',
                        'Evaluation of initiatives, Policy refinements, Sustainable funding mechanisms'
                    ],
                    'Expected Outcomes': [
                        'Increased help-seeking behavior, Better resource allocation',
                        'Improved access to services, Enhanced quality of care',
                        'Sustainable reductions in depression prevalence, System-wide improvement'
                    ]
                }
                
                timeline_df = pd.DataFrame(timeline_data)
                st.dataframe(timeline_df, use_container_width=True)
                
            else:
                st.warning(f"Not enough historical data for {rec_country} to generate meaningful recommendations.")

# Main sidebar - download options
st.sidebar.markdown("---")
st.sidebar.markdown("<h3>Export Options</h3>", unsafe_allow_html=True)

report_format = st.sidebar.selectbox(
    "Report Format",
    options=["PDF", "Excel", "CSV", "PowerPoint"]
)

if st.sidebar.button("Generate Report"):
    st.sidebar.success(f"{report_format} report generated! (Demo functionality)")
    
# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888888;'>
    <p>Global Mental Health Trends Analysis Dashboard | Created with Streamlit | Data Last Updated: April 2025</p>
</div>
""", unsafe_allow_html=True)
print(filtered_df.columns.tolist())

print(filtered_df.columns.tolist())
