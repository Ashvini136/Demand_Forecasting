import pandas as pd
import numpy as np
import os
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
# from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
from preprocessing import load_and_clean_data,handle_outliers,normalize_features,detect_and_handle_anomalies
warnings.filterwarnings('ignore')

def prepare_features(df):
    """Feature engineering and selection."""
    # Convert date column to datetime, inferring the format automatically
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Check for any invalid dates
    if df['date'].isna().any():
        raise ValueError("Some dates could not be parsed. Please check the format of the 'date' column.")
    
    # Create additional features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['is_holiday'] = (df['holiday_name'] != 'No Holiday').astype(int)
    
    # Select relevant features
    numerical_features = [
        'Retail_Price', 'Discount', 'Store_Traffic', 'Competitor_Price',
        'Competitor_Discount', 'Clickstream_Views', 'Clickstream_Conversion',
        'temperature_2m_mean (C)', 'wind_speed_10m_max (km/h)',
        'precipitation_sum (mm)', 'relative_humidity_2m_mean (%)',
        'seasonal_boost', 'effective_price', 'price_diff', 'quantity'
    ]
    
    # Filter numerical features to only include those present in the DataFrame
    numerical_features = [col for col in numerical_features if col in df.columns]
    
    # Add is_anomaly to features if it exists
    if 'is_anomaly' in df.columns:
        numerical_features.append('is_anomaly')
    
    categorical_features = ['seasonality', 'weather', 'day_of_week_name']
    # Filter categorical features to only include those present in the DataFrame
    categorical_features = [col for col in categorical_features if col in df.columns]
    
    # Perform one-hot encoding, but handle cases where a category has only one value
    if categorical_features:
        df = pd.get_dummies(df, columns=categorical_features, drop_first=True)
    
    return df, numerical_features

def train_and_evaluate_models(X, y, dates=None):
    """Train multiple models and return the best one. For Prophet, pass dates."""
    if len(X) < 2:
        raise ValueError("Not enough data to train models after filtering. Please select a broader filter.")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    
    # If dates are provided (for Prophet), split them accordingly
    if dates is not None:
        dates_train, dates_test = train_test_split(dates, test_size=0.2, random_state=42, shuffle=False)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(random_state=42),
        'SVR': SVR(kernel='rbf'),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'KNN': KNeighborsRegressor(n_neighbors=5),
        'LightGBM': LGBMRegressor(random_state=42),
        'CatBoost': CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1, random_seed=42, verbose=0)
    }
    
    results = {}
    best_model = None
    best_mae = float('inf')
    
    # Train and evaluate sklearn-compatible models
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Post-process predictions: round to nearest integer and clip negatives to zero
            y_pred = np.round(y_pred).astype(int)
            y_pred = np.maximum(y_pred, 0)
            
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {'MAE': mae, 'MSE': mse, 'R2': r2}
            
            if mae < best_mae:
                best_mae = mae
                best_model = (name, model)
        except Exception as e:
            results[name] = {'MAE': float('inf'), 'MSE': float('inf'), 'R2': float('inf')}
            continue
    
    # # Train ARIMA
    # try:
    #     arima_model = ARIMA(y_train, order=(5,1,0))
    #     arima_fit = arima_model.fit()
    #     y_pred = arima_fit.forecast(steps=len(y_test))
    #     # Post-process ARIMA predictions
    #     y_pred = np.round(y_pred).astype(int)
    #     y_pred = np.maximum(y_pred, 0)
        
    #     mae = mean_absolute_error(y_test, y_pred)
    #     mse = mean_squared_error(y_test, y_pred)
    #     r2 = r2_score(y_test, y_pred)
        
    #     results['ARIMA'] = {'MAE': mae, 'MSE': mse, 'R2': r2}
        
    #     if mae < best_mae:
    #         best_mae = mae
    #         best_model = ('ARIMA', arima_fit)
    # except:
    #     results['ARIMA'] = {'MAE': float('inf'), 'MSE': float('inf'), 'R2': float('inf')}
    
    # Train Prophet
    # try:
    #     if dates is not None:
    #         # Prepare data for Prophet
    #         prophet_train = pd.DataFrame({'ds': dates_train, 'y': y_train})
    #         prophet_model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
    #         # Add regressors if available (e.g., numerical features)
    #         for col in X_train.columns:
    #             prophet_train[col] = X_train[col].values
    #             prophet_model.add_regressor(col)
            
    #         prophet_model.fit(prophet_train)
            
    #         # Prepare test data for forecasting
    #         prophet_test = pd.DataFrame({'ds': dates_test})
    #         for col in X_test.columns:
    #             prophet_test[col] = X_test[col].values
            
    #         forecast = prophet_model.predict(prophet_test)
    #         y_pred = forecast['yhat'].values
    #         # Post-process Prophet predictions
    #         y_pred = np.round(y_pred).astype(int)
    #         y_pred = np.maximum(y_pred, 0)
            
    #         mae = mean_absolute_error(y_test, y_pred)
    #         mse = mean_squared_error(y_test, y_pred)
    #         r2 = r2_score(y_test, y_pred)
            
    #         results['Prophet'] = {'MAE': mae, 'MSE': mse, 'R2': r2}
            
    #         if mae < best_mae:
    #             best_mae = mae
    #             best_model = ('Prophet', prophet_model)
    # except:
    #     results['Prophet'] = {'MAE': float('inf'), 'MSE': float('inf'), 'R2': float('inf')}
    
    if best_model is None:
        raise ValueError("No models could be trained successfully. Please check your data or filters.")
    
    return results, best_model

def generate_forecasts(model, model_name, X, periods, dates=None):
    """Generate forecasts for different time periods and post-process them."""
    if model_name == 'ARIMA':
        forecasts = model.forecast(steps=periods)
    elif model_name == 'Prophet':
        if dates is None:
            raise ValueError("Dates must be provided for Prophet forecasting.")
        # Extend dates for forecasting
        last_date = pd.to_datetime(dates.iloc[-1])
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
        future_df = pd.DataFrame({'ds': future_dates})
        # Add regressors (use last known values or extrapolate if necessary)
        for col in X.columns:
            future_df[col] = X[col].iloc[-1]  # Simplistic: use last value
        forecast = model.predict(future_df)
        forecasts = forecast['yhat'].values
    else:
        # Use the last 'periods' rows of X or repeat last row for prediction
        if len(X) >= periods:
            X_forecast = X[-periods:]
        else:
            X_forecast = pd.concat([X.iloc[-1:]] * periods, ignore_index=True)
        forecasts = model.predict(X_forecast)
    
    # Post-process forecasts: round to nearest integer and clip negatives to zero
    forecasts = np.round(forecasts).astype(int)
    forecasts = np.maximum(forecasts, 0)
    
    return forecasts

def load_model_and_metadata(product):
    """Load the pre-trained model, scaler, and features for a given product."""
    model_filename = f'models/{product}_model.pkl'
    scaler_filename = f'models/{product}_scaler.pkl'
    features_filename = f'models/{product}_features.pkl'
    
    if not all(os.path.exists(file) for file in [model_filename, scaler_filename, features_filename]):
        raise FileNotFoundError(f"Model, scaler, or features for product {product} not found.")
    
    model = joblib.load(model_filename)
    scaler = joblib.load(scaler_filename)
    numerical_features = joblib.load(features_filename)
    
    return model, scaler, numerical_features

def main(file_path, product, forecast_periods=30):
    """Main function to process data, train models, and generate forecasts."""
    # Load and clean data
    df = load_and_clean_data(file_path)
    
    # Filter by product (if applicable)
    if 'product' in df.columns:
        df = df[df['product'] == product]
    
    # Handle outliers
    numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns
    df = handle_outliers(df, numerical_columns)
    
    # Detect and handle anomalies
    df = detect_and_handle_anomalies(df, numerical_columns)
    
    # Prepare features
    df, numerical_features = prepare_features(df)
    
    # Normalize features
    df, scaler = normalize_features(df, numerical_features)
    
    # Prepare data for modeling
    X = df[numerical_features].drop(columns=['quantity'], errors='ignore')
    y = df['quantity']
    dates = df['date']
    
    # Train and evaluate models
    results, best_model = train_and_evaluate_models(X, y, dates=dates)
    
    # Print model performance
    print("Model Performance:")
    for model_name, metrics in results.items():
        print(f"{model_name}: MAE={metrics['MAE']:.2f}, MSE={metrics['MSE']:.2f}, R2={metrics['R2']:.2f}")
    
    # Generate forecasts
    forecasts = generate_forecasts(best_model[1], best_model[0], X, forecast_periods, dates=dates)
    print(f"\nBest Model: {best_model[0]}")
    print(f"Forecasts for the next {forecast_periods} periods:")
    print(forecasts)
    
    # Save model, scaler, and features
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(best_model[1], f'models/{product}_model.pkl')
    joblib.dump(scaler, f'models/{product}_scaler.pkl')
    joblib.dump(numerical_features, f'models/{product}_features.pkl')
    
    return results, best_model, forecasts

if __name__ == "__main__":
    # Example usage
    file_path = 'your_data.csv'  # Replace with your dataset path
    product = 'your_product'     # Replace with your product identifier
    forecast_periods = 30
    results, best_model, forecasts = main(file_path, product, forecast_periods)