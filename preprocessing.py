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
warnings.filterwarnings('ignore')

def load_and_clean_data(file_path):
    """Load and clean the dataset."""
    df = pd.read_csv(file_path)
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing values
    for column in df.columns:
        if df[column].dtype in ['int64', 'float64']:
            df[column] = df[column].fillna(df[column].median())
        else:
            df[column] = df[column].fillna(df[column].mode()[0])
    
    return df

def handle_outliers(df, columns):
    """Cap outliers using IQR method."""
    df = df.copy()
    for column in columns:
        if df[column].dtype in ['int64', 'float64']:
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[column] = df[column].clip(lower_bound, upper_bound)
    return df

def normalize_features(df, columns, target_column='quantity', scaler=None):
    """Standardize numerical features using z-score, excluding the target column."""
    if scaler is None:
        scaler = StandardScaler()
        columns_to_normalize = [col for col in columns if col != target_column]
        df[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])
    else:
        columns_to_normalize = [col for col in columns if col != target_column]
        df[columns_to_normalize] = scaler.transform(df[columns_to_normalize])
    return df, scaler

def detect_and_handle_anomalies(df, columns, contamination=0.05):
    """Detect anomalies using Isolation Forest, cap anomalous values, and add an is_anomaly feature."""
    # Exclude 'quantity' from anomaly detection to avoid flagging natural demand spikes
    anomaly_columns = [col for col in columns if col != 'quantity']
    
    if not anomaly_columns:
        df['is_anomaly'] = 0
        return df
    
    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    anomaly_data = df[anomaly_columns].copy()
    df['is_anomaly'] = (iso_forest.fit_predict(anomaly_data) == -1).astype(int)
    
    # Log anomalies to a file
    anomalies = df[df['is_anomaly'] == 1].copy()
    if not anomalies.empty:
        # Ensure the logs directory exists
        if not os.path.exists('logs'):
            os.makedirs('logs')
        anomaly_log_file = 'logs/anomalies.csv'
        anomalies.to_csv(anomaly_log_file, mode='a', header=not os.path.exists(anomaly_log_file), index=False)
    
    # Cap values for numerical columns where is_anomaly == 1
    for column in columns:  # Include 'quantity' in capping
        if df[column].dtype in ['int64', 'float64']:
            non_anomalous = df[df['is_anomaly'] == 0][column]
            if not non_anomalous.empty:
                Q1 = non_anomalous.quantile(0.25)
                Q3 = non_anomalous.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                # Ensure quantity doesn't go below 0
                if column == 'quantity':
                    lower_bound = max(0, lower_bound)
                # Cap anomalous values
                df.loc[df['is_anomaly'] == 1, column] = df.loc[df['is_anomaly'] == 1, column].clip(lower_bound, upper_bound)
    
    return df
