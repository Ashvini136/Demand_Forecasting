import pandas as pd
import numpy as np
import joblib
import os
from functions import (
    load_and_clean_data, handle_outliers, normalize_features,
    detect_and_handle_anomalies, prepare_features, train_and_evaluate_models
)

# Ensure the directory for saving models exists
if not os.path.exists('models'):
    os.makedirs('models')

# Load the dataset
df = load_and_clean_data('data/final.csv')  

# Get unique products
products = df['product_name'].unique() 

for product in products:
    print(f"Training model for product: {product}")
    
    # Filter data for the current product
    product_df = df[df['product_name'] == product].copy()
    
    # Handle outliers
    numerical_columns = product_df.select_dtypes(include=['int64', 'float64']).columns
    product_df = handle_outliers(product_df, numerical_columns)
    
    # Normalize features (excluding the target 'quantity')
    product_df, scaler = normalize_features(product_df, numerical_columns, target_column='quantity')
    
    # Detect and handle anomalies (without removing them)
    product_df = detect_and_handle_anomalies(product_df, numerical_columns)
    
    # Skip if not enough data after preprocessing
    if len(product_df) < 10:  # Arbitrary threshold to ensure enough data
        print(f"Skipping product {product}: Not enough data after preprocessing.")
        continue
    
    # Prepare features
    product_df, numerical_features = prepare_features(product_df)
    
    # Prepare features for modeling
    X = product_df[numerical_features + [col for col in product_df.columns if col.startswith(('seasonality_', 'weather_', 'day_of_week_name_'))]]
    X = X.drop('quantity', axis=1)  # Remove target from features
    y = product_df['quantity']
    
    # Train models and select the best one
    try:
        results, best_model = train_and_evaluate_models(X, y)
        print(f"Best model for product {product}: {best_model[0]}")
        print(f'Result for best model {product}: {results[best_model[0]]}')
        
        # Save the best model
        model_filename = f'models/{product}_model.pkl'
        joblib.dump(best_model, model_filename)
        
        # Save the scaler
        scaler_filename = f'models/{product}_scaler.pkl'
        joblib.dump(scaler, scaler_filename)
        
        # Save the numerical features used for this product
        features_filename = f'models/{product}_features.pkl'
        joblib.dump(numerical_features, features_filename)
        
    except Exception as e:
        print(f"Error training model for product {product}: {str(e)}")
        continue

print("Model training completed.")