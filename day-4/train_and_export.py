import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
import joblib
import os

def train_and_export():
    print("Loading data...")
    # Load data
    data_path = "../cement_qc_data.csv"
    if not os.path.exists(data_path):
        data_path = "cement_qc_data.csv" # Fallback if run from different dir
        
    df = pd.read_csv(data_path, skiprows=4)
    df.columns = df.columns.str.strip()

    # Select Features and Target
    features = ['CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'MgO', 'SO3', 'K2O', 'Na2O', 'P2O5', 'TiO2']
    target = 'Res 45 um'

    data = df[features + [target]].dropna()
    X = data[features]
    y = data[target]

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale Data
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Hyperparameter Tuning (as done in notebook)
    print("Tuning hyperparameters...")
    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11, 15],
        'weights': ['uniform', 'distance'],
        'p': [1, 2]
    }

    knn_tuned = KNeighborsRegressor()
    grid_search = GridSearchCV(estimator=knn_tuned, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error', verbose=1)
    grid_search.fit(X_train_scaled, y_train)

    best_knn = grid_search.best_estimator_
    print(f"Best Params: {grid_search.best_params_}")

    # Export
    print("Saving model and scaler...")
    joblib.dump(best_knn, 'knn_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    
    print("Export complete: 'knn_model.joblib' and 'scaler.joblib' created.")

if __name__ == "__main__":
    train_and_export()
