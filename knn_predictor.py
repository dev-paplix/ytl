"""
KNN Model Predictor for Cement Quality Control
Predicts EN 28D (28-day strength) from cement composition and XRD data
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


class CementKNNPredictor:
    """
    KNN-based predictor for cement 28-day strength (EN 28D)
    """
    
    # Feature names as per the notebook
    FEATURES = [
        'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'MgO', 'SO3', 'K2O', 'Na2O', 'P2O5', 
        'TiO2', 'Total', 'LSF', 'SM', 'IM', 'C3A', 'LOI', 'Total Alkali', 
        'R_wp (%)', 'Alite_M3 (%)', 'Alite_M1 (%)', 'Alite_Sum (%)', 
        'Fraction_M1 (%)', 'Alite_CS (nm)', 'Belite_alpha (%)', 'Belite_beta (%)', 
        'Belite_Sum (%)', 'Alum_cubic (%)', 'Alum_ortho (%)', 'Alum_Sum (%)', 
        'Ferrite (%)', 'Lime (%)', 'Portlandite (%)', 'Periclase (%)', 
        'Quartz (%)', 'Arcanite (%)', 'Langbeinite (%)', 'Aphthitalite (%)', 
        'Gypsum (%)', 'Hemi-hydrate (%)', 'Anhydrite (%)', 'Calcite (%)', 
        'Dolomite(%)', 'SO3_XRD (%)', 'CO2_XRD (%)', 'Syngenite(%)', 
        'Ettringite(%)', 'Illite(%)', 'SSA', 'Res 45 um'
    ]
    
    TARGET = 'EN 28D'
    
    def __init__(self, model_path=None):
        """
        Initialize the predictor
        
        Args:
            model_path (str): Path to saved model file. If None, creates new model.
        """
        self.model = None
        self.scaler = None
        self.model_path = model_path
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            # Initialize with best parameters from grid search
            self.model = KNeighborsRegressor(
                n_neighbors=3,
                weights='uniform',
                p=2
            )
            self.scaler = StandardScaler()
    
    def train(self, data_path='Cement_QC_data_main.csv', test_size=0.2, random_state=42):
        """
        Train the KNN model
        
        Args:
            data_path (str): Path to CSV data file
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            dict: Training metrics (MSE, R2, MAE)
        """
        # Load data
        df = pd.read_csv(data_path)
        df.columns = df.columns.str.strip()
        
        # Select features and target
        data = df[self.FEATURES + [self.TARGET]].dropna()
        
        X = data[self.FEATURES]
        y = data[self.TARGET]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'n_samples': len(y_test)
        }
        
        return metrics
    
    def predict(self, input_data):
        """
        Predict EN 28D strength from input features
        
        Args:
            input_data (dict or pd.DataFrame): Input features
                If dict: keys should match FEATURES
                If DataFrame: columns should match FEATURES
                
        Returns:
            float or np.ndarray: Predicted EN 28D value(s)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load_model() first.")
        
        # Convert dict to DataFrame if needed
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data.copy()
        
        # Ensure all features are present
        missing_features = set(self.FEATURES) - set(input_df.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
        
        # Select and order features
        X = input_df[self.FEATURES]
        
        # Scale input
        X_scaled = self.scaler.transform(X)
        
        # Predict
        predictions = self.model.predict(X_scaled)
        
        # Return single value if single prediction
        return predictions[0] if len(predictions) == 1 else predictions
    
    def save_model(self, filepath='knn_model.pkl'):
        """
        Save trained model and scaler to file
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained. Call train() first.")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'features': self.FEATURES,
            'target': self.TARGET
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load trained model and scaler from file
        
        Args:
            filepath (str): Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        
        # Verify features match
        if model_data['features'] != self.FEATURES:
            print("Warning: Loaded model features don't match class definition")
        
        print(f"Model loaded from {filepath}")
    
    def get_feature_names(self):
        """
        Get list of required feature names
        
        Returns:
            list: Feature names
        """
        return self.FEATURES.copy()


# Example usage and testing
if __name__ == "__main__":
    # Initialize predictor
    predictor = CementKNNPredictor()
    
    # Train model
    print("Training KNN model...")
    metrics = predictor.train('Cement_QC_data_main.csv')
    
    print("\nTraining Results:")
    print(f"MSE: {metrics['mse']:.4f}")
    print(f"R2 Score: {metrics['r2']:.4f}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"Number of test samples: {metrics['n_samples']}")
    
    # Save model
    predictor.save_model('knn_model.pkl')
    
    print("\nModel ready for Django integration!")
