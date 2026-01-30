import joblib
import pandas as pd
import os

# Define the features exactly as used during training
FEATURES = ['CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'MgO', 'SO3', 'K2O', 'Na2O', 'P2O5', 'TiO2']

class CementPredictor:
    def __init__(self, model_path='knn_model.joblib', scaler_path='scaler.joblib'):
        """
        Initializes the predictor by loading the trained model and scaler.
        """
        # Get the directory of the current script to find model files
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        full_model_path = os.path.join(base_dir, model_path)
        full_scaler_path = os.path.join(base_dir, scaler_path)
        
        if not os.path.exists(full_model_path) or not os.path.exists(full_scaler_path):
            raise FileNotFoundError(f"Model or Scaler file not found. Please run 'train_and_export.py' first.\nLooking for:\n- {full_model_path}\n- {full_scaler_path}")

        self.model = joblib.load(full_model_path)
        self.scaler = joblib.load(full_scaler_path)

    def predict(self, input_dict):
        """
        Takes a dictionary of features and returns the prediction.
        Example input:
        {
            'CaO': 64.5, 'SiO2': 21.2, 'Al2O3': 5.1, 'Fe2O3': 3.2, 
            'MgO': 1.5, 'SO3': 2.5, 'K2O': 0.6, 'Na2O': 0.1, 
            'P2O5': 0.05, 'TiO2': 0.2
        }
        """
        # Create a DataFrame from the input dictionary
        input_df = pd.DataFrame([input_dict])
        
        # Ensure columns are in the correct order
        input_df = input_df[FEATURES]
        
        # Scale the input
        input_scaled = self.scaler.transform(input_df)
        
        # Get prediction
        prediction = self.model.predict(input_scaled)
        
        return prediction[0]

# Usage Example (can be removed when putting into Django)
if __name__ == "__main__":
    try:
        predictor = CementPredictor()
        # Mock sample data
        sample_data = {
            'CaO': 64.0, 'SiO2': 21.0, 'Al2O3': 5.0, 'Fe2O3': 3.0, 
            'MgO': 1.0, 'SO3': 2.0, 'K2O': 0.5, 'Na2O': 0.1, 
            'P2O5': 0.05, 'TiO2': 0.2
        }
        result = predictor.predict(sample_data)
        print(f"Predicted Res 45 um: {result:.4f}")
    except Exception as e:
        print(f"Error: {e}")
