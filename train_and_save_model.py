"""
Training Script for KNN Cement Strength Predictor

Run this script once to train the model and save it for Django use.
"""

from knn_predictor import CementKNNPredictor
import sys


def main():
    """
    Train and save the KNN model
    """
    print("=" * 60)
    print("KNN Cement Strength Predictor - Training Script")
    print("=" * 60)
    
    # Initialize predictor
    predictor = CementKNNPredictor()
    
    # Train model
    print("\n[1/3] Training KNN model...")
    print("Loading data from: Cement_QC_data_main.csv")
    
    try:
        metrics = predictor.train('Cement_QC_data_main.csv')
    except FileNotFoundError:
        print("\nERROR: Could not find 'Cement_QC_data_main.csv'")
        print("Please ensure the data file is in the same directory as this script.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR during training: {e}")
        sys.exit(1)
    
    # Display metrics
    print("\n[2/3] Training completed!")
    print("-" * 60)
    print(f"Model Performance on Test Set ({metrics['n_samples']} samples):")
    print(f"  • Mean Squared Error (MSE): {metrics['mse']:.4f}")
    print(f"  • R² Score:                 {metrics['r2']:.4f}")
    print(f"  • Mean Absolute Error (MAE): {metrics['mae']:.4f}")
    print("-" * 60)
    
    # Save model
    print("\n[3/3] Saving model...")
    model_path = 'knn_model.pkl'
    
    try:
        predictor.save_model(model_path)
        print(f"✓ Model saved successfully to: {model_path}")
    except Exception as e:
        print(f"\nERROR saving model: {e}")
        sys.exit(1)
    
    # Test prediction
    print("\n" + "=" * 60)
    print("Testing prediction with sample data...")
    print("=" * 60)
    
    # Sample data from the first valid row in the notebook
    sample_data = {
        'CaO': 64.46, 'SiO2': 19.38, 'Al2O3': 4.69, 'Fe2O3': 3.41,
        'MgO': 1.16, 'SO3': 2.95, 'K2O': 0.68, 'Na2O': 0.05,
        'P2O5': 0.04, 'TiO2': 0.31, 'Total': 97.03, 'LSF': 100.61,
        'SM': 2.39, 'IM': 1.38, 'C3A': 6.66, 'LOI': 3.1,
        'Total Alkali': 0.50, 'R_wp (%)': 8.55, 'Alite_M3 (%)': 42.19,
        'Alite_M1 (%)': 23.24, 'Alite_Sum (%)': 65.43, 'Fraction_M1 (%)': 35.52,
        'Alite_CS (nm)': 235.97, 'Belite_alpha (%)': 2.13, 'Belite_beta (%)': 6.57,
        'Belite_Sum (%)': 8.71, 'Alum_cubic (%)': 1.57, 'Alum_ortho (%)': 1.15,
        'Alum_Sum (%)': 2.72, 'Ferrite (%)': 11.97, 'Lime (%)': 0.18,
        'Portlandite (%)': 1.00, 'Periclase (%)': 0.40, 'Quartz (%)': 0.37,
        'Arcanite (%)': 0.70, 'Langbeinite (%)': 0.20, 'Aphthitalite (%)': 0.14,
        'Gypsum (%)': 0.61, 'Hemi-hydrate (%)': 1.63, 'Anhydrite (%)': 0.10,
        'Calcite (%)': 5.72, 'Dolomite(%)': 0.12, 'SO3_XRD (%)': 1.74,
        'CO2_XRD (%)': 2.58, 'Syngenite(%)': 0, 'Ettringite(%)': 0,
        'Illite(%)': 0, 'SSA': 366.0, 'Res 45 um': 3.6
    }
    
    try:
        prediction = predictor.predict(sample_data)
        print(f"\n✓ Sample prediction: EN 28D = {prediction:.2f} MPa")
        print("  (Actual value from data: 57.23 MPa)")
    except Exception as e:
        print(f"\nWARNING: Could not test prediction: {e}")
    
    # Final instructions
    print("\n" + "=" * 60)
    print("✓ Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Copy 'knn_model.pkl' to your Django project directory")
    print("2. Use 'django_integration.py' in your Django views")
    print("3. See 'django_integration.py' for example view code")
    print("\nExample Django usage:")
    print("  from django_integration import predict_cement_strength")
    print("  result = predict_cement_strength(form_data)")
    print("=" * 60)


if __name__ == "__main__":
    main()
