"""
Django Integration Module for KNN Cement Strength Predictor

This module provides helper functions to integrate the KNN predictor
into Django views and forms.
"""

from knn_predictor import CementKNNPredictor
from pathlib import Path
import json


# Global predictor instance (loaded once)
_predictor = None


def get_predictor(model_path='knn_model.pkl'):
    """
    Get or create the predictor instance (singleton pattern)
    
    Args:
        model_path (str): Path to the trained model file
        
    Returns:
        CementKNNPredictor: The predictor instance
    """
    global _predictor
    
    if _predictor is None:
        if Path(model_path).exists():
            _predictor = CementKNNPredictor(model_path=model_path)
        else:
            raise FileNotFoundError(
                f"Model file not found: {model_path}. "
                "Please train the model first using knn_predictor.py"
            )
    
    return _predictor


def predict_cement_strength(form_data):
    """
    Predict cement strength from form data
    
    Args:
        form_data (dict): Dictionary containing all required features
        
    Returns:
        dict: {
            'prediction': float,
            'success': bool,
            'error': str (if any)
        }
    """
    try:
        predictor = get_predictor()
        
        # Validate that all features are present
        required_features = predictor.get_feature_names()
        missing_features = set(required_features) - set(form_data.keys())
        
        if missing_features:
            return {
                'success': False,
                'error': f"Missing required features: {', '.join(missing_features)}"
            }
        
        # Convert string values to float if needed
        cleaned_data = {}
        for feature in required_features:
            try:
                cleaned_data[feature] = float(form_data[feature])
            except (ValueError, TypeError):
                return {
                    'success': False,
                    'error': f"Invalid value for {feature}: {form_data[feature]}"
                }
        
        # Make prediction
        prediction = predictor.predict(cleaned_data)
        
        return {
            'success': True,
            'prediction': float(prediction),
            'error': None
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'prediction': None
        }


def get_feature_definitions():
    """
    Get feature definitions for form building
    
    Returns:
        list: List of dicts with feature metadata
    """
    predictor = get_predictor()
    features = predictor.get_feature_names()
    
    # Group features by category for better UX
    feature_groups = {
        'Chemical Composition': [
            'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'MgO', 'SO3', 'K2O', 
            'Na2O', 'P2O5', 'TiO2', 'Total', 'LOI', 'Total Alkali'
        ],
        'Ratios & Indices': ['LSF', 'SM', 'IM', 'C3A'],
        'XRD Analysis - Alite': [
            'Alite_M3 (%)', 'Alite_M1 (%)', 'Alite_Sum (%)', 
            'Fraction_M1 (%)', 'Alite_CS (nm)'
        ],
        'XRD Analysis - Belite': [
            'Belite_alpha (%)', 'Belite_beta (%)', 'Belite_Sum (%)'
        ],
        'XRD Analysis - Aluminate': [
            'Alum_cubic (%)', 'Alum_ortho (%)', 'Alum_Sum (%)'
        ],
        'XRD Analysis - Other Phases': [
            'Ferrite (%)', 'Lime (%)', 'Portlandite (%)', 'Periclase (%)',
            'Quartz (%)', 'Arcanite (%)', 'Langbeinite (%)', 'Aphthitalite (%)',
            'Gypsum (%)', 'Hemi-hydrate (%)', 'Anhydrite (%)', 'Calcite (%)',
            'Dolomite(%)', 'SO3_XRD (%)', 'CO2_XRD (%)', 'Syngenite(%)',
            'Ettringite(%)', 'Illite(%)'
        ],
        'Physical Properties': [
            'R_wp (%)', 'SSA', 'Res 45 um'
        ]
    }
    
    result = []
    for group_name, group_features in feature_groups.items():
        result.append({
            'group': group_name,
            'features': [
                {
                    'name': feat,
                    'label': feat.replace('_', ' ').replace('(%)', '(%)'),
                    'type': 'number',
                    'step': '0.01',
                    'required': True
                }
                for feat in group_features if feat in features
            ]
        })
    
    return result


def validate_input_ranges(form_data):
    """
    Validate input data ranges (optional quality check)
    
    Args:
        form_data (dict): Input feature values
        
    Returns:
        dict: {
            'valid': bool,
            'warnings': list of warning messages
        }
    """
    warnings = []
    
    # Define reasonable ranges based on cement chemistry
    ranges = {
        'CaO': (60, 68),
        'SiO2': (15, 25),
        'Al2O3': (3, 8),
        'Fe2O3': (2, 5),
        'MgO': (0, 5),
        'SO3': (2, 4),
        'LSF': (80, 120),
        'SM': (1.5, 3.5),
        'IM': (1.0, 2.5),
    }
    
    for feature, (min_val, max_val) in ranges.items():
        if feature in form_data:
            try:
                value = float(form_data[feature])
                if value < min_val or value > max_val:
                    warnings.append(
                        f"{feature} = {value:.2f} is outside typical range "
                        f"({min_val}-{max_val})"
                    )
            except (ValueError, TypeError):
                pass
    
    return {
        'valid': True,  # Warnings don't prevent prediction
        'warnings': warnings
    }


# Example Django view function
def example_django_view(request):
    """
    Example Django view showing how to use the predictor
    
    This is a template - adapt to your Django project structure
    """
    from django.http import JsonResponse
    from django.views.decorators.http import require_http_methods
    
    @require_http_methods(["POST"])
    def predict_view(request):
        try:
            # Get data from POST request
            # Adapt based on your form structure (JSON, form-data, etc.)
            if request.content_type == 'application/json':
                import json
                form_data = json.loads(request.body)
            else:
                form_data = request.POST.dict()
            
            # Validate ranges (optional)
            validation = validate_input_ranges(form_data)
            
            # Make prediction
            result = predict_cement_strength(form_data)
            
            # Add warnings to result
            if validation['warnings']:
                result['warnings'] = validation['warnings']
            
            return JsonResponse(result)
            
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': str(e)
            }, status=400)
    
    return predict_view


# Example form helper for Django templates
def get_form_context():
    """
    Get context data for rendering prediction form
    
    Returns:
        dict: Context for Django template
    """
    return {
        'feature_groups': get_feature_definitions(),
        'model_name': 'KNN Cement Strength Predictor',
        'target_variable': 'EN 28D (28-day Strength)',
    }


if __name__ == "__main__":
    # Test the integration
    print("Testing Django integration...")
    
    # Example test data (you would get this from a form)
    test_data = {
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
    
    # Test prediction
    result = predict_cement_strength(test_data)
    print(f"\nPrediction result: {result}")
    
    # Test validation
    validation = validate_input_ranges(test_data)
    print(f"\nValidation: {validation}")
    
    print("\nDjango integration ready!")
