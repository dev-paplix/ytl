# KNN Cement Strength Predictor - Django Integration Guide

## Overview
This package provides a trained KNN model to predict cement 28-day strength (EN 28D) from cement composition and XRD analysis data.

## Files Created

1. **`knn_predictor.py`** - Core predictor class
   - `CementKNNPredictor` class with training, prediction, and model persistence
   - Handles 49 input features
   - Uses KNN with n_neighbors=3, weights='uniform', p=2

2. **`django_integration.py`** - Django helper functions
   - `predict_cement_strength()` - Main prediction function
   - `get_feature_definitions()` - For building forms
   - `validate_input_ranges()` - Input validation
   - Example Django view

3. **`train_and_save_model.py`** - Training script
   - Run once to train and save the model
   - Creates `knn_model.pkl` file

## Quick Start

### Step 1: Train the Model
```bash
python train_and_save_model.py
```

This will:
- Train the KNN model on your data
- Display performance metrics (R² ≈ 0.28)
- Save the model to `knn_model.pkl`

### Step 2: Integrate with Django

#### Option A: Using the Helper Functions (Recommended)

```python
# In your Django views.py
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from django_integration import predict_cement_strength, get_feature_definitions

@require_http_methods(["POST"])
def predict_strength(request):
    import json
    form_data = json.loads(request.body)
    result = predict_cement_strength(form_data)
    return JsonResponse(result)

def prediction_form(request):
    context = {
        'feature_groups': get_feature_definitions()
    }
    return render(request, 'prediction_form.html', context)
```

#### Option B: Direct Class Usage

```python
# In your Django views.py or models.py
from knn_predictor import CementKNNPredictor

# Load model once (e.g., in __init__ or as class variable)
predictor = CementKNNPredictor(model_path='path/to/knn_model.pkl')

# Make predictions
def my_view(request):
    input_data = {
        'CaO': 64.46,
        'SiO2': 19.38,
        # ... all 49 features
    }
    prediction = predictor.predict(input_data)
    return JsonResponse({'en_28d': prediction})
```

## Required Input Features (49 total)

### Chemical Composition (13 features)
- CaO, SiO2, Al2O3, Fe2O3, MgO, SO3, K2O, Na2O, P2O5, TiO2
- Total, LOI, Total Alkali

### Ratios & Indices (4 features)
- LSF, SM, IM, C3A

### XRD Analysis (30 features)
- **Alite**: Alite_M3 (%), Alite_M1 (%), Alite_Sum (%), Fraction_M1 (%), Alite_CS (nm)
- **Belite**: Belite_alpha (%), Belite_beta (%), Belite_Sum (%)
- **Aluminate**: Alum_cubic (%), Alum_ortho (%), Alum_Sum (%)
- **Other phases**: Ferrite (%), Lime (%), Portlandite (%), Periclase (%), Quartz (%), etc.

### Physical Properties (2 features)
- SSA, Res 45 um

See `get_feature_definitions()` for complete list with groupings.

## Example HTML Form (Template)

```html
<!-- prediction_form.html -->
<form method="POST" id="prediction-form">
    {% csrf_token %}
    
    {% for group in feature_groups %}
    <fieldset>
        <legend>{{ group.group }}</legend>
        {% for feature in group.features %}
        <div class="form-group">
            <label for="{{ feature.name }}">{{ feature.label }}</label>
            <input type="number" 
                   name="{{ feature.name }}" 
                   id="{{ feature.name }}"
                   step="{{ feature.step }}"
                   required>
        </div>
        {% endfor %}
    </fieldset>
    {% endfor %}
    
    <button type="submit">Predict EN 28D</button>
</form>

<div id="result"></div>

<script>
document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData);
    
    const response = await fetch('/api/predict/', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data)
    });
    
    const result = await response.json();
    if (result.success) {
        document.getElementById('result').innerHTML = 
            `Predicted EN 28D: ${result.prediction.toFixed(2)} MPa`;
    } else {
        alert('Error: ' + result.error);
    }
});
</script>
```

## API Response Format

```json
{
    "success": true,
    "prediction": 57.5,
    "error": null,
    "warnings": [
        "CaO = 70.00 is outside typical range (60-68)"
    ]
}
```

## Model Performance

Based on the training data:
- **R² Score**: ~0.28 (explains 28% of variance)
- **MAE**: ~1.53 MPa
- **MSE**: ~3.47

**Note**: While the R² is modest, KNN was identified as the most accurate among tested models. Consider:
- Collecting more training data
- Feature engineering
- Ensemble methods for improvement

## Dependencies

```python
numpy
pandas
scikit-learn
```

Install with:
```bash
pip install numpy pandas scikit-learn
```

## Troubleshooting

### Model file not found
```python
FileNotFoundError: Model file not found: knn_model.pkl
```
**Solution**: Run `train_and_save_model.py` first

### Missing features error
```python
ValueError: Missing features: ['CaO', 'SiO2']
```
**Solution**: Ensure all 49 features are provided in input

### Invalid feature values
```python
ValueError: Invalid value for CaO: abc
```
**Solution**: All features must be numeric values

## Production Deployment

1. **Train model** on full production dataset
2. **Copy files** to Django project:
   - `knn_model.pkl`
   - `knn_predictor.py`
   - `django_integration.py`

3. **Set model path** in Django settings:
   ```python
   # settings.py
   KNN_MODEL_PATH = os.path.join(BASE_DIR, 'ml_models', 'knn_model.pkl')
   ```

4. **Load model once** at app startup:
   ```python
   # apps.py
   from django.apps import AppConfig
   
   class MyAppConfig(AppConfig):
       def ready(self):
           from django_integration import get_predictor
           get_predictor(settings.KNN_MODEL_PATH)
   ```

## Contact & Support

For questions about model usage or integration, refer to the original notebook: `10-KNN.ipynb`
