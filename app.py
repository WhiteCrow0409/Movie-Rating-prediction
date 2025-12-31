from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained models
print("Loading models...")
with open('movie_models.pkl', 'rb') as f:
    models_data = pickle.load(f)

lr_model = models_data['lr_model']
dt_model = models_data['dt_model']
scaler = models_data['scaler']
all_features = models_data['all_features']
genre_columns = models_data['genre_columns']
numeric_features = models_data['numeric_features']
top_genres = models_data['top_genres']

print("✓ Models loaded successfully!")

@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html', genres=top_genres)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        # Extract features from request
        num_votes = float(data.get('numVotes', 100))
        runtime = float(data.get('runtimeMinutes', 90))
        start_year = float(data.get('startYear', 2020))
        is_adult = float(data.get('isAdult', 0))
        selected_genre = data.get('genre', 'Drama')
        
        # Create feature vector
        features = {
            'numVotes': num_votes,
            'runtimeMinutes': runtime,
            'startYear': start_year,
            'isAdult': is_adult
        }
        
        # Add genre one-hot encoding
        for genre in top_genres:
            genre_col = f'genre_{genre}'
            features[genre_col] = 1 if genre == selected_genre else 0
        
        # Create DataFrame with correct feature order
        X = pd.DataFrame([features])[all_features]
        
        # Scale features for Logistic Regression
        X_scaled = scaler.transform(X)
        
        # Get predictions from both models
        lr_pred = lr_model.predict(X_scaled)[0]
        lr_prob = lr_model.predict_proba(X_scaled)[0]
        
        dt_pred = dt_model.predict(X)[0]
        dt_prob = dt_model.predict_proba(X)[0]
        
        # Prepare response
        response = {
            'success': True,
            'logistic_regression': {
                'prediction': 'High Rating (≥7.0)' if lr_pred == 1 else 'Low Rating (<7.0)',
                'probability': float(lr_prob[1]),
                'confidence': float(max(lr_prob))
            },
            'decision_tree': {
                'prediction': 'High Rating (≥7.0)' if dt_pred == 1 else 'Low Rating (<7.0)',
                'probability': float(dt_prob[1]),
                'confidence': float(max(dt_prob))
            },
            'input_features': {
                'Number of Votes': int(num_votes),
                'Runtime (minutes)': int(runtime),
                'Release Year': int(start_year),
                'Genre': selected_genre,
                'Adult Content': 'Yes' if is_adult == 1 else 'No'
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/model-info')
def model_info():
    """Get information about the models"""
    return jsonify({
        'logistic_regression_accuracy': '76.27%',
        'decision_tree_accuracy': '76.87%',
        'features': all_features,
        'available_genres': top_genres,
        'training_samples': 210029,
        'test_samples': 52508
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  MOVIE RATING PREDICTION API")
    print("="*60)
    print("  Models: Logistic Regression + Decision Tree")
    print("  Accuracy: 76.27% & 76.87%")
    print("  Server running at: http://127.0.0.1:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
