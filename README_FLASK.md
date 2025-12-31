# Movie Rating Prediction Flask App

A web application that predicts movie ratings using Logistic Regression and Decision Tree models.

## Features
- ✅ Dual model predictions (Logistic Regression + Decision Tree)
- ✅ Beautiful, responsive UI
- ✅ Real-time predictions via REST API
- ✅ 76%+ accuracy on test data

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open in Browser
Navigate to: `http://127.0.0.1:5000`

## File Structure
```
Downloads/
├── app.py                      # Flask backend
├── movie_models.pkl            # Trained ML models
├── requirements.txt            # Python dependencies
├── templates/
│   └── index.html             # Frontend UI
├── lr_vs_dt_comparison.png    # Model comparison chart
├── decision_tree_structure.png # Decision tree visualization
└── notebook9051289c3d.ipynb   # Original training notebook
```

## API Endpoints

### POST /predict
Predict movie rating based on features.

**Request Body:**
```json
{
  "numVotes": 1000,
  "runtimeMinutes": 120,
  "startYear": 2024,
  "genre": "Drama",
  "isAdult": 0
}
```

**Response:**
```json
{
  "success": true,
  "logistic_regression": {
    "prediction": "High Rating (≥7.0)",
    "probability": 0.75,
    "confidence": 0.85
  },
  "decision_tree": {
    "prediction": "High Rating (≥7.0)",
    "probability": 0.78,
    "confidence": 0.82
  }
}
```

### GET /model-info
Get information about the trained models.

## Model Performance
- **Logistic Regression**: 76.27% accuracy, AUC-ROC 0.713
- **Decision Tree**: 76.87% accuracy, AUC-ROC 0.774
- **Training samples**: 210,029
- **Test samples**: 52,508

## Input Features
1. **Number of Votes** - Total user votes (numeric)
2. **Runtime** - Movie duration in minutes (numeric)
3. **Release Year** - Year of release (numeric)
4. **Genre** - Primary genre (categorical: Drama, Comedy, Documentary, etc.)
5. **Adult Content** - Whether the movie is adult-rated (binary)

## Technology Stack
- **Backend**: Flask (Python)
- **ML Models**: scikit-learn (Logistic Regression, Decision Tree)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Data Processing**: pandas, numpy

## Notes
- Models trained on 262,537 IMDb movies
- Threshold for "high rating" is 7.0/10
- Feature engineering includes one-hot encoding for top 10 genres
