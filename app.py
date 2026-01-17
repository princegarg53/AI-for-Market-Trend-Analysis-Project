import numpy as np
from flask import Flask, request, jsonify, render_template
import random

# Initialize Flask App
app = Flask(__name__)

def simulate_prediction(prices):
    """
    Simulates the Autoencoder's logic.
    If volatility (variance) is high, the reconstruction error is high -> Anomaly.
    """
    prices = np.array(prices)
    
    # Calculate volatility (Standard Deviation) of the input window
    volatility = np.std(prices)
    
    # Base error (Autoencoder always has some small error)
    reconstruction_error = volatility * 0.15 + random.uniform(0.01, 0.03)
    
    # Threshold set based on historical training (e.g., 95th percentile)
    THRESHOLD = 0.65 
    
    is_anomaly = reconstruction_error > THRESHOLD
    
    return {
        "error": round(reconstruction_error, 4),
        "threshold": THRESHOLD,
        "is_anomaly": bool(is_anomaly),
        "status": "CRITICAL ANOMALY DETECTED" if is_anomaly else "Market Trend Normal"
    }

# --- ROUTES ---

@app.route('/')
def home():
    # Serves the HTML file from the 'templates' folder
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Expecting a list of 30 price points
        prices = data.get('prices', [])
        
        if len(prices) < 5:
            return jsonify({'error': 'Not enough data points provided.'}), 400

        # Run the logic (Swap this with real model.predict() later)
        result = simulate_prediction(prices)
        
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Debug=True allows auto-reload when change code
    print("Forex AI System Active. Go to http://127.0.0.1:5000")
    app.run(debug=True, port=5000)