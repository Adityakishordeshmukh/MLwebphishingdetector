import json
import numpy as np
import pandas as pd
import pickle
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import re
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import datetime
import ipaddress
import os # Import os to check for file

# --- Configuration (SIMPLE PATH) ---
# Looks for the model file in the same folder
MODEL_FILE = 'XGBoostClassifier.pickle.dat'

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests

# --- Load Model ---
model = None
if not os.path.exists(MODEL_FILE):
    print(f"FATAL ERROR: Model file not found at '{MODEL_FILE}'")
    print("Please run 'python retrain.py' first to create the model file.")
else:
    try:
        model = pickle.load(open(MODEL_FILE, "rb"))
        print("XGBoost Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("This might be a version mismatch. Try running 'python retrain.py' again.")
        model = None

# --- Routes to Serve HTML Pages ---
@app.route('/')
def home():
    """Serves the main index.html page."""
    return render_template('index.html')

@app.route('/about')
def about():
    """Serves the about.html page."""
    return render_template('about.html')

# --- Feature Extraction Functions (Mocked) ---
# These are simplified versions from the original project.
def havingIP(url):
    try:
        # Check if the netloc (domain part) is an IP address
        ipaddress.ip_address(urlparse(url).netloc)
        return 1
    except:
        return 0

def haveAtSign(url): 
    return 1 if "@" in url else 0

def getLength(url): 
    return 1 if len(url) >= 54 else 0 # 1 for long URLs

def getDepth(url):
    s = urlparse(url).path.split('/')
    depth = 0
    for j in range(len(s)):
        if len(s[j]) != 0: 
            depth = depth + 1
    return depth

def redirection(url):
    # Check for "//" in the path, which indicates a redirect
    pos = url.rfind('//')
    return 1 if (pos > -1 and pos > 7) else 0 # Check after http://

def httpDomain(url): 
    # Check if 'https' is misleadingly in the domain name
    return 1 if 'https' in urlparse(url).netloc else 0

# A list of common URL shortening services
shortening_services = r"bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im|is\.gd|cli\.gs"

def tinyURL(url): 
    return 1 if re.search(shortening_services, url) else 0

def prefixSuffix(url): 
    # Check for "-" in the domain
    return 1 if '-' in urlparse(url).netloc else 0

# --- Mocked Features (for speed and stability) ---
# The original project's features for these are complex.
# We'll return 0 (legitimate) as a default placeholder.
def dnsRecord(url): return 0
def webTraffic(url): return 0
def domainAge(url): return 0
def domainEnd(url): return 0
def iframe(url): return 0
def mouseOver(url): return 0
def rightClick(url): return 0
def forwarding(url): return 0

# --- Feature Extraction Pipeline ---
def featureExtraction(url):
    features = []
    features.append(havingIP(url))
    features.append(haveAtSign(url))
    features.append(getLength(url))
    features.append(getDepth(url))
    features.append(redirection(url))
    features.append(httpDomain(url))
    features.append(tinyURL(url))
    features.append(prefixSuffix(url))
    
    # Mocked features (Original model was trained with these, so we must provide 16 features)
    features.append(dnsRecord(url))
    features.append(webTraffic(url)) 
    features.append(domainAge(url))
    features.append(domainEnd(url))
    features.append(iframe(url))
    features.append(mouseOver(url))
    features.append(rightClick(url))
    features.append(forwarding(url))
    
    # Return 16 features
    return features

# --- API Endpoint ---
@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded. Check server logs.'}), 500
    try:
        data = request.get_json(force=True)
        url = data['url']
        
        # 1. Extract features
        raw_features = featureExtraction(url)
        
        # 2. Format for model
        features_array = [np.array(raw_features)]
        
        # 3. Predict
        prediction = model.predict(features_array)
        probability = model.predict_proba(features_array)[0]
        phishing_prob = round(probability[1] * 100, 2)
        
        # 4. Format features for display
        feature_names = [
            'Have_IP', 'Have_At', 'URL_Length', 'URL_Depth', 'Redirection', 
            'https_Domain', 'TinyURL', 'Prefix/Suffix', 'DNS_Record', 'Web_Traffic', 
            'Domain_Age', 'Domain_End', 'iFrame', 'Mouse_Over', 'Right_Click', 'Web_Forwards'
        ]
        feature_dict = dict(zip(feature_names, raw_features))
        
        # 5. Send JSON response back to the website
        return jsonify({
            'prediction': int(prediction[0]),
            'phishing_probability': phishing_prob,
            'features': feature_dict,
            'url': url
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Run the server
    app.run(host='0.0.0.0', port=5000, debug=False)