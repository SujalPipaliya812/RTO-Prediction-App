import os
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model # type: ignore
import joblib
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# --- 🧠 Load Deep Learning Intelligence Models ---
ARTIFACT_DIR = '/Users/sujalpipaliya/data_rto/models'

try:
    print("Loading Core Deep Learning Model...")
    model = load_model(os.path.join(ARTIFACT_DIR, 'e2e_rto_dl_model.h5'))
    
    print("Loading Preprocessing Scalers...")
    scaler = joblib.load(os.path.join(ARTIFACT_DIR, 'robust_scaler.pkl'))
    
    print("Loading Feature Tensor Shape...")
    feature_columns = joblib.load(os.path.join(ARTIFACT_DIR, 'feature_columns.pkl'))
    
    print("✅ All Machine Learning Artifacts Loaded Successfully.")
except Exception as e:
    print(f"❌ Critical Error Loading Brain: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Grab raw human input from the website form
        data = request.json
        
        # Raw Numerics
        population = float(data.get('population', 2000000))
        distance_km = float(data.get('distance_km', 100))
        order_value = float(data.get('order_value', 1500))
        delivery_days = float(data.get('delivery_days', 2))
        total_past_orders = float(data.get('total_past_orders', 5))
        past_rto_count = float(data.get('past_rto_count', 0))
        last_order_returned = float(data.get('last_order_returned', 0))
        customer_age_days = float(data.get('customer_age_days', 100))
        
        kaggle_avg_income_index = float(data.get('kaggle_avg_income_index', 0.5))
        kaggle_inherent_rto_risk = float(data.get('kaggle_inherent_rto_risk', 0.2))

        # Raw Categoricals
        city = data.get('city', 'Delhi')
        location_type = data.get('location_type', 'Metro')
        payment_mode = data.get('payment_mode', 'COD')
        preferred_payment = data.get('preferred_payment', 'COD')
        kaggle_socioeconomic_tier = data.get('kaggle_socioeconomic_tier', 'Tier 2')
        kaggle_logistics_accessibility = data.get('kaggle_logistics_accessibility', 'Medium')
        
        # 2. ⚙️ INFERENCE FEATURE ENGINEERING (Calculated instantly behind the scenes)
        rto_rate = past_rto_count / max(total_past_orders, 1)
        high_value_cod = 1.0 if (order_value > 5000 and payment_mode == 'COD') else 0.0
        new_cod_customer = 1.0 if (customer_age_days < 30 and payment_mode == 'COD') else 0.0
        repeat_returner = 1.0 if past_rto_count >= 3 else 0.0
        cod_rto_interaction = past_rto_count * (1.0 if payment_mode == 'COD' else 0.0)

        # 3. Create the 50-Node Deep Learning Array (Zeroed out)
        input_data = pd.DataFrame(0.0, index=[0], columns=feature_columns)
        
        # 4. Fill Numerics
        input_data['population'] = population
        input_data['distance_km'] = distance_km
        input_data['order_value'] = order_value
        input_data['delivery_days'] = delivery_days
        input_data['total_past_orders'] = total_past_orders
        input_data['past_rto_count'] = past_rto_count
        input_data['last_order_returned'] = last_order_returned
        input_data['customer_age_days'] = customer_age_days
        input_data['rto_rate'] = rto_rate
        input_data['high_value_cod'] = high_value_cod
        input_data['new_cod_customer'] = new_cod_customer
        input_data['repeat_returner'] = repeat_returner
        input_data['cod_rto_interaction'] = cod_rto_interaction
        input_data['kaggle_avg_income_index'] = kaggle_avg_income_index
        input_data['kaggle_inherent_rto_risk'] = kaggle_inherent_rto_risk
        
        # 5. Execute Strict One-Hot Encoding Mappings
        cat_mappings = {
            f'city_{city}': 1.0,
            f'location_type_{location_type}': 1.0,
            f'payment_mode_{payment_mode}': 1.0,
            f'preferred_payment_{preferred_payment}': 1.0,
            f'kaggle_socioeconomic_tier_{kaggle_socioeconomic_tier}': 1.0,
            f'kaggle_logistics_accessibility_{kaggle_logistics_accessibility}': 1.0
        }
        
        for feature_key, value in cat_mappings.items():
            if feature_key in input_data.columns:
                input_data[feature_key] = value

        # 6. 🛡️ Scale using the Production RobustScaler
        X_scaled = scaler.transform(input_data)
        
        # 7. 🔥 Ignite Neural Network
        prediction_probability = float(model.predict(X_scaled, verbose=0)[0][0])
        predicted_class = 1 if prediction_probability > 0.5 else 0
        
        # Map Response
        risk_level = "HIGH RISK - RTO LIKELY 🚨" if predicted_class == 1 else "SAFE - DELIVERY EXPECTED ✅"
        confidence = (prediction_probability if predicted_class == 1 else (1 - prediction_probability)) * 100

        result = {
            'risk_status': risk_level,
            'confidence': f"{confidence:.2f}%",
            'probability_score': prediction_probability,
            'rto_label': predicted_class,
            'engineered_metrics': {
                'rto_rate_calculated': f"{rto_rate:.2f}",
                'high_value_cod_flag': high_value_cod,
                'cod_rto_interaction': cod_rto_interaction
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        logging.error(f"Inference Engine Crash: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)
