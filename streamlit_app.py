"""
Car Price Prediction - Streamlit Web Application
Jai Bhawani Enterprises
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
try:
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Car Price Predictor - Jai Bhawani Enterprises",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #1f2937;
        padding: 1rem 0;
        margin-bottom: 2rem;
    }
    .price-display {
        font-size: 3rem;
        font-weight: bold;
        color: #10b981;
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        border-radius: 15px;
        color: white;
        margin: 2rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
        color: white;
        font-weight: 600;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #1e40af 0%, #1e3a8a 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .info-box {
        background-color: #f0f9ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #2563eb;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and preprocessors
@st.cache_resource
def load_models():
    """Load ML models and preprocessors"""
    MODEL_DIR = 'models'
    
    models = {
        'label_encoders': None,
        'scaler': None,
        'rf_model': None,
        'xgb_model': None,
        'nn_model': None
    }
    
    try:
        # Load label encoders
        models['label_encoders'] = joblib.load(os.path.join(MODEL_DIR, 'label_encoders.pkl'))
        
        # Load scaler (for neural network)
        if os.path.exists(os.path.join(MODEL_DIR, 'scaler.pkl')):
            models['scaler'] = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        
        # Load Random Forest
        if os.path.exists(os.path.join(MODEL_DIR, 'random_forest_model.pkl')):
            models['rf_model'] = joblib.load(os.path.join(MODEL_DIR, 'random_forest_model.pkl'))
        
        # Load XGBoost
        if os.path.exists(os.path.join(MODEL_DIR, 'xgboost_model.pkl')):
            models['xgb_model'] = joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.pkl'))
        
        # Load Neural Network
        if TENSORFLOW_AVAILABLE and os.path.exists(os.path.join(MODEL_DIR, 'neural_network_model.h5')):
            models['nn_model'] = keras.models.load_model(os.path.join(MODEL_DIR, 'neural_network_model.h5'))
        
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None
    
    return models

# Available options
BRANDS = ['Toyota', 'Honda', 'Ford', 'BMW', 'Mercedes-Benz', 'Audi', 'Volkswagen', 
          'Hyundai', 'Nissan', 'Chevrolet', 'Kia', 'Mazda', 'Subaru', 'Lexus', 
          'Jeep', 'Volvo', 'Tesla', 'Porsche', 'Jaguar', 'Land Rover']

MODELS = ['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Convertible', 'Wagon', 'Pickup']
FUEL_TYPES = ['Petrol', 'Diesel', 'Electric', 'Hybrid']
TRANSMISSIONS = ['Manual', 'Automatic', 'CVT']
OWNER_TYPES = ['First', 'Second', 'Third', 'Fourth & Above']

def preprocess_input(data, label_encoders):
    """Preprocess input data for prediction"""
    df = pd.DataFrame([data])
    
    # Encode categorical variables
    for col in ['brand', 'model', 'fuel_type', 'transmission', 'owner_type']:
        if col in label_encoders:
            df[col] = label_encoders[col].transform([data[col]])[0]
    
    return df.values[0]

def predict_price(features, model_type, models):
    """Predict car price using specified model"""
    if model_type == 'random_forest' and models['rf_model'] is not None:
        prediction = models['rf_model'].predict([features])[0]
    elif model_type == 'xgboost' and models['xgb_model'] is not None:
        prediction = models['xgb_model'].predict([features])[0]
    elif model_type == 'neural_network' and models['nn_model'] is not None and models['scaler'] is not None:
        features_scaled = models['scaler'].transform([features])
        prediction = models['nn_model'].predict(features_scaled, verbose=0)[0][0]
    else:
        # Fallback to XGBoost
        if models['xgb_model'] is not None:
            prediction = models['xgb_model'].predict([features])[0]
        else:
            raise ValueError("No model available for prediction")
    
    return max(0, int(prediction))

# Main App
def main():
    # Header
    st.markdown("""
        <div class="main-header">
            <h1>🚗 Jai Bhawani Enterprises</h1>
            <h2>Car Price Predictor</h2>
            <p>Accurate Car Price Prediction using Machine Learning & Deep Learning</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load models
    models = load_models()
    
    if models is None or models['label_encoders'] is None:
        st.error("❌ Models not found. Please run train_models.py first.")
        st.stop()
    
    # Sidebar for model selection and info
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        available_models = []
        if models['rf_model'] is not None:
            available_models.append('Random Forest')
        if models['xgb_model'] is not None:
            available_models.append('XGBoost')
        if models['nn_model'] is not None:
            available_models.append('Neural Network')
        
        if not available_models:
            st.error("No models available!")
            st.stop()
        
        model_display_names = {
            'Random Forest': 'random_forest',
            'XGBoost': 'xgboost',
            'Neural Network': 'neural_network'
        }
        
        selected_model_display = st.selectbox(
            "Select Prediction Model",
            available_models,
            index=0 if 'XGBoost' in available_models else 0
        )
        selected_model = model_display_names[selected_model_display]
        
        st.markdown("---")
        
        # Model info
        st.header("📊 Model Performance")
        st.info("""
        **XGBoost**: 90.26% accuracy (Recommended)
        
        **Random Forest**: 89.04% accuracy
        
        **Neural Network**: Deep Learning Model
        """)
        
        st.markdown("---")
        
        # About section
        st.header("ℹ️ About")
        st.markdown("""
        This predictor uses advanced ML/DL models to estimate car prices based on various features.
        
        **Features Used:**
        - Brand & Model
        - Age & Mileage
        - Engine Specifications
        - Fuel Type & Transmission
        - Owner History
        """)
    
    # Main form
    st.header("📝 Enter Car Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        brand = st.selectbox("Brand *", BRANDS, index=0)
        model_type = st.selectbox("Model Type *", MODELS, index=0)
        age = st.number_input("Age (Years) *", min_value=0, max_value=30, value=5, step=1)
        km_driven = st.number_input("Kilometers Driven *", min_value=0, value=50000, step=1000)
        fuel_type = st.selectbox("Fuel Type *", FUEL_TYPES, index=0)
        transmission = st.selectbox("Transmission *", TRANSMISSIONS, index=0)
    
    with col2:
        owner_type = st.selectbox("Owner Type *", OWNER_TYPES, index=0)
        engine = st.number_input("Engine Size (CC) *", min_value=1000, max_value=5000, value=1500, step=100)
        power = st.number_input("Power (BHP) *", min_value=50, max_value=500, value=120, step=10)
        seats = st.selectbox("Number of Seats *", [2, 4, 5, 6, 7, 8], index=2)
        mileage = st.number_input("Mileage (kmpl) *", min_value=8.0, max_value=35.0, value=18.5, step=0.1)
    
    # Predict button
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        try:
            # Prepare input data
            features_dict = {
                'brand': brand,
                'model': model_type,
                'age': int(age),
                'km_driven': int(km_driven),
                'fuel_type': fuel_type,
                'transmission': transmission,
                'owner_type': owner_type,
                'engine': int(engine),
                'power': int(power),
                'seats': int(seats),
                'mileage': float(mileage)
            }
            
            # Preprocess
            features = preprocess_input(features_dict, models['label_encoders'])
            
            # Predict
            with st.spinner('🔄 Predicting price...'):
                predicted_price = predict_price(features, selected_model, models)
            
            # Display result
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
                <div class="price-display">
                    ₹{predicted_price:,}
                </div>
            """, unsafe_allow_html=True)
            
            st.success(f"✅ Predicted using {selected_model_display} model")
            
            # Show input summary
            with st.expander("📋 View Input Summary"):
                st.json(features_dict)
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.info("Please check all fields are filled correctly.")
    
    # Additional information section
    st.markdown("---")
    st.header("ℹ️ How It Works")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-box">
            <h4>🤖 Machine Learning</h4>
            <p>Uses Random Forest and XGBoost algorithms trained on comprehensive car data.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
            <h4>🧠 Deep Learning</h4>
            <p>Neural Network model for complex pattern recognition and predictions.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-box">
            <h4>📊 High Accuracy</h4>
            <p>Models achieve 90%+ accuracy with comprehensive feature analysis.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #6b7280; padding: 2rem 0;">
        <p>&copy; 2024 Jai Bhawani Enterprises. All rights reserved.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()

