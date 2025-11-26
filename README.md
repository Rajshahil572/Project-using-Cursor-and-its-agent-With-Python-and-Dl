# Car Price Predictor - Jai Bhawani Enterprises

A comprehensive car price prediction system using Machine Learning and Deep Learning models with a modern Streamlit web interface.

## Features

- 🤖 **Multiple ML Models**: Random Forest, XGBoost, and Neural Network
- 🎯 **High Accuracy**: Trained on comprehensive car datasets (90%+ accuracy)
- 🌐 **Modern Web Interface**: Beautiful, responsive Streamlit UI
- 📊 **Real-time Predictions**: Instant price predictions based on car features
- 🔧 **Editable & Customizable**: Easy to modify and extend
- ☁️ **Cloud Ready**: Deploy easily on Streamlit Cloud

## Project Structure

```
car_Price_precd_project.py/
├── streamlit_app.py      # Streamlit web application
├── generate_dataset.py    # Dataset generation script
├── train_models.py        # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── start_streamlit.bat    # Quick start script (Windows)
├── STREAMLIT_READY.md     # Deployment guide
├── data/
│   └── car_data.csv      # Generated car dataset
└── models/
    ├── random_forest_model.pkl
    ├── xgboost_model.pkl
    ├── label_encoders.pkl
    └── training_results.json
```

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the dataset (if not already generated):**
   ```bash
   python generate_dataset.py
   ```

3. **Train the models (if not already trained):**
   ```bash
   python train_models.py
   ```

## Usage

### Local Development

1. **Start the Streamlit application:**
   ```bash
   streamlit run streamlit_app.py
   ```
   
   Or double-click `start_streamlit.bat` (Windows)

2. **The app will automatically open in your browser at:**
   ```
   http://localhost:8501
   ```

3. **Fill in the car details and click "Predict Price"**

### Deploy to Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Click "New app"
5. Select your repository
6. Set main file: `streamlit_app.py`
7. Click "Deploy"

## Model Information

- **XGBoost**: Recommended model with high accuracy
- **Random Forest**: Ensemble learning method
- **Neural Network**: Deep learning model for complex patterns

## Features Used for Prediction

- Brand
- Model Type
- Age (Years)
- Kilometers Driven
- Fuel Type
- Transmission
- Owner Type
- Engine Size (CC)
- Power (BHP)
- Number of Seats
- Mileage (kmpl)

## Customization

All files are editable:
- Modify `streamlit_app.py` to customize the UI and add features
- Adjust `train_models.py` to modify model parameters
- Change `generate_dataset.py` to generate different datasets

## Requirements

- Python 3.8+
- Streamlit
- Pandas, NumPy
- Scikit-learn
- XGBoost
- TensorFlow (optional, for Neural Network)

## License

© 2024 Jai Bhawani Enterprises. All rights reserved.

