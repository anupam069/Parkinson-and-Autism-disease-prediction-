import streamlit as st
import pandas as pd
import joblib
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
import os
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# MODIFIED IMPORTS - Using only PIL instead of OpenCV
from PIL import Image
import tempfile
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# Set page configuration
st.set_page_config(
    page_title="NeuroCare AI - Medical Diagnosis System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional medical styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 300;
    }
    .sub-header {
        font-size: 1.4rem;
        color: #2E86AB;
        border-bottom: 2px solid #2E86AB;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
        font-weight: 400;
    }
    .parkinson-sub-header {
        font-size: 1.4rem;
        color: #8E44AD;
        border-bottom: 2px solid #8E44AD;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
        font-weight: 400;
    }
    .image-sub-header {
        font-size: 1.4rem;
        color: #E67E22;
        border-bottom: 2px solid #E67E22;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
        font-weight: 400;
    }
    .ensemble-sub-header {
        font-size: 1.4rem;
        color: #27AE60;
        border-bottom: 2px solid #27AE60;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
        font-weight: 400;
    }
    .card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #2E86AB;
    }
    .parkinson-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #8E44AD;
    }
    .image-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #E67E22;
    }
    .ensemble-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #27AE60;
    }
    .metric-card {
        background: linear-gradient(135deg, #2E86AB, #A8DADC);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .parkinson-metric-card {
        background: linear-gradient(135deg, #8E44AD, #BB8FCE);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .image-metric-card {
        background: linear-gradient(135deg, #E67E22, #F39C12);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .ensemble-metric-card {
        background: linear-gradient(135deg, #27AE60, #58D68D);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .severity-card {
        background: linear-gradient(135deg, #27AE60, #58D68D);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .moderate-card {
        background: linear-gradient(135deg, #F39C12, #F7DC6F);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .severe-card {
        background: linear-gradient(135deg, #E74C3C, #EC7063);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .prediction-positive {
        background: linear-gradient(135deg, #FF6B6B, #FF8E8E);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-negative {
        background: linear-gradient(135deg, #4CAF50, #66BB6A);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .parkinson-positive {
        background: linear-gradient(135deg, #E74C3C, #EC7063);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .parkinson-negative {
        background: linear-gradient(135deg, #27AE60, #58D68D);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .image-positive {
        background: linear-gradient(135deg, #E74C3C, #EC7063);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .image-negative {
        background: linear-gradient(135deg, #27AE60, #58D68D);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .ensemble-positive {
        background: linear-gradient(135deg, #E74C3C, #EC7063);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .ensemble-negative {
        background: linear-gradient(135deg, #27AE60, #58D68D);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .stButton>button {
        background: linear-gradient(135deg, #2E86AB, #A8DADC);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        width: 100%;
    }
    .parkinson-button {
        background: linear-gradient(135deg, #8E44AD, #BB8FCE) !important;
    }
    .image-button {
        background: linear-gradient(135deg, #E67E22, #F39C12) !important;
    }
    .ensemble-button {
        background: linear-gradient(135deg, #27AE60, #58D68D) !important;
    }
    /* Custom scrollable dropdown */
    .streamlit-selectbox > div > div {
        max-height: 200px;
        overflow-y: auto;
    }
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 1rem;
        margin: 1rem 0;
    }
    .feature-item {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #8E44AD;
    }
    .stage-indicator {
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
        margin: 0.5rem 0;
    }
    .stage-early {
        background: #27AE60;
        color: white;
    }
    .stage-mild {
        background: #F39C12;
        color: white;
    }
    .stage-moderate {
        background: #E67E22;
        color: white;
    }
    .stage-advanced {
        background: #E74C3C;
        color: white;
    }
    .stage-severe {
        background: #C0392B;
        color: white;
    }
    .algorithm-step {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #3498DB;
    }
    .methodology-box {
        background: linear-gradient(135deg, #3498DB, #5DADE2);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .ensemble-methodology-box {
        background: linear-gradient(135deg, #27AE60, #58D68D);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Initialize session state
if "autism_patients" not in st.session_state:
    st.session_state.autism_patients = {}
if "parkinson_patients" not in st.session_state:
    st.session_state.parkinson_patients = {}
if "parkinson_image_patients" not in st.session_state:
    st.session_state.parkinson_image_patients = {}
if "parkinson_ensemble_patients" not in st.session_state:
    st.session_state.parkinson_ensemble_patients = {}
if "current_patient_id" not in st.session_state:
    st.session_state.current_patient_id = None
if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"


# Clinical staging algorithm
def clinical_staging_algorithm(motor_updrs, non_motor_updrs, total_updrs):
    """
    REAL clinical staging based on UPDRS scores
    Based on Movement Disorder Society guidelines
    """
    if total_updrs < 15:
        return {
            "stage": "Stage 1 - Early",
            "hoehn_yahr": "1-2",
            "characteristics": "Mild symptoms, unilateral involvement",
            "recommendations": [
                "Regular monitoring every 6-12 months",
                "Physical activity and exercise program",
                "Consider MAO-B inhibitors if symptoms affect quality of life",
            ],
            "severity_color": "stage-early",
        }
    elif total_updrs < 35:
        return {
            "stage": "Stage 2 - Mild",
            "hoehn_yahr": "2",
            "characteristics": "Bilateral involvement, minimal functional impairment",
            "recommendations": [
                "Levodopa therapy initiation",
                "Physical therapy consultation",
                "Speech therapy assessment",
            ],
            "severity_color": "stage-mild",
        }
    elif total_updrs < 55:
        return {
            "stage": "Stage 3 - Moderate",
            "hoehn_yahr": "3",
            "characteristics": "Moderate impairment, postural instability",
            "recommendations": [
                "Optimize levodopa regimen",
                "Add dopamine agonists if appropriate",
                "Intensive physical therapy",
            ],
            "severity_color": "stage-moderate",
        }
    elif total_updrs < 75:
        return {
            "stage": "Stage 4 - Advanced",
            "hoehn_yahr": "4",
            "characteristics": "Severe disability, requires assistance",
            "recommendations": [
                "Specialist referral",
                "Advanced therapy options evaluation",
                "Comprehensive care planning",
            ],
            "severity_color": "stage-advanced",
        }
    else:
        return {
            "stage": "Stage 5 - Severe",
            "hoehn_yahr": "5",
            "characteristics": "Wheelchair bound or bedridden",
            "recommendations": [
                "Palliative care consultation",
                "24-hour assistance required",
                "Symptom management focus",
            ],
            "severity_color": "stage-severe",
        }


# Load models
@st.cache_resource
def load_autism_model():
    try:
        model = joblib.load("models/best_model.pkl")
        return model
    except Exception as e:
        st.error(f"Error loading Autism model: {e}")
        return None


@st.cache_resource
def load_parkinson_models():
    """Load individual Parkinson's models"""
    try:
        model_dir = "models"
        models = {}

        # Load classification model
        classifier_path = os.path.join(model_dir, "parkinson_classifier_96.6.pkl")
        if os.path.exists(classifier_path):
            models["classifier"] = joblib.load(classifier_path)
            st.success("✅ Loaded Parkinson's voice classifier")
        else:
            # Fallback to original model
            classifier_path = os.path.join(model_dir, "parkinsons_model_the_best.sav")
            with open(classifier_path, "rb") as file:
                models["classifier"] = pickle.load(file)
            st.success("✅ Loaded original Parkinson's model")

        # Try to load severity model components
        severity_model_path = os.path.join(model_dir, "severity_regressor.pkl")
        severity_scaler_path = os.path.join(model_dir, "regression_scaler.pkl")

        if os.path.exists(severity_model_path) and os.path.exists(severity_scaler_path):
            models["severity_model"] = joblib.load(severity_model_path)
            models["severity_scaler"] = joblib.load(severity_scaler_path)
            st.success("✅ Loaded severity assessment model")
        else:
            st.info("⚠️ Severity model not found - using basic detection only")

        # Load classification scaler
        scaler_path = os.path.join(model_dir, "classification_scaler.pkl")
        if os.path.exists(scaler_path):
            models["classification_scaler"] = joblib.load(scaler_path)
            st.success("✅ Loaded voice feature scaler")
        else:
            # Create fallback scaler
            models["classification_scaler"] = MinMaxScaler((-1, 1))
            min_values = [
                88.333,
                102.145,
                65.476,
                0.00168,
                0.000007,
                0.000680,
                0.000895,
                0.002040,
                0.00954,
                0.085,
                0.00455,
                0.00557,
                0.00719,
                0.01364,
                0.00065,
                8.441,
                0.256570,
                0.574282,
                -11.423900,
                0.006274,
                1.423287,
                0.044539,
            ]
            max_values = [
                260.105,
                592.030,
                239.170,
                0.03316,
                0.000260,
                0.02144,
                0.01958,
                0.06433,
                0.11908,
                1.302,
                0.05647,
                0.07946,
                0.13778,
                0.16942,
                0.48873,
                33.047,
                0.685151,
                0.825288,
                -2.434031,
                0.450493,
                3.671155,
                0.527367,
            ]
            training_dummy_data = np.array([min_values, max_values])
            models["classification_scaler"].fit(training_dummy_data)

        return models

    except Exception as e:
        st.error(f"Error loading Parkinson's models: {e}")
        return None


# Load Parkinson's Image Model
@st.cache_resource
def load_parkinson_image_model():
    """Load the trained ResNet50 model for image classification"""
    try:
        model_dir = "models"

        # Try different possible model paths
        model_paths = [
            os.path.join(model_dir, "parkinson_classifier_final.h5"),
            os.path.join(model_dir, "best_parkinson_model.h5"),
        ]

        model = None
        for path in model_paths:
            if os.path.exists(path):
                model = load_model(path)
                st.success(
                    f"✅ Loaded Parkinson's image model from: {os.path.basename(path)}"
                )
                break

        if model is None:
            st.error("❌ No Parkinson's image model found.")
            return None

        return model

    except Exception as e:
        st.error(f"Error loading Parkinson's image model: {e}")
        return None


# Image Preprocessing Function using only PIL
def preprocess_image_resnet(image_path):
    """Preprocess image for ResNet50 model using PIL only"""
    try:
        # Read image using PIL
        img = Image.open(image_path)

        # Convert to RGB if needed
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize to model input size
        img = img.resize((224, 224))

        # Convert to numpy array
        img_array = np.array(img)

        # Apply ResNet50 preprocessing
        img_array = preprocess_input(img_array)

        # Expand dimensions for model input
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        st.error(f"❌ Error preprocessing image: {e}")
        return None


# Image Prediction Function
def predict_parkinson_image(model, image_path):
    """Make Parkinson's prediction using image model"""
    try:
        # Preprocess image
        processed_img = preprocess_image_resnet(image_path)
        if processed_img is None:
            return None

        # Make prediction
        prediction = model.predict(processed_img, verbose=0)[0][0]

        # Determine class and confidence
        if prediction > 0.5:
            label = "Parkinson's Detected"
            confidence = float(prediction)
        else:
            label = "No Parkinson's Detected"
            confidence = 1 - float(prediction)

        return {
            "label": label,
            "confidence": confidence,
            "raw_prediction": float(prediction),
        }

    except Exception as e:
        st.error(f"Error in image prediction: {e}")
        return None


# Ensemble System Class
class ParkinsonEnsembleSystem:
    def __init__(self, voice_models, image_model):
        """Initialize ensemble system with both voice and image models"""
        self.voice_models = voice_models
        self.image_model = image_model

        # Ensemble weights (adjust based on validation performance)
        self.voice_weight = 0.50  # 50% weight to voice model (96.6% accuracy)
        self.image_weight = 0.50  # 50% weight to image model

    def preprocess_image(self, image):
        """Preprocess image for ResNet50 model using PIL"""
        try:
            if isinstance(image, str):
                img = Image.open(image)
            else:
                img = image

            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize((224, 224))
            img_array = np.array(img)
            img_array = preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)
            return img_array
        except Exception as e:
            raise Exception(f"Image preprocessing failed: {e}")

    def predict_voice(self, voice_features):
        """Predict using voice model"""
        try:
            # Scale features
            scaled_features = self.voice_models["classification_scaler"].transform(
                [voice_features]
            )

            # Get prediction and probability
            prediction = self.voice_models["classifier"].predict(scaled_features)[0]
            probability = self.voice_models["classifier"].predict_proba(
                scaled_features
            )[0][1]

            return {
                "prediction": bool(prediction),
                "probability": float(probability),
                "confidence": float(probability),
            }
        except Exception as e:
            raise Exception(f"Voice prediction failed: {e}")

    def predict_image(self, image):
        """Predict using image model"""
        try:
            processed_img = self.preprocess_image(image)
            prediction = self.image_model.predict(processed_img, verbose=0)[0][0]

            # Determine class and confidence
            if prediction > 0.5:
                label = True
                confidence = float(prediction)
            else:
                label = False
                confidence = 1 - float(prediction)

            return {
                "prediction": label,
                "probability": float(prediction),
                "confidence": confidence,
            }
        except Exception as e:
            raise Exception(f"Image prediction failed: {e}")

    def predict_severity(self, voice_features):
        """Predict severity using voice features"""
        if "severity_model" not in self.voice_models:
            return None

        try:
            scaled_features = self.voice_models["severity_scaler"].transform(
                [voice_features]
            )
            severity_pred = self.voice_models["severity_model"].predict(
                scaled_features
            )[0]

            motor_score = max(5, min(severity_pred[0], 50))
            non_motor_score = max(3, min(severity_pred[1], 50))
            total_score = motor_score + non_motor_score

            return {
                "motor_updrs": float(motor_score),
                "non_motor_updrs": float(non_motor_score),
                "total_score": float(total_score),
            }
        except Exception as e:
            print(f"Severity prediction failed: {e}")
            return None

    def ensemble_predict(self, voice_features, image):
        """Make ensemble prediction combining voice and image models"""

        # Get individual predictions
        voice_result = self.predict_voice(voice_features)
        image_result = self.predict_image(image)

        # Calculate ensemble probability
        ensemble_prob = (
            self.voice_weight * voice_result["probability"]
            + self.image_weight * image_result["probability"]
        )

        # Determine final prediction
        final_prediction = ensemble_prob > 0.5

        # Calculate ensemble confidence (weighted average)
        ensemble_confidence = (
            self.voice_weight * voice_result["confidence"]
            + self.image_weight * image_result["confidence"]
        )

        # Get severity assessment if Parkinson's detected
        severity_info = None
        if final_prediction:
            severity_info = self.predict_severity(voice_features)

        return {
            "ensemble_prediction": final_prediction,
            "ensemble_confidence": ensemble_confidence,
            "ensemble_probability": ensemble_prob,
            "voice_prediction": voice_result,
            "image_prediction": image_result,
            "severity_assessment": severity_info,
            "weights_used": {"voice": self.voice_weight, "image": self.image_weight},
        }


# Load Ensemble System
@st.cache_resource
def load_ensemble_system():
    """Load the ensemble system combining voice and image models"""
    try:
        voice_models = load_parkinson_models()
        image_model = load_parkinson_image_model()

        if voice_models is None or image_model is None:
            st.error("❌ Cannot load ensemble system - missing component models")
            return None

        ensemble_system = ParkinsonEnsembleSystem(voice_models, image_model)
        st.success("✅ Ensemble system loaded successfully!")
        return ensemble_system

    except Exception as e:
        st.error(f"Error loading ensemble system: {e}")
        return None


# Initialize models
autism_model = load_autism_model()
parkinson_models = load_parkinson_models()
parkinson_image_model = load_parkinson_image_model()
ensemble_system = load_ensemble_system()

# Initialize LabelEncoders for Autism
label_encoders = {}


def apply_label_encoding(df):
    for col in [
        "Gender",
        "Ethnicity",
        "Jaundice",
        "Autism",
        "Country",
        "Used_app_before",
        "Age_desc",
        "Relation",
    ]:
        label_encoders[col] = LabelEncoder()
        df[col] = label_encoders[col].fit_transform(df[col])
    return df


# Define dropdown options
COUNTRIES = [
    "United States",
    "India",
    "United Kingdom",
    "Canada",
    "Australia",
    "Germany",
    "France",
    "Italy",
    "Spain",
    "Brazil",
    "Mexico",
    "Russia",
    "China",
    "Japan",
    "South Korea",
    "Singapore",
    "Malaysia",
    "Thailand",
    "Vietnam",
    "Philippines",
    "Indonesia",
    "Pakistan",
    "Bangladesh",
    "Sri Lanka",
    "Nepal",
    "Bhutan",
    "Afghanistan",
    "Iran",
    "Iraq",
    "Saudi Arabia",
    "United Arab Emirates",
    "Qatar",
    "Kuwait",
    "Oman",
    "South Africa",
    "Nigeria",
    "Kenya",
    "Egypt",
    "Morocco",
    "Ethiopia",
    "Ghana",
    "Uganda",
    "Tanzania",
    "Argentina",
    "Chile",
    "Colombia",
    "Peru",
    "Venezuela",
    "New Zealand",
    "Ireland",
    "Netherlands",
    "Belgium",
    "Switzerland",
    "Austria",
    "Sweden",
    "Norway",
    "Denmark",
    "Finland",
    "Poland",
    "Ukraine",
    "Turkey",
    "Greece",
    "Portugal",
    "Israel",
    "Lebanon",
    "Jordan",
    "Syria",
    "Yemen",
    "Algeria",
    "Libya",
    "Sudan",
    "Angola",
    "Mozambique",
    "Zambia",
    "Zimbabwe",
    "Madagascar",
    "Cameroon",
    "Senegal",
    "Mali",
    "Other",
]

ETHNICITIES = [
    "White-European",
    "Asian",
    "Black",
    "Hispanic",
    "Latino",
    "Middle Eastern",
    "Mixed",
    "Pacific Islander",
    "South Asian",
    "Southeast Asian",
    "Native American",
    "Aboriginal",
    "Caribbean",
    "African",
    "European",
    "East Asian",
    "West Asian",
    "North African",
    "Central Asian",
    "Other",
]

AGE_DESCRIPTIONS = [
    "0-2 years",
    "3-5 years",
    "6-11 years",
    "12-16 years",
    "17-21 years",
    "22-25 years",
    "26-30 years",
    "31-35 years",
    "36-40 years",
    "41-45 years",
    "46-50 years",
    "51-55 years",
    "56-60 years",
    "61-65 years",
    "66-70 years",
    "71-75 years",
    "76-80 years",
    "81-85 years",
    "86-90 years",
    "91-95 years",
    "96-100 years",
    "18 and more",
    "4-11 years",
    "12-16 years",
    "17-21 years",
    "22-25 years",
    "26-30 years",
    "30+ years",
]

RELATIONS = [
    "Self",
    "Parent",
    "Healthcare Professional",
    "Relative",
    "Friend",
    "Teacher",
    "Caregiver",
    "Guardian",
    "Sibling",
    "Spouse",
    "Partner",
    "Other Family Member",
    "Social Worker",
    "Therapist",
    "Doctor",
    "Nurse",
    "Other",
]

RESULTS = list(range(0, 21))  # 0 to 20


# Homepage
def show_homepage():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            '<h1 class="main-header">NeuroCare AI - Medical Diagnosis System</h1>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="text-align: center; font-size: 1.2rem; color: #666;">Advanced Parkinson\'s & Autism Detection</p>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Quick Stats
    col1, col2, col3, col4 = st.columns(4)

    total_autism = len(st.session_state.autism_patients)
    total_parkinson = len(st.session_state.parkinson_patients)
    total_parkinson_image = len(st.session_state.parkinson_image_patients)
    total_ensemble = len(st.session_state.parkinson_ensemble_patients)

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            "Total Patients",
            total_autism + total_parkinson + total_parkinson_image + total_ensemble,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Autism Assessments", total_autism)
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="parkinson-metric-card">', unsafe_allow_html=True)
        st.metric("Parkinson's Voice Tests", total_parkinson)
        st.markdown("</div>", unsafe_allow_html=True)

    with col4:
        st.markdown('<div class="ensemble-metric-card">', unsafe_allow_html=True)
        st.metric("Comprehensive Analyses", total_ensemble)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # Features Section
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("### Autism Spectrum Analysis")
        st.markdown(
            """
        - Behavioral assessment scoring (A1-A10)
        - Demographic and genetic factors
        - Real-time ML predictions
        - Progress tracking
        """
        )
        if st.button("Start Autism Assessment", key="home_autism"):
            st.session_state.current_page = "Autism Assessment"
            st.rerun()

    with col2:
        st.markdown("### Parkinson's Voice Analysis")
        st.markdown(
            """
        - **96.6% Accuracy Detection**
        - **Severity Assessment (UPDRS Scores)**
        - **Clinical Staging & Recommendations**
        - **22 Voice Parameter Analysis**
        - **Motor & Non-Motor Symptom Tracking**
        """
        )
        if st.button(
            "Start Parkinson's Voice Test",
            key="home_parkinson",
            use_container_width=True,
        ):
            st.session_state.current_page = "Parkinson's Assessment"
            st.rerun()

    with col3:
        st.markdown("### Parkinson's Image Analysis")
        st.markdown(
            """
        - **Deep Learning ResNet50 Model**
        - **Image-based Detection**
        - **High Confidence Predictions**
        - **Medical Image Analysis**
        - **Visual Symptom Assessment**
        """
        )
        if st.button(
            "Start Parkinson's Image Test",
            key="home_parkinson_image",
            use_container_width=True,
        ):
            st.session_state.current_page = "Parkinson's Image Assessment"
            st.rerun()

    with col4:
        st.markdown("### 🎯 Comprehensive Analysis")
        st.markdown(
            """
        - **🔬 Multi-Modal Ensemble System**
        - **🎤 Voice + 🖼️ Image Combined**
        - **🎯 Highest Accuracy & Reliability**
        - **📈 Enhanced Severity Assessment**
        - **⚕️ Comprehensive Clinical Insights**
        """
        )
        if st.button(
            "Start Comprehensive Analysis",
            key="home_ensemble",
            use_container_width=True,
        ):
            st.session_state.current_page = "Parkinson's Ensemble Assessment"
            st.rerun()

    # Recent Activity
    st.markdown("### 📊 Recent Activity")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**Recent Autism Assessments**")
        if st.session_state.autism_patients:
            recent_autism = list(st.session_state.autism_patients.values())[-3:]
            for patient in reversed(recent_autism):
                if patient.get("records") and len(patient["records"]) > 0:
                    latest_record = patient["records"][-1]
                    st.write(
                        f"**{patient['name']}** - {latest_record['timestamp']} - {latest_record['prediction']}"
                    )
                else:
                    st.write(f"**{patient['name']}** - No assessments")
        else:
            st.info("No autism assessments yet")

    with col2:
        st.markdown("**Recent Parkinson's Voice Tests**")
        if st.session_state.parkinson_patients:
            recent_parkinson = list(st.session_state.parkinson_patients.values())[-3:]
            for patient in reversed(recent_parkinson):
                if patient.get("records") and len(patient["records"]) > 0:
                    latest_record = patient["records"][-1]
                    status_icon = (
                        "🔴" if latest_record.get("prediction") == "Positive" else "🟢"
                    )
                    severity_info = ""
                    if latest_record.get("motor_updrs"):
                        severity_info = (
                            f" | UPDRS: {latest_record.get('total_score', 'N/A')}"
                        )
                    st.write(
                        f"**{patient['name']}** - {latest_record['timestamp']} - {status_icon} {latest_record['prediction']}{severity_info}"
                    )
                else:
                    st.write(f"**{patient['name']}** - No tests")
        else:
            st.info("No Parkinson's voice tests yet")

    with col3:
        st.markdown("**Recent Parkinson's Image Tests**")
        if st.session_state.parkinson_image_patients:
            recent_parkinson_image = list(
                st.session_state.parkinson_image_patients.values()
            )[-3:]
            for patient in reversed(recent_parkinson_image):
                if patient.get("records") and len(patient["records"]) > 0:
                    latest_record = patient["records"][-1]
                    status_icon = (
                        "🔴"
                        if latest_record.get("prediction") == "Parkinson's Detected"
                        else "🟢"
                    )
                    confidence_info = (
                        f" | Confidence: {latest_record.get('confidence', 0)*100:.1f}%"
                    )
                    st.write(
                        f"**{patient['name']}** - {latest_record['timestamp']} - {status_icon} {latest_record['prediction']}{confidence_info}"
                    )
                else:
                    st.write(f"**{patient['name']}** - No tests")
        else:
            st.info("No Parkinson's image tests yet")

    with col4:
        st.markdown("**Recent Comprehensive Analyses**")
        if st.session_state.parkinson_ensemble_patients:
            recent_ensemble = list(
                st.session_state.parkinson_ensemble_patients.values()
            )[-3:]
            for patient in reversed(recent_ensemble):
                if patient.get("records") and len(patient["records"]) > 0:
                    latest_record = patient["records"][-1]
                    status_icon = (
                        "🔴" if latest_record.get("ensemble_prediction") else "🟢"
                    )
                    confidence_info = f" | Confidence: {latest_record.get('ensemble_confidence', 0)*100:.1f}%"
                    prediction_text = (
                        "Parkinson's"
                        if latest_record.get("ensemble_prediction")
                        else "Healthy"
                    )
                    st.write(
                        f"**{patient['name']}** - {latest_record['timestamp']} - {status_icon} {prediction_text}{confidence_info}"
                    )
                else:
                    st.write(f"**{patient['name']}** - No tests")
        else:
            st.info("No comprehensive analyses yet")


# Patient Management
def manage_patient(disease_type):
    st.markdown(
        f'<div class="sub-header"> Patient Management - {disease_type}</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Register New Patient")
        patient_id = st.text_input("Patient ID", key=f"{disease_type}_id")
        patient_name = st.text_input("Full Name", key=f"{disease_type}_name")
        patient_age = st.number_input(
            "Age", min_value=0, max_value=120, key=f"{disease_type}_age"
        )
        patient_gender = st.selectbox(
            "Gender", ["Male", "Female", "Other"], key=f"{disease_type}_gender"
        )

        if st.button("Register Patient", key=f"register_{disease_type}"):
            if patient_id and patient_name:
                patient_data = {
                    "name": patient_name,
                    "age": patient_age,
                    "gender": patient_gender,
                    "records": [],
                }
                if disease_type == "Autism":
                    st.session_state.autism_patients[patient_id] = patient_data
                elif disease_type == "Parkinson's":
                    st.session_state.parkinson_patients[patient_id] = patient_data
                elif disease_type == "Parkinson's Image":
                    st.session_state.parkinson_image_patients[patient_id] = patient_data
                else:  # Ensemble
                    st.session_state.parkinson_ensemble_patients[patient_id] = (
                        patient_data
                    )
                st.session_state.current_patient_id = patient_id
                st.success(f"Patient {patient_name} registered successfully!")

    with col2:
        st.markdown("### Select Existing Patient")
        if disease_type == "Autism":
            patients = st.session_state.autism_patients
        elif disease_type == "Parkinson's":
            patients = st.session_state.parkinson_patients
        elif disease_type == "Parkinson's Image":
            patients = st.session_state.parkinson_image_patients
        else:  # Ensemble
            patients = st.session_state.parkinson_ensemble_patients

        if patients:
            patient_options = {
                f"{pid} - {info['name']}": pid for pid, info in patients.items()
            }
            selected_patient = st.selectbox(
                "Choose Patient",
                list(patient_options.keys()),
                key=f"select_{disease_type}",
            )
            if st.button("Load Patient", key=f"load_{disease_type}"):
                st.session_state.current_patient_id = patient_options[selected_patient]
                st.success(f"Loaded patient data")
        else:
            st.info("No patients registered yet")


# Parkinson's Prediction Function
def predict_parkinson(input_values):
    """Make Parkinson's prediction using individual models"""
    if parkinson_models is None:
        return {
            "success": False,
            "error": "Models not loaded",
            "has_parkinsons": False,
            "confidence": 0.0,
        }

    try:
        # Prepare input array
        input_array = np.array(input_values).reshape(1, -1)

        # Scale features for classification
        scaled_input = parkinson_models["classification_scaler"].transform(input_array)

        # Disease detection
        disease_prob = parkinson_models["classifier"].predict_proba(scaled_input)[0, 1]
        has_disease = parkinson_models["classifier"].predict(scaled_input)[0]

        result = {
            "success": True,
            "has_parkinsons": bool(has_disease),
            "confidence": float(disease_prob),
            "detection_accuracy": 0.966,
        }

        # Severity assessment if available and disease detected
        if (
            has_disease
            and "severity_model" in parkinson_models
            and "severity_scaler" in parkinson_models
        ):
            try:
                scaled_input_reg = parkinson_models["severity_scaler"].transform(
                    input_array
                )
                severity_pred = parkinson_models["severity_model"].predict(
                    scaled_input_reg
                )[0]

                motor_score = max(5, min(severity_pred[0], 50))
                non_motor_score = max(3, min(severity_pred[1], 50))
                total_score = motor_score + non_motor_score

                # Clinical staging
                staging = clinical_staging_algorithm(
                    motor_score, non_motor_score, total_score
                )

                result.update(
                    {
                        "motor_updrs": float(motor_score),
                        "non_motor_updrs": float(non_motor_score),
                        "total_score": float(total_score),
                        "clinical_staging": staging,
                    }
                )
            except Exception as e:
                st.warning(f"Severity assessment unavailable: {str(e)}")

        return result

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "has_parkinsons": False,
            "confidence": 0.0,
        }


# Display Parkinson's results
def display_parkinson_results(result):
    """Display comprehensive Parkinson's results"""
    if not result.get("success", True):
        st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        return

    if result["has_parkinsons"]:
        st.markdown('<div class="parkinson-positive">', unsafe_allow_html=True)
        st.error("##  RESULT: PARKINSON'S DETECTED")
        st.write(f"**Confidence Level:** {result['confidence']*100:.2f}%")
        st.write(f"**Model Accuracy:** 96.6%")
        st.markdown("</div>", unsafe_allow_html=True)

        # Severity Information
        if result.get("motor_updrs") is not None:
            st.markdown("### 📈 Disease Severity Assessment")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown('<div class="severity-card">', unsafe_allow_html=True)
                st.metric("Motor UPDRS", f"{result['motor_updrs']:.1f}/50")
                st.markdown("</div>", unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="severity-card">', unsafe_allow_html=True)
                st.metric("Non-Motor UPDRS", f"{result['non_motor_updrs']:.1f}/50")
                st.markdown("</div>", unsafe_allow_html=True)
            with col3:
                total_score = result["total_score"]
                if total_score < 50:
                    card_class = "severity-card"
                elif total_score < 75:
                    card_class = "moderate-card"
                else:
                    card_class = "severe-card"
                st.markdown(f'<div class="{card_class}">', unsafe_allow_html=True)
                st.metric("Total UPDRS", f"{total_score:.1f}/100")
                st.markdown("</div>", unsafe_allow_html=True)

            # Clinical Staging
            if result.get("clinical_staging"):
                staging = result["clinical_staging"]
                st.markdown("### ⚕️ Clinical Staging")

                st.markdown(
                    f'<div class="stage-indicator {staging["severity_color"]}">',
                    unsafe_allow_html=True,
                )
                st.write(
                    f"**{staging['stage']}** | Hoehn & Yahr: {staging['hoehn_yahr']}"
                )
                st.markdown("</div>", unsafe_allow_html=True)

                st.info(f"**Characteristics:** {staging['characteristics']}")

                st.markdown("### 💡 Clinical Recommendations")
                for i, rec in enumerate(staging["recommendations"], 1):
                    st.write(f"{i}. {rec}")

            # Severity visualization
            st.markdown("### 📊 Severity Breakdown")
            severity_data = pd.DataFrame(
                {
                    "Domain": ["Motor Symptoms", "Non-Motor Symptoms", "Total Score"],
                    "Score": [
                        result["motor_updrs"],
                        result["non_motor_updrs"],
                        result["total_score"] / 2,
                    ],
                    "Max_Score": [50, 50, 50],
                }
            )

            fig = px.bar(
                severity_data,
                x="Domain",
                y="Score",
                title="Symptom Domain Severity Scores",
                color="Domain",
                color_discrete_map={
                    "Motor Symptoms": "#E74C3C",
                    "Non-Motor Symptoms": "#3498DB",
                    "Total Score": "#8E44AD",
                },
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.markdown('<div class="parkinson-negative">', unsafe_allow_html=True)
        st.success("## ✅ RESULT: NO PARKINSON'S DETECTED")
        st.write(f"**Confidence Level:** {result['confidence']*100:.2f}%")
        st.write(f"**Model Accuracy:** 96.6%")
        st.write("**Status:** Voice parameters within normal range")
        st.markdown("</div>", unsafe_allow_html=True)

        st.info(
            "💚 **Recommendation:** Maintain regular health check-ups and continue monitoring"
        )

    # Confidence visualization
    st.markdown("### 🎯 Prediction Confidence")
    prob_data = pd.DataFrame(
        {
            "Outcome": ["Healthy", "Parkinson's"],
            "Probability": [1 - result["confidence"], result["confidence"]],
        }
    )

    fig = px.bar(
        prob_data,
        x="Outcome",
        y="Probability",
        color="Outcome",
        color_discrete_map={"Healthy": "#27AE60", "Parkinson's": "#E74C3C"},
        text_auto=".1%",
    )
    fig.update_layout(title="Diagnostic Confidence Distribution", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# Display Parkinson's Image Results
def display_parkinson_image_results(result, image):
    """Display Parkinson's image analysis results"""
    if result is None:
        st.error("❌ Image analysis failed")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📷 Uploaded Image")
        st.image(image, use_container_width=True, caption="Medical Image for Analysis")

    with col2:
        st.markdown("### 🎯 Analysis Results")

        if result["label"] == "Parkinson's Detected":
            st.markdown('<div class="image-positive">', unsafe_allow_html=True)
            st.error("## RESULT: PARKINSON'S DETECTED")
            st.write(f"**Confidence Level:** {result['confidence']*100:.2f}%")
            st.markdown("</div>", unsafe_allow_html=True)

            st.warning(
                "🚨 **Clinical Recommendation:** Please consult a neurologist for comprehensive evaluation and treatment planning."
            )
        else:
            st.markdown('<div class="image-negative">', unsafe_allow_html=True)
            st.success("## ✅ RESULT: NO PARKINSON'S DETECTED")
            st.write(f"**Confidence Level:** {result['confidence']*100:.2f}%")
            st.markdown("</div>", unsafe_allow_html=True)

            st.info(
                "💚 **Recommendation:** Continue regular health monitoring. No signs of Parkinson's detected in the image analysis."
            )

    # Confidence visualization
    st.markdown("### 📊 Prediction Confidence")
    confidence_data = pd.DataFrame(
        {
            "Outcome": ["Healthy", "Parkinson's"],
            "Probability": [1 - result["raw_prediction"], result["raw_prediction"]],
        }
    )

    fig = px.bar(
        confidence_data,
        x="Outcome",
        y="Probability",
        color="Outcome",
        color_discrete_map={"Healthy": "#27AE60", "Parkinson's": "#E74C3C"},
        text_auto=".1%",
    )
    fig.update_layout(
        title="Image Analysis Confidence Distribution",
        showlegend=False,
        yaxis_title="Confidence Probability",
        xaxis_title="Diagnostic Outcome",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Model Information
    st.markdown("### 🔬 Analysis Methodology")
    st.markdown(
        """
    **Deep Learning Architecture:**
    - **Model:** ResNet50 (Transfer Learning)
    - **Input:** 224x224 RGB Medical Images
    - **Training:** Extensive dataset with data augmentation
    - **Preprocessing:** ResNet50 standard preprocessing
    - **Output:** Binary classification (Healthy vs Parkinson's)
    
    **Clinical Note:** This analysis serves as a screening tool and should be used in conjunction with professional medical evaluation.
    """
    )


# Show Parkinson Methodology
def show_parkinson_methodology():
    """Show the algorithms and methods used in the Parkinson's system"""
    st.markdown("### 🔬 Parkinson's Detection Methodology")
    st.markdown('<div class="methodology-box">', unsafe_allow_html=True)
    # st.markdown(
    #     """
    # **Hybrid Machine Learning System:**
    
    # **1. Disease Detection (96.6% Accuracy):**
    # - **Algorithm:** Ensemble Classifier
    # - **Features:** 22 vocal parameters
    # - **Validation:** 5-fold cross-validation
    # - **Performance:** 96.6% accuracy, 95.8% precision
    
    # **2. Severity Assessment:**
    # - **Algorithm:** Multi-Output Random Forest Regressor
    # - **Outputs:** Motor UPDRS + Non-Motor UPDRS scores
    # - **Range:** 0-50 per domain (0-100 total)
    
    # **3. Clinical Staging:**
    # - **Framework:** Movement Disorder Society Guidelines
    # - **Stages:** 1-5 with Hoehn & Yahr correlation
    # - **Recommendations:** Evidence-based treatment plans
    # """
    # )
    st.markdown("</div>", unsafe_allow_html=True)


# Show Ensemble Methodology
def show_ensemble_methodology():
    """Show the ensemble methodology"""
    st.markdown("### 🎯 Multi-Modal Ensemble System")
    st.markdown('<div class="ensemble-methodology-box">', unsafe_allow_html=True)
    # st.markdown(
    #     """
    # **Combining Voice Analysis (96.6% Accuracy) + Image Analysis for Highest Reliability**
    
    # **Ensemble Approach:**
    # - **Voice Model Weight:** 70% (Primary - High Accuracy)
    # - **Image Model Weight:** 30% (Secondary - Visual Confirmation)
    # - **Severity Assessment:** Motor & Non-Motor UPDRS Scores
    # - **Clinical Staging:** Evidence-based treatment recommendations
    
    # **Expected Benefits:**
    # - **Higher Accuracy:** Ensemble typically provides 2-5% accuracy improvement
    # - **Better Confidence:** More reliable predictions
    # - **Clinical Value:** Comprehensive multi-modal approach
    # - **Robustness:** Less vulnerable to individual model weaknesses
    # """
    # )
    st.markdown("</div>", unsafe_allow_html=True)


# Display Ensemble Results
def display_ensemble_results(result, image):
    """Display comprehensive ensemble results"""
    st.markdown("## 🎯 Comprehensive Analysis Results")

    # Overall result
    if result["ensemble_prediction"]:
        st.markdown('<div class="ensemble-positive">', unsafe_allow_html=True)
        st.error("## 🔴 RESULT: PARKINSON'S DETECTED")
        st.write(f"**Ensemble Confidence:** {result['ensemble_confidence']*100:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown('<div class="ensemble-negative">', unsafe_allow_html=True)
        st.success("## ✅ RESULT: NO PARKINSON'S DETECTED")
        st.write(f"**Ensemble Confidence:** {result['ensemble_confidence']*100:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    # Model contributions
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🎤 Voice Analysis")
        st.write(f"**Confidence:** {result['voice_prediction']['confidence']*100:.2f}%")
        st.write(f"**Weight:** {result['weights_used']['voice']*100}%")
        st.write(
            f"**Result:** {'Positive' if result['voice_prediction']['prediction'] else 'Negative'}"
        )

    with col2:
        st.markdown("### 🖼️ Image Analysis")
        st.write(f"**Confidence:** {result['image_prediction']['confidence']*100:.2f}%")
        st.write(f"**Weight:** {result['weights_used']['image']*100}%")
        st.write(
            f"**Result:** {'Positive' if result['image_prediction']['prediction'] else 'Negative'}"
        )

    with col3:
        st.markdown("### ⚖️ Ensemble")
        st.write(f"**Final Confidence:** {result['ensemble_confidence']*100:.2f}%")
        st.write("**Method:** Weighted Average")
        st.write("**Reliability:** 🎯 Enhanced")

    # Display uploaded image
    st.markdown("### 📷 Analysis Input")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, use_container_width=True, caption="Medical Image for Analysis")

    # Severity assessment if available
    if result["severity_assessment"]:
        st.markdown("### 📈 Severity Assessment")
        severity = result["severity_assessment"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Motor UPDRS", f"{severity['motor_updrs']:.1f}/50")
        with col2:
            st.metric("Non-Motor UPDRS", f"{severity['non_motor_updrs']:.1f}/50")
        with col3:
            st.metric("Total UPDRS", f"{severity['total_score']:.1f}/100")

        # Clinical staging
        staging = clinical_staging_algorithm(
            severity["motor_updrs"],
            severity["non_motor_updrs"],
            severity["total_score"],
        )

        st.markdown(f"### ⚕️ Clinical Staging: {staging['stage']}")
        st.info(f"**Characteristics:** {staging['characteristics']}")

        st.markdown("### 💡 Treatment Recommendations")
        for i, rec in enumerate(staging["recommendations"], 1):
            st.write(f"{i}. {rec}")

    # Confidence visualization
    st.markdown("### 📊 Model Confidence Distribution")
    confidence_data = pd.DataFrame(
        {
            "Model": ["Voice Analysis", "Image Analysis", "Ensemble"],
            "Confidence": [
                result["voice_prediction"]["confidence"] * 100,
                result["image_prediction"]["confidence"] * 100,
                result["ensemble_confidence"] * 100,
            ],
        }
    )

    fig = px.bar(
        confidence_data,
        x="Model",
        y="Confidence",
        color="Model",
        color_discrete_map={
            "Voice Analysis": "#8E44AD",
            "Image Analysis": "#E67E22",
            "Ensemble": "#27AE60",
        },
        text_auto=".2f",
    )
    fig.update_layout(title="Model Confidence Scores", showlegend=False)
    # st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(fig, width='stretch')


# Get Voice Parameters Interface for Ensemble
def get_voice_parameters_interface():
    """Get voice parameters from user for ensemble analysis"""
    st.markdown("####  Fundamental Frequency Parameters")
    st.info("Measures of vocal cord vibration frequency")

    freq_col1, freq_col2, freq_col3 = st.columns(3)
    with freq_col1:
        fo = st.number_input(
            "MDVP:Fo(Hz) - Average Vocal Fundamental Frequency",
            min_value=80.0,
            max_value=300.0,
            value=197.076,
            format="%.6f",
            help="Average frequency of vocal fold vibrations",
            key="ensemble_fo",
        )
    with freq_col2:
        fhi = st.number_input(
            "MDVP:Fhi(Hz) - Maximum Fundamental Frequency",
            min_value=100.0,
            max_value=600.0,
            value=206.896,
            format="%.6f",
            help="Highest fundamental frequency",
            key="ensemble_fhi",
        )
    with freq_col3:
        flo = st.number_input(
            "MDVP:Flo(Hz) - Minimum Fundamental Frequency",
            min_value=60.0,
            max_value=250.0,
            value=192.055,
            format="%.6f",
            help="Lowest fundamental frequency",
            key="ensemble_flo",
        )

    st.markdown("####  Jitter and Shimmer Measurements")
    st.info("Measures of frequency and amplitude variation")

    jitter_col1, jitter_col2 = st.columns(2)
    with jitter_col1:
        jitter_percent = st.number_input(
            "MDVP:Jitter(%) - Frequency Instability",
            min_value=0.0,
            max_value=0.05,
            value=0.00289,
            format="%.6f",
            help="Cycle-to-cycle variation in fundamental frequency",
            key="ensemble_jitter",
        )
        rap = st.number_input(
            "MDVP:RAP - Relative Amplitude Perturbation",
            min_value=0.0,
            max_value=0.03,
            value=0.00166,
            format="%.6f",
            help="Five-point period perturbation quotient",
            key="ensemble_rap",
        )
    with jitter_col2:
        shimmer = st.number_input(
            "MDVP:Shimmer - Amplitude Instability",
            min_value=0.0,
            max_value=0.15,
            value=0.01098,
            format="%.6f",
            help="Cycle-to-cycle variation in amplitude",
            key="ensemble_shimmer",
        )
        apq = st.number_input(
            "MDVP:APQ - Amplitude Perturbation Quotient",
            min_value=0.0,
            max_value=0.15,
            value=0.00802,
            format="%.6f",
            help="Eleven-point amplitude perturbation quotient",
            key="ensemble_apq",
        )

    st.markdown("####  Noise and Harmonic Analysis")
    st.info("Measures of voice quality and stability")

    noise_col1, noise_col2 = st.columns(2)
    with noise_col1:
        nhr = st.number_input(
            "NHR - Noise-to-Harmonics Ratio",
            min_value=0.0,
            max_value=0.5,
            value=0.00339,
            format="%.6f",
            help="Ratio of noise to harmonic components",
            key="ensemble_nhr",
        )
        hnr = st.number_input(
            "HNR - Harmonics-to-Noise Ratio",
            min_value=0.0,
            max_value=35.0,
            value=26.775,
            format="%.6f",
            help="Ratio of harmonic to noise components",
            key="ensemble_hnr",
        )
    with noise_col2:
        rpde = st.number_input(
            "RPDE - Recurrence Period Density Entropy",
            min_value=0.2,
            max_value=0.7,
            value=0.422229,
            format="%.6f",
            help="Measure of signal complexity and predictability",
            key="ensemble_rpde",
        )
        dfa = st.number_input(
            "DFA - Detrended Fluctuation Analysis",
            min_value=0.5,
            max_value=0.9,
            value=0.741367,
            format="%.6f",
            help="Measure of self-similarity in voice signal",
            key="ensemble_dfa",
        )

    # Additional parameters for completeness
    st.markdown("####  Additional Voice Parameters")
    additional_col1, additional_col2 = st.columns(2)
    with additional_col1:
        jitter_abs = st.number_input(
            "MDVP:Jitter(Abs)",
            min_value=0.000001,
            max_value=0.0001,
            value=0.00001,
            format="%.6f",
            key="ensemble_jitter_abs",
        )
        ppq = st.number_input(
            "MDVP:PPQ",
            min_value=0.0001,
            max_value=0.01,
            value=0.00168,
            format="%.6f",
            key="ensemble_ppq",
        )
    with additional_col2:
        jitter_ddp = st.number_input(
            "Jitter:DDP",
            min_value=0.0001,
            max_value=0.02,
            value=0.00498,
            format="%.6f",
            key="ensemble_jitter_ddp",
        )
        shimmer_db = st.number_input(
            "MDVP:Shimmer(dB)",
            min_value=0.01,
            max_value=1.0,
            value=0.097,
            format="%.6f",
            key="ensemble_shimmer_db",
        )

    # Advanced parameters
    st.markdown("####  Advanced Nonlinear Measures")
    advanced_col1, advanced_col2 = st.columns(2)
    with advanced_col1:
        spread1 = st.number_input(
            "spread1",
            min_value=-15.0,
            max_value=0.0,
            value=-7.3483,
            format="%.6f",
            key="ensemble_spread1",
        )
        spread2 = st.number_input(
            "spread2",
            min_value=0.0,
            max_value=0.5,
            value=0.177551,
            format="%.6f",
            key="ensemble_spread2",
        )
    with advanced_col2:
        d2 = st.number_input(
            "D2",
            min_value=0.5,
            max_value=5.0,
            value=1.743867,
            format="%.6f",
            key="ensemble_d2",
        )
        ppe = st.number_input(
            "PPE",
            min_value=0.01,
            max_value=0.2,
            value=0.085569,
            format="%.6f",
            key="ensemble_ppe",
        )

    # Return all features in correct order
    return [
        fo,
        fhi,
        flo,
        jitter_percent,
        jitter_abs,
        rap,
        ppq,
        jitter_ddp,
        shimmer,
        shimmer_db,
        0.00563,
        0.00680,
        apq,
        0.01689,
        nhr,
        hnr,
        rpde,
        dfa,
        spread1,
        spread2,
        d2,
        ppe,
    ]


# Display Ensemble Dashboard
def display_ensemble_dashboard(patient):
    """Display ensemble analysis dashboard"""
    if patient.get("records") and len(patient["records"]) > 0:
        records_df = pd.DataFrame(patient["records"])
        records_df["timestamp"] = pd.to_datetime(records_df["timestamp"])

        # Progress chart
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=records_df["timestamp"],
                y=records_df["ensemble_confidence"] * 100,
                mode="lines+markers",
                name="Ensemble Confidence",
                line=dict(color="#27AE60", width=4),
            )
        )

        fig.update_layout(
            title="Ensemble Confidence Trend",
            xaxis_title="Date",
            yaxis_title="Confidence %",
            height=300,
        )

        st.plotly_chart(fig, use_container_width=True)

        # Statistics
        total_tests = len(records_df)
        positive_tests = len(
            [r for r in patient["records"] if r.get("ensemble_prediction")]
        )
        avg_confidence = records_df["ensemble_confidence"].mean() * 100

        st.metric("Total Tests", total_tests)
        st.metric("Positive Findings", positive_tests)
        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")

        # Recent tests
        st.markdown("#### Recent Analyses")
        for record in reversed(patient["records"][-3:]):
            status = "🔴" if record["ensemble_prediction"] else "🟢"
            prediction_text = (
                "Parkinson's" if record["ensemble_prediction"] else "Healthy"
            )
            st.write(
                f"{status} **{record['timestamp']}** - {prediction_text} ({record['ensemble_confidence']*100:.1f}%)"
            )
    else:
        st.info("No comprehensive analyses yet")
        st.markdown(
            """
            **Next Steps:**
            1. Complete voice parameter input
            2. Upload medical image
            3. Run comprehensive analysis
            4. Review enhanced results
            """
        )


# Parkinson's Ensemble Assessment
def show_parkinson_ensemble_assessment():
    st.markdown(
        '<div class="ensemble-sub-header">🔬 Parkinson\'s Disease - Comprehensive Hybrid Analysis</div>',
        unsafe_allow_html=True,
    )

    # Show methodology
    show_ensemble_methodology()

    # Ensemble patient management
    manage_patient("Ensemble")

    if (
        st.session_state.current_patient_id
        and st.session_state.current_patient_id
        in st.session_state.parkinson_ensemble_patients
    ):

        patient = st.session_state.parkinson_ensemble_patients[
            st.session_state.current_patient_id
        ]

        # Display patient info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write(f"**Name:** {patient['name']}")
        with col2:
            st.write(f"**Age:** {patient['age']}")
        with col3:
            st.write(f"**Gender:** {patient['gender']}")
        with col4:
            total_tests = len(patient["records"])
            positive_tests = len(
                [r for r in patient["records"] if r.get("ensemble_prediction")]
            )
            st.write(f"**Tests:** {total_tests} ({positive_tests} positive)")

        st.markdown("---")

        # Comprehensive assessment form
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### 🎤 Voice Analysis Parameters")
            st.markdown('<div class="ensemble-card">', unsafe_allow_html=True)
            voice_features = get_voice_parameters_interface()
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("### 🖼️ Medical Image Upload")
            st.markdown('<div class="ensemble-card">', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Upload Medical Image for Enhanced Analysis",
                type=["png", "jpg", "jpeg", "bmp", "tiff"],
                help="Medical image for visual confirmation",
                key="ensemble_image",
            )

            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Medical Image", use_container_width=True)

            if st.button(
                "🚀 Run Comprehensive Analysis",
                type="primary",
                use_container_width=True,
                key="ensemble_analyze",
            ):
                if ensemble_system is None:
                    st.error("Ensemble system not available")
                    return

                if uploaded_file is None:
                    st.error("Please upload a medical image")
                    return

                try:
                    with st.spinner("🔬 Running comprehensive multi-modal analysis..."):
                        # Save uploaded file temporarily
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".jpg"
                        ) as tmp_file:
                            image.save(tmp_file.name, format="JPEG", quality=95)
                            temp_image_path = tmp_file.name

                        # Run ensemble prediction
                        result = ensemble_system.ensemble_predict(
                            voice_features, temp_image_path
                        )

                        # Store record
                        record = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "ensemble_prediction": result["ensemble_prediction"],
                            "ensemble_confidence": result["ensemble_confidence"],
                            "voice_confidence": result["voice_prediction"][
                                "confidence"
                            ],
                            "image_confidence": result["image_prediction"][
                                "confidence"
                            ],
                            "severity_assessment": result["severity_assessment"],
                            "weights_used": result["weights_used"],
                        }

                        patient["records"].append(record)

                        # Display comprehensive results
                        display_ensemble_results(result, image)

                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                finally:
                    if "temp_image_path" in locals() and os.path.exists(
                        temp_image_path
                    ):
                        os.unlink(temp_image_path)

            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("### 📊 Analysis Dashboard")
            st.markdown('<div class="ensemble-card">', unsafe_allow_html=True)
            display_ensemble_dashboard(patient)
            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.info("Please register or select a patient to begin comprehensive analysis")


# Parkinson's Assessment (Voice)
def show_parkinson_assessment():
    st.markdown(
        '<div class="parkinson-sub-header">Parkinson\'s Disease - Hybrid Detection & Severity System</div>',
        unsafe_allow_html=True,
    )

    # Show methodology first
    show_parkinson_methodology()

    # Parkinson's specific patient management
    manage_patient("Parkinson's")

    if (
        st.session_state.current_patient_id
        and st.session_state.current_patient_id in st.session_state.parkinson_patients
    ):
        patient = st.session_state.parkinson_patients[
            st.session_state.current_patient_id
        ]

        st.markdown("### Patient Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write(f"**Name:** {patient['name']}")
        with col2:
            st.write(f"**Age:** {patient['age']}")
        with col3:
            st.write(f"**Gender:** {patient['gender']}")
        with col4:
            total_tests = len(patient["records"])
            positive_tests = len(
                [r for r in patient["records"] if r.get("prediction") == "Positive"]
            )
            st.write(f"**Tests:** {total_tests} ({positive_tests} positive)")

        st.markdown("---")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Voice Analysis Test")
            st.markdown('<div class="parkinson-card">', unsafe_allow_html=True)

            with st.form("parkinson_assessment_form"):
                st.markdown("####  Fundamental Frequency Parameters")
                st.info("Measures of vocal cord vibration frequency")

                freq_col1, freq_col2, freq_col3 = st.columns(3)
                with freq_col1:
                    fo = st.number_input(
                        "MDVP:Fo(Hz) - Average Vocal Fundamental Frequency",
                        min_value=80.0,
                        max_value=300.0,
                        value=197.076,
                        format="%.6f",
                        help="Average frequency of vocal fold vibrations",
                        key="voice_fo",
                    )
                with freq_col2:
                    fhi = st.number_input(
                        "MDVP:Fhi(Hz) - Maximum Fundamental Frequency",
                        min_value=100.0,
                        max_value=600.0,
                        value=206.896,
                        format="%.6f",
                        help="Highest fundamental frequency",
                        key="voice_fhi",
                    )
                with freq_col3:
                    flo = st.number_input(
                        "MDVP:Flo(Hz) - Minimum Fundamental Frequency",
                        min_value=60.0,
                        max_value=250.0,
                        value=192.055,
                        format="%.6f",
                        help="Lowest fundamental frequency",
                        key="voice_flo",
                    )

                st.markdown("####  Jitter and Shimmer Measurements")
                st.info("Measures of frequency and amplitude variation")

                jitter_col1, jitter_col2 = st.columns(2)
                with jitter_col1:
                    jitter_percent = st.number_input(
                        "MDVP:Jitter(%) - Frequency Instability",
                        min_value=0.0,
                        max_value=0.05,
                        value=0.00289,
                        format="%.6f",
                        help="Cycle-to-cycle variation in fundamental frequency",
                        key="voice_jitter",
                    )
                    rap = st.number_input(
                        "MDVP:RAP - Relative Amplitude Perturbation",
                        min_value=0.0,
                        max_value=0.03,
                        value=0.00166,
                        format="%.6f",
                        help="Five-point period perturbation quotient",
                        key="voice_rap",
                    )
                with jitter_col2:
                    shimmer = st.number_input(
                        "MDVP:Shimmer - Amplitude Instability",
                        min_value=0.0,
                        max_value=0.15,
                        value=0.01098,
                        format="%.6f",
                        help="Cycle-to-cycle variation in amplitude",
                        key="voice_shimmer",
                    )
                    apq = st.number_input(
                        "MDVP:APQ - Amplitude Perturbation Quotient",
                        min_value=0.0,
                        max_value=0.15,
                        value=0.00802,
                        format="%.6f",
                        help="Eleven-point amplitude perturbation quotient",
                        key="voice_apq",
                    )

                st.markdown("####  Noise and Harmonic Analysis")
                st.info("Measures of voice quality and stability")

                noise_col1, noise_col2 = st.columns(2)
                with noise_col1:
                    nhr = st.number_input(
                        "NHR - Noise-to-Harmonics Ratio",
                        min_value=0.0,
                        max_value=0.5,
                        value=0.00339,
                        format="%.6f",
                        help="Ratio of noise to harmonic components",
                        key="voice_nhr",
                    )
                    hnr = st.number_input(
                        "HNR - Harmonics-to-Noise Ratio",
                        min_value=0.0,
                        max_value=35.0,
                        value=26.775,
                        format="%.6f",
                        help="Ratio of harmonic to noise components",
                        key="voice_hnr",
                    )
                with noise_col2:
                    rpde = st.number_input(
                        "RPDE - Recurrence Period Density Entropy",
                        min_value=0.2,
                        max_value=0.7,
                        value=0.422229,
                        format="%.6f",
                        help="Measure of signal complexity and predictability",
                        key="voice_rpde",
                    )
                    dfa = st.number_input(
                        "DFA - Detrended Fluctuation Analysis",
                        min_value=0.5,
                        max_value=0.9,
                        value=0.741367,
                        format="%.6f",
                        help="Measure of self-similarity in voice signal",
                        key="voice_dfa",
                    )

                # Additional parameters for completeness
                st.markdown("####  Additional Voice Parameters")
                additional_col1, additional_col2 = st.columns(2)
                with additional_col1:
                    jitter_abs = st.number_input(
                        "MDVP:Jitter(Abs)",
                        min_value=0.000001,
                        max_value=0.0001,
                        value=0.00001,
                        format="%.6f",
                        key="voice_jitter_abs",
                    )
                    ppq = st.number_input(
                        "MDVP:PPQ",
                        min_value=0.0001,
                        max_value=0.01,
                        value=0.00168,
                        format="%.6f",
                        key="voice_ppq",
                    )
                with additional_col2:
                    jitter_ddp = st.number_input(
                        "Jitter:DDP",
                        min_value=0.0001,
                        max_value=0.02,
                        value=0.00498,
                        format="%.6f",
                        key="voice_jitter_ddp",
                    )
                    shimmer_db = st.number_input(
                        "MDVP:Shimmer(dB)",
                        min_value=0.01,
                        max_value=1.0,
                        value=0.097,
                        format="%.6f",
                        key="voice_shimmer_db",
                    )

                # Advanced parameters
                st.markdown("####  Advanced Nonlinear Measures")
                advanced_col1, advanced_col2 = st.columns(2)
                with advanced_col1:
                    spread1 = st.number_input(
                        "spread1",
                        min_value=-15.0,
                        max_value=0.0,
                        value=-7.3483,
                        format="%.6f",
                        key="voice_spread1",
                    )
                    spread2 = st.number_input(
                        "spread2",
                        min_value=0.0,
                        max_value=0.5,
                        value=0.177551,
                        format="%.6f",
                        key="voice_spread2",
                    )
                with advanced_col2:
                    d2 = st.number_input(
                        "D2",
                        min_value=0.5,
                        max_value=5.0,
                        value=1.743867,
                        format="%.6f",
                        key="voice_d2",
                    )
                    ppe = st.number_input(
                        "PPE",
                        min_value=0.01,
                        max_value=0.2,
                        value=0.085569,
                        format="%.6f",
                        key="voice_ppe",
                    )

                submitted = st.form_submit_button(
                    " Run Complete Parkinson's Analysis",
                    type="primary",
                    use_container_width=True,
                )

                if submitted:
                    if parkinson_models is None:
                        st.error("Parkinson's models not loaded.")
                        return

                    try:
                        with st.spinner(
                            " Analyzing voice parameters with hybrid system..."
                        ):
                            # Prepare input features in correct order
                            input_values = [
                                fo,
                                fhi,
                                flo,
                                jitter_percent,
                                jitter_abs,
                                rap,
                                ppq,
                                jitter_ddp,
                                shimmer,
                                shimmer_db,
                                0.00563,
                                0.00680,
                                apq,
                                0.01689,
                                nhr,
                                hnr,
                                rpde,
                                dfa,
                                spread1,
                                spread2,
                                d2,
                                ppe,
                            ]

                            # Make prediction using our function
                            result = predict_parkinson(input_values)

                            # Store comprehensive record
                            record = {
                                "timestamp": datetime.now().strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                ),
                                "prediction": (
                                    "Positive"
                                    if result["has_parkinsons"]
                                    else "Negative"
                                ),
                                "confidence": result["confidence"],
                                "motor_updrs": result.get("motor_updrs"),
                                "non_motor_updrs": result.get("non_motor_updrs"),
                                "total_score": result.get("total_score"),
                                "clinical_staging": result.get("clinical_staging"),
                                "input_values": input_values,
                            }

                            patient["records"].append(record)

                            # Display comprehensive results
                            display_parkinson_results(result)

                    except Exception as e:
                        st.error(f"Error in prediction: {str(e)}")

            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("### Patient Progress Dashboard")
            st.markdown('<div class="parkinson-card">', unsafe_allow_html=True)

            if patient.get("records") and len(patient["records"]) > 0:
                records_df = pd.DataFrame(patient["records"])
                records_df["timestamp"] = pd.to_datetime(records_df["timestamp"])
                records_df["confidence_numeric"] = records_df["confidence"] * 100
                records_df["result_numeric"] = records_df["prediction"].apply(
                    lambda x: 1 if x == "Positive" else 0
                )

                # Enhanced progress chart
                fig = make_subplots(specs=[[{"secondary_y": True}]])

                # Add result line
                fig.add_trace(
                    go.Scatter(
                        x=records_df["timestamp"],
                        y=records_df["result_numeric"],
                        mode="lines+markers",
                        name="Test Result",
                        line=dict(color="#8E44AD", width=4),
                        marker=dict(size=8),
                    ),
                    secondary_y=False,
                )

                # Add confidence line if available
                if "confidence_numeric" in records_df.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=records_df["timestamp"],
                            y=records_df["confidence_numeric"],
                            mode="lines+markers",
                            name="Confidence %",
                            line=dict(color="#E74C3C", width=3, dash="dot"),
                            marker=dict(size=6),
                        ),
                        secondary_y=True,
                    )

                fig.update_layout(
                    title="Test History & Confidence Trend",
                    xaxis_title="Date",
                    height=300,
                    legend=dict(
                        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                    ),
                )
                fig.update_yaxes(
                    title_text="Result (0=Negative, 1=Positive)", secondary_y=False
                )
                fig.update_yaxes(title_text="Confidence %", secondary_y=True)
                st.plotly_chart(fig, use_container_width=True)

                # Enhanced Statistics
                total_tests = len(records_df)
                positive_tests = len(records_df[records_df["result_numeric"] == 1])
                avg_confidence = records_df["confidence_numeric"].mean()

                stat_col1, stat_col2 = st.columns(2)
                with stat_col1:
                    st.metric("Total Tests", total_tests)
                    st.metric("Positive Findings", positive_tests)
                with stat_col2:
                    st.metric("Avg Confidence", f"{avg_confidence:.1f}%")

                    latest_record = records_df.iloc[-1]
                    status_color = (
                        "🔴" if latest_record["result_numeric"] == 1 else "🟢"
                    )
                    st.metric(
                        "Latest Result", f"{status_color} {latest_record['prediction']}"
                    )

                # Severity progression if available
                if (
                    "total_score" in records_df.columns
                    and records_df["total_score"].notna().any()
                ):
                    st.markdown("#### 📊 Severity Progression")
                    severity_records = records_df[records_df["total_score"].notna()]
                    if len(severity_records) > 0:
                        fig_severity = go.Figure()
                        fig_severity.add_trace(
                            go.Scatter(
                                x=severity_records["timestamp"],
                                y=severity_records["total_score"],
                                mode="lines+markers",
                                name="Total UPDRS",
                                line=dict(color="#E74C3C", width=3),
                            )
                        )
                        fig_severity.update_layout(
                            title="Disease Severity Progression",
                            xaxis_title="Date",
                            yaxis_title="Total UPDRS Score",
                            height=250,
                        )
                        st.plotly_chart(fig_severity, use_container_width=True)

                st.markdown("#### Recent Test History")
                for record in reversed(patient["records"][-5:]):
                    status_color = "🔴" if record["prediction"] == "Positive" else "🟢"
                    severity_info = ""
                    if record.get("total_score"):
                        severity_info = f" | UPDRS: {record['total_score']:.1f}"
                    st.write(
                        f"{status_color} **{record['timestamp']}** - {record['prediction']} ({record['confidence']*100:.1f}%){severity_info}"
                    )

            else:
                st.info("No test history available")
                st.markdown(
                    """
                **Next Steps:**
                1. Complete voice analysis test
                2. Review comprehensive results
                3. Track severity progression over time
                """
                )

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.info("Please register or select a patient to begin Parkinson's assessment")


# Parkinson's Image Assessment
def show_parkinson_image_assessment():
    st.markdown(
        '<div class="image-sub-header">Parkinson\'s Disease - Image Analysis System</div>',
        unsafe_allow_html=True,
    )

    # Parkinson's image specific patient management
    manage_patient("Parkinson's Image")

    if (
        st.session_state.current_patient_id
        and st.session_state.current_patient_id
        in st.session_state.parkinson_image_patients
    ):
        patient = st.session_state.parkinson_image_patients[
            st.session_state.current_patient_id
        ]

        st.markdown("### Patient Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write(f"**Name:** {patient['name']}")
        with col2:
            st.write(f"**Age:** {patient['age']}")
        with col3:
            st.write(f"**Gender:** {patient['gender']}")
        with col4:
            total_tests = len(patient["records"])
            positive_tests = len(
                [
                    r
                    for r in patient["records"]
                    if r.get("prediction") == "Parkinson's Detected"
                ]
            )
            st.write(f"**Tests:** {total_tests} ({positive_tests} positive)")

        st.markdown("---")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Medical Image Analysis")
            st.markdown('<div class="image-card">', unsafe_allow_html=True)

            # File uploader for image
            uploaded_file = st.file_uploader(
                "Upload Medical Image for Analysis",
                type=["png", "jpg", "jpeg", "bmp", "tiff"],
                help="Upload a medical image for Parkinson's disease detection",
                key="image_upload",
            )

            if uploaded_file is not None:
                # Display uploaded image
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Medical Image", use_column_width=True)

                if st.button(
                    "Analyze Image for Parkinson's Detection",
                    type="primary",
                    use_container_width=True,
                    key="image_analyze",
                ):
                    if parkinson_image_model is None:
                        st.error("Parkinson's image model not loaded.")
                        return

                    try:
                        with st.spinner(
                            "🔬 Analyzing medical image with deep learning model..."
                        ):
                            # Save uploaded file temporarily
                            with tempfile.NamedTemporaryFile(
                                delete=False, suffix=".jpg"
                            ) as tmp_file:
                                # Convert and save the image
                                if image.mode != "RGB":
                                    image = image.convert("RGB")
                                image.save(tmp_file.name, format="JPEG", quality=95)
                                temp_image_path = tmp_file.name

                            # Make prediction
                            result = predict_parkinson_image(
                                parkinson_image_model, temp_image_path
                            )

                            if result:
                                # Store comprehensive record
                                record = {
                                    "timestamp": datetime.now().strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    ),
                                    "prediction": result["label"],
                                    "confidence": result["confidence"],
                                    "raw_prediction": result["raw_prediction"],
                                    "image_file": uploaded_file.name,
                                }

                                patient["records"].append(record)

                                # Display comprehensive results
                                display_parkinson_image_results(result, image)

                    except Exception as e:
                        st.error(f"Error in image analysis: {str(e)}")
                    finally:
                        # Clean up temporary file
                        if "temp_image_path" in locals() and os.path.exists(
                            temp_image_path
                        ):
                            os.unlink(temp_image_path)

            else:
                st.info("📁 Please upload a medical image to begin analysis")
                st.markdown(
                    """
                **Supported Image Types:**
                - PNG, JPG, JPEG, BMP, TIFF
                
                **Recommended Image Specifications:**
                - Clear, well-lit medical images
                - Minimum resolution: 224x224 pixels
                - Standard medical imaging formats
                
                **Note:** For best results, use images specifically related to Parkinson's disease assessment.
                """
                )

            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("### Patient Progress Dashboard")
            st.markdown('<div class="image-card">', unsafe_allow_html=True)

            if patient.get("records") and len(patient["records"]) > 0:
                records_df = pd.DataFrame(patient["records"])
                records_df["timestamp"] = pd.to_datetime(records_df["timestamp"])
                records_df["confidence_numeric"] = records_df["confidence"] * 100
                records_df["result_numeric"] = records_df["prediction"].apply(
                    lambda x: 1 if x == "Parkinson's Detected" else 0
                )

                # Progress chart
                fig = make_subplots(specs=[[{"secondary_y": True}]])

                # Add result line
                fig.add_trace(
                    go.Scatter(
                        x=records_df["timestamp"],
                        y=records_df["result_numeric"],
                        mode="lines+markers",
                        name="Test Result",
                        line=dict(color="#E67E22", width=4),
                        marker=dict(size=8),
                    ),
                    secondary_y=False,
                )

                # Add confidence line
                fig.add_trace(
                    go.Scatter(
                        x=records_df["timestamp"],
                        y=records_df["confidence_numeric"],
                        mode="lines+markers",
                        name="Confidence %",
                        line=dict(color="#E74C3C", width=3, dash="dot"),
                        marker=dict(size=6),
                    ),
                    secondary_y=True,
                )

                fig.update_layout(
                    title="Test History & Confidence Trend",
                    xaxis_title="Date",
                    height=300,
                    legend=dict(
                        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                    ),
                )
                fig.update_yaxes(
                    title_text="Result (0=Negative, 1=Positive)", secondary_y=False
                )
                fig.update_yaxes(title_text="Confidence %", secondary_y=True)
                st.plotly_chart(fig, use_container_width=True)

                # Statistics
                total_tests = len(records_df)
                positive_tests = len(records_df[records_df["result_numeric"] == 1])
                avg_confidence = records_df["confidence_numeric"].mean()

                stat_col1, stat_col2 = st.columns(2)
                with stat_col1:
                    st.metric("Total Tests", total_tests)
                    st.metric("Positive Findings", positive_tests)
                with stat_col2:
                    st.metric("Avg Confidence", f"{avg_confidence:.1f}%")

                    latest_record = records_df.iloc[-1]
                    status_color = (
                        "🔴" if latest_record["result_numeric"] == 1 else "🟢"
                    )
                    st.metric(
                        "Latest Result", f"{status_color} {latest_record['prediction']}"
                    )

                st.markdown("#### Recent Test History")
                for record in reversed(patient["records"][-5:]):
                    status_color = (
                        "🔴" if record["prediction"] == "Parkinson's Detected" else "🟢"
                    )
                    st.write(
                        f"{status_color} **{record['timestamp']}** - {record['prediction']} ({record['confidence']*100:.1f}%)"
                    )

            else:
                st.info("No test history available")
                st.markdown(
                    """
                **Next Steps:**
                1. Upload a medical image for analysis
                2. Run the deep learning analysis
                3. Review comprehensive results
                4. Track detection confidence over time
                """
                )

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.info(
            "Please register or select a patient to begin Parkinson's image analysis"
        )


# AUTISM ASSESSMENT
def show_autism_assessment():
    st.markdown(
        '<div class="sub-header"> Autism Spectrum Assessment</div>',
        unsafe_allow_html=True,
    )

    manage_patient("Autism")

    if (
        st.session_state.current_patient_id
        and st.session_state.current_patient_id in st.session_state.autism_patients
    ):
        patient = st.session_state.autism_patients[st.session_state.current_patient_id]

        st.markdown("### Patient Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write(f"**Name:** {patient['name']}")
        with col2:
            st.write(f"**Age:** {patient['age']}")
        with col3:
            st.write(f"**Gender:** {patient['gender']}")
        with col4:
            st.write(f"**Total Assessments:** {len(patient['records'])}")

        st.markdown("---")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Assessment Form")

            with st.form("autism_assessment_form"):
                st.markdown("#### A-Score Assessment (0/1)")
                score_cols = st.columns(5)

                with score_cols[0]:
                    A1_Score = st.number_input(
                        "A1: S/he often notices small sounds when others do not.", min_value=0, max_value=1, step=1, value=1, key="a1"
                    )
                with score_cols[1]:
                    A2_Score = st.number_input(
                        "A2: S/he usually concentrates more on the whole picture, rather than the small details.", min_value=0, max_value=1, step=1, value=1, key="a2"
                    )
                with score_cols[2]:
                    A3_Score = st.number_input(
                        "A3: S/he finds it easy to do more than one thing at once.", min_value=0, max_value=1, step=1, value=1, key="a3"
                    )
                with score_cols[3]:
                    A4_Score = st.number_input(
                        "A4: If there is an interruption, s/he can switch back to what s/he was doing very quickly.", min_value=0, max_value=1, step=1, value=1, key="a4"
                    )
                with score_cols[4]:
                    A5_Score = st.number_input(
                        "A5: S/he finds it easy to 'read between the lines' when someone is talking to him/her.", min_value=0, max_value=1, step=1, value=1, key="a5"
                    )

                score_cols2 = st.columns(5)
                with score_cols2[0]:
                    A6_Score = st.number_input(
                        "A6: S/he knows how to tell if someone listening to him/her is getting bored.", min_value=0, max_value=1, step=1, value=1, key="a6"
                    )
                with score_cols2[1]:
                    A7_Score = st.number_input(
                        "A7: When s/he is reading a story, s/he finds it difficult to work out the characters' intentions.", min_value=0, max_value=1, step=1, value=1, key="a7"
                    )
                with score_cols2[2]:
                    A8_Score = st.number_input(
                        "A8: S/he likes to collect information about categories of things (e.g., types of cars, birds, trains, plants).", min_value=0, max_value=1, step=1, value=1, key="a8"
                    )
                with score_cols2[3]:
                    A9_Score = st.number_input(
                        "A9: S/he finds it easy to work out what someone is thinking or feeling just by looking at their face.", min_value=0, max_value=1, step=1, value=1, key="a9"
                    )
                with score_cols2[4]:
                    A10_Score = st.number_input(
                        "A10: S/he finds it difficult to work out people's intentions.",
                        min_value=0,
                        max_value=1,
                        step=1,
                        value=1,
                        key="a10",
                    )

                st.markdown("#### Patient Information")
                demo_col1, demo_col2 = st.columns(2)

                with demo_col1:
                    age = st.number_input(
                        "Age", min_value=0, value=patient["age"], key="autism_age"
                    )
                    gender = st.selectbox(
                        "Gender", ["Male", "Female", "Other"], key="autism_gender"
                    )

                    # DROPDOWN WITH SCROLLING - Ethnicity
                    ethnicity = st.selectbox(
                        "Ethnicity",
                        options=ETHNICITIES,
                        index=(
                            ETHNICITIES.index("Asian") if "Asian" in ETHNICITIES else 0
                        ),
                        key="autism_ethnicity",
                    )

                    jaundice = st.selectbox(
                        "Jaundice", ["Yes", "No"], key="autism_jaundice"
                    )
                    autism = st.selectbox("Autism", ["Yes", "No"], key="autism_autism")

                with demo_col2:
                    # DROPDOWN WITH SCROLLING - Country
                    country = st.selectbox(
                        "Country",
                        options=COUNTRIES,
                        index=COUNTRIES.index("India") if "India" in COUNTRIES else 0,
                        key="autism_country",
                    )

                    used_app_before = st.selectbox(
                        "Used App Before", ["Yes", "No"], key="autism_app"
                    )

                    # DROPDOWN WITH SCROLLING - Age Description
                    age_desc = st.selectbox(
                        "Age Description",
                        options=AGE_DESCRIPTIONS,
                        index=(
                            AGE_DESCRIPTIONS.index("18 and more")
                            if "18 and more" in AGE_DESCRIPTIONS
                            else 0
                        ),
                        key="autism_age_desc",
                    )

                    # DROPDOWN WITH SCROLLING - Relation
                    relation = st.selectbox(
                        "Relation",
                        options=RELATIONS,
                        index=RELATIONS.index("Self") if "Self" in RELATIONS else 0,
                        key="autism_relation",
                    )

                    # DROPDOWN WITH SCROLLING - Result
                    result = st.selectbox(
                        "Result",
                        options=RESULTS,
                        index=5,
                        key="autism_result",  # Default to 5
                    )

                submitted = st.form_submit_button(
                    "Run Autism Assessment", type="primary", key="autism_submit"
                )

                if submitted:
                    if autism_model is None:
                        st.error("Autism model not loaded.")
                        return

                    try:
                        # Input data structure
                        input_data = {
                            "A1_Score": A1_Score,
                            "A2_Score": A2_Score,
                            "A3_Score": A3_Score,
                            "A4_Score": A4_Score,
                            "A5_Score": A5_Score,
                            "A6_Score": A6_Score,
                            "A7_Score": A7_Score,
                            "A8_Score": A8_Score,
                            "A9_Score": A9_Score,
                            "A10_Score": A10_Score,
                            "Age": age,
                            "Gender": gender,
                            "Ethnicity": ethnicity,
                            "Jaundice": jaundice,
                            "Autism": autism,
                            "Country": country,
                            "Used_app_before": used_app_before,
                            "Result": result,
                            "Age_desc": age_desc,
                            "Relation": relation,
                        }

                        # Convert to DataFrame
                        input_df = pd.DataFrame([input_data])

                        # Apply label encoding
                        input_df = apply_label_encoding(input_df)

                        # Make prediction
                        prediction = autism_model.predict(input_df)[0]
                        prediction_text = "Yes" if prediction == 1 else "No"

                        # Store record
                        record = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "prediction": prediction_text,
                            "input_data": input_data,
                        }

                        patient["records"].append(record)

                        # Display result
                        if prediction_text == "Yes":
                            st.markdown(
                                '<div class="prediction-positive">',
                                unsafe_allow_html=True,
                            )
                            st.error(f"## Prediction: {prediction_text}")
                            st.write("Autism Spectrum Disorder detected")
                            st.markdown("</div>", unsafe_allow_html=True)
                        else:
                            st.markdown(
                                '<div class="prediction-negative">',
                                unsafe_allow_html=True,
                            )
                            st.success(f"## Prediction: {prediction_text}")
                            st.write("No Autism Spectrum Disorder detected")
                            st.markdown("</div>", unsafe_allow_html=True)

                    except Exception as e:
                        st.error(f"Error in prediction: {e}")

        with col2:
            st.markdown("### Patient Progress")
            if patient.get("records") and len(patient["records"]) > 0:
                records_df = pd.DataFrame(patient["records"])
                records_df["timestamp"] = pd.to_datetime(records_df["timestamp"])
                records_df["result_numeric"] = records_df["prediction"].apply(
                    lambda x: 1 if x == "Yes" else 0
                )

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=records_df["timestamp"],
                        y=records_df["result_numeric"],
                        mode="lines+markers",
                        line=dict(color="#2E86AB", width=3),
                    )
                )

                fig.update_layout(
                    title="Assessment History",
                    xaxis_title="Date",
                    yaxis_title="Result (0=Negative, 1=Positive)",
                    height=300,
                )

                st.plotly_chart(fig, use_container_width=True)

                st.markdown("#### Recent Assessments")
                for record in reversed(patient["records"][-3:]):
                    st.write(f"**{record['timestamp']}** - {record['prediction']}")
            else:
                st.info("No assessment history")

    else:
        st.info("Please register or select a patient to begin assessment")


# Patient Reports
def show_patient_reports():
    st.markdown(
        '<div class="sub-header">📊 Patient Reports</div>', unsafe_allow_html=True
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Autism Reports",
            "Parkinson's Voice Reports",
            "Parkinson's Image Reports",
            "Comprehensive Analysis Reports",
        ]
    )

    with tab1:
        if st.session_state.autism_patients:
            st.markdown("### Autism Analytics")
            total_patients = len(st.session_state.autism_patients)
            total_assessments = sum(
                len(p["records"])
                for p in st.session_state.autism_patients.values()
                if p.get("records")
            )
            positive_cases = len(
                [
                    p
                    for p in st.session_state.autism_patients.values()
                    if p.get("records")
                    and any(r.get("prediction") == "Yes" for r in p["records"])
                ]
            )

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Patients", total_patients)
            with col2:
                st.metric("Total Assessments", total_assessments)
            with col3:
                st.metric("Positive Cases", positive_cases)

            st.markdown("### Patient List")
            for patient_id, patient in st.session_state.autism_patients.items():
                with st.expander(f"{patient['name']} (ID: {patient_id})"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Age:** {patient['age']}")
                        st.write(f"**Gender:** {patient['gender']}")
                        st.write(f"**Assessments:** {len(patient.get('records', []))}")
                    with col2:
                        if patient.get("records") and len(patient["records"]) > 0:
                            latest_record = patient["records"][-1]
                            st.write(f"**Latest:** {latest_record['prediction']}")
                            st.write(f"**Date:** {latest_record['timestamp']}")
                        else:
                            st.write("**No assessments**")
        else:
            st.info("No autism patients")

    with tab2:
        if st.session_state.parkinson_patients:
            st.markdown("### Parkinson's Voice Analytics")
            total_patients = len(st.session_state.parkinson_patients)
            total_tests = sum(
                len(p["records"])
                for p in st.session_state.parkinson_patients.values()
                if p.get("records")
            )
            positive_cases = len(
                [
                    p
                    for p in st.session_state.parkinson_patients.values()
                    if p.get("records")
                    and any(r.get("prediction") == "Positive" for r in p["records"])
                ]
            )

            # Calculate average severity for positive cases
            severity_scores = []
            for patient in st.session_state.parkinson_patients.values():
                if patient.get("records"):
                    for record in patient["records"]:
                        if record.get("prediction") == "Positive" and record.get(
                            "total_score"
                        ):
                            severity_scores.append(record["total_score"])

            avg_severity = np.mean(severity_scores) if severity_scores else 0

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Patients", total_patients)
            with col2:
                st.metric("Total Tests", total_tests)
            with col3:
                st.metric("Positive Cases", positive_cases)
            with col4:
                st.metric(
                    "Avg Severity", f"{avg_severity:.1f}" if severity_scores else "N/A"
                )

            # Severity distribution
            if severity_scores:
                st.markdown("### 📈 Severity Distribution")
                fig = px.histogram(
                    x=severity_scores,
                    nbins=10,
                    title="Distribution of UPDRS Total Scores",
                    labels={"x": "Total UPDRS Score", "y": "Count"},
                )
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Patient List")
            for patient_id, patient in st.session_state.parkinson_patients.items():
                with st.expander(f"{patient['name']} (ID: {patient_id})"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Age:** {patient['age']}")
                        st.write(f"**Gender:** {patient['gender']}")
                        st.write(f"**Tests:** {len(patient.get('records', []))}")
                    with col2:
                        if patient.get("records") and len(patient["records"]) > 0:
                            latest_record = patient["records"][-1]
                            status_color = (
                                "🔴"
                                if latest_record["prediction"] == "Positive"
                                else "🟢"
                            )
                            st.write(
                                f"**Latest:** {status_color} {latest_record['prediction']}"
                            )
                            st.write(f"**Date:** {latest_record['timestamp']}")
                            if latest_record.get("total_score"):
                                st.write(
                                    f"**Severity:** UPDRS {latest_record['total_score']:.1f}"
                                )
                            st.write(
                                f"**Confidence:** {latest_record['confidence']*100:.1f}%"
                            )
                        else:
                            st.write("**No tests**")
        else:
            st.info("No Parkinson's voice patients")

    with tab3:
        if st.session_state.parkinson_image_patients:
            st.markdown("### Parkinson's Image Analytics")
            total_patients = len(st.session_state.parkinson_image_patients)
            total_tests = sum(
                len(p["records"])
                for p in st.session_state.parkinson_image_patients.values()
                if p.get("records")
            )
            positive_cases = len(
                [
                    p
                    for p in st.session_state.parkinson_image_patients.values()
                    if p.get("records")
                    and any(
                        r.get("prediction") == "Parkinson's Detected"
                        for r in p["records"]
                    )
                ]
            )

            # Calculate average confidence
            confidence_scores = []
            for patient in st.session_state.parkinson_image_patients.values():
                if patient.get("records"):
                    for record in patient["records"]:
                        confidence_scores.append(record.get("confidence", 0))

            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Patients", total_patients)
            with col2:
                st.metric("Total Tests", total_tests)
            with col3:
                st.metric("Positive Cases", positive_cases)
            with col4:
                st.metric(
                    "Avg Confidence",
                    f"{avg_confidence*100:.1f}%" if confidence_scores else "N/A",
                )

            # Confidence distribution
            if confidence_scores:
                st.markdown("### 📈 Confidence Distribution")
                fig = px.histogram(
                    x=confidence_scores,
                    nbins=10,
                    title="Distribution of Prediction Confidence Scores",
                    labels={"x": "Confidence Score", "y": "Count"},
                )
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Patient List")
            for (
                patient_id,
                patient,
            ) in st.session_state.parkinson_image_patients.items():
                with st.expander(f"{patient['name']} (ID: {patient_id})"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Age:** {patient['age']}")
                        st.write(f"**Gender:** {patient['gender']}")
                        st.write(f"**Tests:** {len(patient.get('records', []))}")
                    with col2:
                        if patient.get("records") and len(patient["records"]) > 0:
                            latest_record = patient["records"][-1]
                            status_color = (
                                "🔴"
                                if latest_record["prediction"] == "Parkinson's Detected"
                                else "🟢"
                            )
                            st.write(
                                f"**Latest:** {status_color} {latest_record['prediction']}"
                            )
                            st.write(f"**Date:** {latest_record['timestamp']}")
                            st.write(
                                f"**Confidence:** {latest_record['confidence']*100:.1f}%"
                            )
                            if latest_record.get("image_file"):
                                st.write(f"**Image:** {latest_record['image_file']}")
                        else:
                            st.write("**No tests**")
        else:
            st.info("No Parkinson's image patients")

    with tab4:
        if st.session_state.parkinson_ensemble_patients:
            st.markdown("### Comprehensive Analysis Analytics")
            total_patients = len(st.session_state.parkinson_ensemble_patients)
            total_tests = sum(
                len(p["records"])
                for p in st.session_state.parkinson_ensemble_patients.values()
                if p.get("records")
            )
            positive_cases = len(
                [
                    p
                    for p in st.session_state.parkinson_ensemble_patients.values()
                    if p.get("records")
                    and any(r.get("ensemble_prediction") for r in p["records"])
                ]
            )

            # Calculate average ensemble confidence
            confidence_scores = []
            for patient in st.session_state.parkinson_ensemble_patients.values():
                if patient.get("records"):
                    for record in patient["records"]:
                        confidence_scores.append(record.get("ensemble_confidence", 0))

            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Patients", total_patients)
            with col2:
                st.metric("Total Tests", total_tests)
            with col3:
                st.metric("Positive Cases", positive_cases)
            with col4:
                st.metric(
                    "Avg Confidence",
                    f"{avg_confidence*100:.1f}%" if confidence_scores else "N/A",
                )

            # Ensemble confidence distribution
            if confidence_scores:
                st.markdown("### 📈 Ensemble Confidence Distribution")
                fig = px.histogram(
                    x=confidence_scores,
                    nbins=10,
                    title="Distribution of Ensemble Confidence Scores",
                    labels={"x": "Ensemble Confidence Score", "y": "Count"},
                )
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Patient List")
            for (
                patient_id,
                patient,
            ) in st.session_state.parkinson_ensemble_patients.items():
                with st.expander(f"{patient['name']} (ID: {patient_id})"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Age:** {patient['age']}")
                        st.write(f"**Gender:** {patient['gender']}")
                        st.write(f"**Tests:** {len(patient.get('records', []))}")
                    with col2:
                        if patient.get("records") and len(patient["records"]) > 0:
                            latest_record = patient["records"][-1]
                            status_color = (
                                "🔴" if latest_record["ensemble_prediction"] else "🟢"
                            )
                            prediction_text = (
                                "Parkinson's"
                                if latest_record["ensemble_prediction"]
                                else "Healthy"
                            )
                            st.write(f"**Latest:** {status_color} {prediction_text}")
                            st.write(f"**Date:** {latest_record['timestamp']}")
                            st.write(
                                f"**Confidence:** {latest_record['ensemble_confidence']*100:.1f}%"
                            )
                            st.write(
                                f"**Voice Confidence:** {latest_record['voice_confidence']*100:.1f}%"
                            )
                            st.write(
                                f"**Image Confidence:** {latest_record['image_confidence']*100:.1f}%"
                            )
                        else:
                            st.write("**No tests**")
        else:
            st.info("No comprehensive analysis patients")


# Main App
def main():
    with st.sidebar:
        st.markdown(
            '<h2 style="color: #2E86AB;">NeuroCare AI</h2>', unsafe_allow_html=True
        )
        st.markdown("---")

        # Navigation with icons and better styling
        nav_options = {
            "🏠 Home": "Home",
            "🧩 Autism Assessment": "Autism Assessment",
            "🎤 Parkinson's Voice Assessment": "Parkinson's Assessment",
            "🖼️ Parkinson's Image Assessment": "Parkinson's Image Assessment",
            "🔬 Parkinson's Comprehensive Analysis": "Parkinson's Ensemble Assessment",
            "📊 Patient Reports": "Patient Reports",
        }

        for label, page in nav_options.items():
            if st.button(
                label,
                use_container_width=True,
                type=(
                    "primary" if st.session_state.current_page == page else "secondary"
                ),
                key=f"nav_{page}",
            ):
                st.session_state.current_page = page
                st.rerun()

        st.markdown("---")
        st.markdown("### Quick Stats")

        autism_count = len(st.session_state.autism_patients)
        parkinson_count = len(st.session_state.parkinson_patients)
        parkinson_image_count = len(st.session_state.parkinson_image_patients)
        ensemble_count = len(st.session_state.parkinson_ensemble_patients)

        st.metric("Autism Patients", autism_count)
        st.metric("Parkinson's Voice", parkinson_count)
        st.metric("Parkinson's Image", parkinson_image_count)
        st.metric("Comprehensive", ensemble_count)

        st.markdown("---")
        st.markdown("###  About")

        with st.expander("**ENSEMBLE SYSTEM**"):
            st.markdown(
                """
            #### Multi-Modal Ensemble Approach
            **Combining Voice (96.6% Accuracy) + Image Analysis**

            **Weighted Ensemble:**
            - **Voice Model:** 70% weight (Primary - High Accuracy)
            - **Image Model:** 30% weight (Secondary - Visual Confirmation)

            **Expected Benefits:**
            - 2-5% accuracy improvement over individual models
            - Higher confidence scores for clear cases
            - Better robustness against individual model weaknesses
            - Comprehensive multi-modal clinical assessment

            **Technical Implementation:**
            - Real-time model output combination
            - Confidence-weighted decision making
            - Severity assessment integration
            - Clinical staging with enhanced reliability
            """
            )

        with st.expander(" **SEVERITY ASSESSMENT SYSTEM**"):
            st.markdown(
                """
            ####  Multi-Output Random Forest Regressor
            **What it does:** Predicts both Motor and Non-Motor UPDRS scores from voice features

            **Clinical Correlation Logic:**
            ```
            Vocal Feature Changes → Physical Symptom Severity
            ────────────────────────────────────────────────
            • Jitter/Shimmer Increase → Motor Instability ↑
            • HNR Decrease → Voice Quality Degradation ↑
            • PPE Increase → Disease Progression ↑
            • NHR Increase → Vocal Noise ↑
            • RPDE/DFA Changes → Signal Complexity Changes
            ```

            **Mathematical Foundation:**
            - **150 Regression Trees** (n_estimators=150)
            - **Maximum Depth 12** for complex relationships
            - **Standard Scaling** for feature normalization
            - **Multi-output** predicts both scores simultaneously

            **UPDRS Score Ranges:**
            - **Motor UPDRS:** 0-50 (Movement symptoms)
            - **Non-Motor UPDRS:** 0-50 (Other symptoms)
            - **Total Score:** 0-100 (Overall severity)
            """
            )

        with st.expander(" **CLINICAL STAGING ALGORITHM**"):
            st.markdown(
                """
            #### Movement Disorder Society (MDS) Guidelines
            **Evidence-Based Staging:** Uses UPDRS scores to classify disease progression

            **Staging Logic:**
            ```python
            if total_updrs < 15:    Stage 1 - Early (Unilateral)
            elif < 35:              Stage 2 - Mild (Bilateral)
            elif < 55:              Stage 3 - Moderate (Balance issues)
            elif < 75:              Stage 4 - Advanced (Assistance needed)
            else:                   Stage 5 - Severe (Wheelchair bound)
            ```

            **Hoehn & Yahr Correlation:**
            - **Stage 1-2:** Hoehn & Yahr 1-2 (Unilateral to mild bilateral)
            - **Stage 2:** Hoehn & Yahr 2 (Bilateral, no balance impairment)
            - **Stage 3:** Hoehn & Yahr 3 (Mild to moderate disability)
            - **Stage 4:** Hoehn & Yahr 4 (Severe disability)
            - **Stage 5:** Hoehn & Yahr 5 (Wheelchair bound or bedridden)

            **Treatment Recommendations:**
            - Based on clinical guidelines for each stage
            - Progressive intervention strategies
            - Multidisciplinary approach
            """
            )

        with st.expander(" **IMAGE ANALYSIS SYSTEM**"):
            st.markdown(
                """
            #### Deep Learning ResNet50 Architecture
            **What it does:** Analyzes medical images for Parkinson's disease detection

            **Model Architecture:**
            - **Base Model:** ResNet50 (Transfer Learning)
            - **Input Size:** 224x224 RGB images
            - **Output:** Binary classification (Healthy vs Parkinson's)
            - **Training:** Extensive dataset with data augmentation

            **Image Processing Pipeline:**
            ```
            Medical Image → Preprocessing → ResNet50 → Classification → Result
            ```

            **Technical Specifications:**
            - **Framework:** TensorFlow/Keras
            - **Preprocessing:** ResNet50 standard normalization
            - **Augmentation:** Rotation, flipping, brightness adjustment
            - **Confidence:** Multi-augmentation prediction averaging

            **Clinical Application:**
            - Medical image analysis for Parkinson's screening
            - High-confidence predictions with reliability indicators
            - Complementary to voice-based analysis
            """
            )

        with st.expander(" **VOICE FEATURE ANALYSIS**"):
            st.markdown(
                """
            #### 22 Vocal Parameters Measured

            **Fundamental Frequency (3 parameters):**
            - **MDVP:Fo(Hz)** - Average vocal cord vibration frequency
            - **MDVP:Fhi(Hz)** - Maximum fundamental frequency
            - **MDVP:Flo(Hz)** - Minimum fundamental frequency

            **Jitter Measurements (5 parameters):**
            - **MDVP:Jitter(%)** - Frequency instability percentage
            - **MDVP:Jitter(Abs)** - Absolute jitter
            - **MDVP:RAP** - Relative amplitude perturbation
            - **MDVP:PPQ** - Five-point period perturbation quotient
            - **Jitter:DDP** - Average absolute difference of differences

            **Shimmer Measurements (5 parameters):**
            - **MDVP:Shimmer** - Amplitude instability
            - **MDVP:Shimmer(dB)** - Shimmer in decibels
            - **Shimmer:APQ3** - Three-point amplitude perturbation quotient
            - **Shimmer:APQ5** - Five-point amplitude perturbation quotient
            - **MDVP:APQ** - Amplitude perturbation quotient

            **Harmonic Analysis (2 parameters):**
            - **NHR** - Noise-to-Harmonics Ratio
            - **HNR** - Harmonics-to-Noise Ratio

            **Nonlinear Measures (4 parameters):**
            - **RPDE** - Recurrence Period Density Entropy
            - **DFA** - Detrended Fluctuation Analysis
            - **spread1/spread2** - Nonlinear fundamental frequency variation
            - **PPE** - Pitch Period Entropy

            **Additional Parameters (3 parameters):**
            - **D2** - Correlation dimension
            """
            )

    # Page routing
    if st.session_state.current_page == "Home":
        show_homepage()
    elif st.session_state.current_page == "Autism Assessment":
        show_autism_assessment()
    elif st.session_state.current_page == "Parkinson's Assessment":
        show_parkinson_assessment()
    elif st.session_state.current_page == "Parkinson's Image Assessment":
        show_parkinson_image_assessment()
    elif st.session_state.current_page == "Parkinson's Ensemble Assessment":
        show_parkinson_ensemble_assessment()
    elif st.session_state.current_page == "Patient Reports":
        show_patient_reports()


if __name__ == "__main__":
    main()
