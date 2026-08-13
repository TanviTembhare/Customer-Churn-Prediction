
import streamlit as st
import pandas as pd
import joblib

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# LOAD SAVED MODEL AND PREPROCESSOR

@st.cache_resource
def load_models():

    model = joblib.load(
        "customer_churn_model.pkl"
    )

    preprocessor = joblib.load(
        "customer_churn_preprocessor.pkl"
    )

    return model, preprocessor


model, preprocessor = load_models()

# FEATURE ENGINEERING

def create_engineered_features(data):

    data = data.copy()

    # Total voice usage
    data["Total minutes"] = (
        data["Total day minutes"]
        + data["Total eve minutes"]
        + data["Total night minutes"]
    )

    # Total number of calls
    data["Total calls"] = (
        data["Total day calls"]
        + data["Total eve calls"]
        + data["Total night calls"]
        + data["Total intl calls"]
    )

    # Total charges
    data["Total charge"] = (
        data["Total day charge"]
        + data["Total eve charge"]
        + data["Total night charge"]
        + data["Total intl charge"]
    )

    # High customer service calls
    data["High service calls"] = (
        data["Customer service calls"] >= 4
    ).astype(int)

    return data

# APPLICATION TITLE

st.title("📊 Customer Churn Prediction System")

st.write(
    "Enter the customer's information below to predict "
    "the likelihood of customer churn."
)

st.divider()

# CUSTOMER INFORMATION

st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

# COLUMN 1

with col1:

    state = st.selectbox(
        "State",
        [
            "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC",
            "DE", "FL", "GA", "HI", "IA", "ID", "IL", "IN",
            "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN",
            "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ",
            "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI",
            "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA",
            "WI", "WV", "WY"
        ]
    )

    account_length = st.number_input(
        "Account Length",
        min_value=1,
        max_value=300,
        value=100
    )

    area_code = st.selectbox(
        "Area Code",
        [408, 415, 510]
    )

    international_plan = st.selectbox(
        "International Plan",
        ["No", "Yes"]
    )

    voice_mail_plan = st.selectbox(
        "Voice Mail Plan",
        ["No", "Yes"]
    )

    number_vmail_messages = st.number_input(
        "Number of Voicemail Messages",
        min_value=0,
        max_value=50,
        value=0
    )

# COLUMN 2

with col2:

    total_day_minutes = st.number_input(
        "Total Day Minutes",
        min_value=0.0,
        max_value=400.0,
        value=180.0
    )

    total_day_calls = st.number_input(
        "Total Day Calls",
        min_value=0,
        max_value=200,
        value=100
    )

    total_day_charge = st.number_input(
        "Total Day Charge",
        min_value=0.0,
        max_value=100.0,
        value=30.0
    )

    total_eve_minutes = st.number_input(
        "Total Evening Minutes",
        min_value=0.0,
        max_value=400.0,
        value=200.0
    )

    total_eve_calls = st.number_input(
        "Total Evening Calls",
        min_value=0,
        max_value=200,
        value=100
    )

    total_eve_charge = st.number_input(
        "Total Evening Charge",
        min_value=0.0,
        max_value=50.0,
        value=15.0
    )

    total_night_minutes = st.number_input(
        "Total Night Minutes",
        min_value=0.0,
        max_value=400.0,
        value=200.0
    )

    total_night_calls = st.number_input(
        "Total Night Calls",
        min_value=0,
        max_value=200,
        value=100
    )

# COLUMN 3

with col3:

    total_night_charge = st.number_input(
        "Total Night Charge",
        min_value=0.0,
        max_value=50.0,
        value=10.0
    )

    total_intl_minutes = st.number_input(
        "Total International Minutes",
        min_value=0.0,
        max_value=30.0,
        value=10.0
    )

    total_intl_calls = st.number_input(
        "Total International Calls",
        min_value=0,
        max_value=30,
        value=4
    )

    total_intl_charge = st.number_input(
        "Total International Charge",
        min_value=0.0,
        max_value=20.0,
        value=3.0
    )

    customer_service_calls = st.number_input(
        "Customer Service Calls",
        min_value=0,
        max_value=10,
        value=1
    )

# PREDICTION

st.divider()

if st.button(
    "🔍 Predict Customer Churn",
    use_container_width=True
):

    # Create customer DataFrame

    customer_data = pd.DataFrame({

        "State": [state],

        "Account length": [account_length],

        "Area code": [area_code],

        "International plan": [international_plan],

        "Voice mail plan": [voice_mail_plan],

        "Number vmail messages": [
            number_vmail_messages
        ],

        "Total day minutes": [
            total_day_minutes
        ],

        "Total day calls": [
            total_day_calls
        ],

        "Total day charge": [
            total_day_charge
        ],

        "Total eve minutes": [
            total_eve_minutes
        ],

        "Total eve calls": [
            total_eve_calls
        ],

        "Total eve charge": [
            total_eve_charge
        ],

        "Total night minutes": [
            total_night_minutes
        ],

        "Total night calls": [
            total_night_calls
        ],

        "Total night charge": [
            total_night_charge
        ],

        "Total intl minutes": [
            total_intl_minutes
        ],

        "Total intl calls": [
            total_intl_calls
        ],

        "Total intl charge": [
            total_intl_charge
        ],

        "Customer service calls": [
            customer_service_calls
        ]
    })


    # Create the same engineered features
    # used during model training

    customer_data = create_engineered_features(
        customer_data
    )


    # Apply preprocessing

    processed_data = preprocessor.transform(
        customer_data
    )


    # Make prediction

    prediction = model.predict(
        processed_data
    )[0]


    # Calculate churn probability

    probability = model.predict_proba(
        processed_data
    )[0, 1]

    # DISPLAY RESULT
    
    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "⚠️ Customer is likely to CHURN"
        )

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        st.warning(
            "Consider offering a retention strategy, "
            "such as personalized support or a suitable plan."
        )

    else:

        st.success(
            "✅ Customer is likely to STAY"
        )

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        st.info(
            "The customer is currently predicted to remain "
            "with the service."
        )
