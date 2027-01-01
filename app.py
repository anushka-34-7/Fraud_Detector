
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="UPI Fraud Detector",
    page_icon="🔐",
    layout="centered"
)

API_URL = "https://upi-fraud-detector-gb17.onrender.com/predict"


# Application heading
st.title("🔐 UPI Fraud Detection System")

st.write(
    "Enter transaction details to check "
    "whether a UPI transaction is potentially fraudulent."
)

st.divider()


# Transaction details form
st.subheader("Transaction Details")

with st.form("transaction_form"):

    amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=1.0,
        value=1000.0,
        step=100.0
    )

    location = st.selectbox(
        "Location",
        [
            "Bangalore",
            "Chennai",
            "Delhi",
            "Foreign",
            "Hyderabad",
            "Kolkata",
            "Mumbai",
            "Unknown"
        ]
    )

    merchant_category = st.selectbox(
        "Merchant Category",
        [
            "Bills",
            "Food",
            "Shopping",
            "Transfer",
            "Travel"
        ]
    )

    hour = st.slider(
        "Transaction Hour",
        0,
        23,
        14
    )

    sender_id = st.number_input(
        "Sender ID",
        min_value=0,
        value=101,
        step=1
    )

    receiver_id = st.number_input(
        "Receiver ID",
        min_value=0,
        value=202,
        step=1
    )

    submit = st.form_submit_button(
        "Check Transaction",
        use_container_width=True
    )


# Fraud prediction
if submit:

    transaction = {
        "amount": amount,
        "location": location,
        "merchant_category": merchant_category,
        "hour": hour,
        "sender_id": sender_id,
        "receiver_id": receiver_id
    }

    try:

        with st.spinner("Analyzing transaction..."):

            response = requests.post(
                API_URL,
                json=transaction,
                timeout=15
            )

        if response.status_code == 200:

            result = response.json()

            probability = result["fraud_probability"]
            percentage = probability * 100

            st.divider()
            st.subheader("Prediction Result")

            if result["is_fraud"] == 1:

                st.error(
                    "⚠️ Potential Fraudulent Transaction"
                )

            else:

                st.success(
                    "✅ Legitimate Transaction"
                )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Fraud Probability",
                    f"{percentage:.2f}%"
                )

            with col2:
                st.metric(
                    "Prediction",
                    result["label"]
                )

            st.write("Fraud Probability Indicator")

            st.progress(
                max(
                    0,
                    min(100, int(round(percentage)))
                )
            )

            st.caption(
                "This is an ML-based prediction, "
                "not a guarantee of transaction safety."
            )

        else:

            st.error(
                f"API Error: {response.status_code}"
            )
            st.write(response.text)

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Start your backend first."
        )

    except requests.exceptions.Timeout:

        st.error("API request timed out.")

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")

    except (ValueError, KeyError) as error:

        st.error(f"Invalid API response: {error}")
