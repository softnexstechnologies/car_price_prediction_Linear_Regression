import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set page configuration
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3B82F6;
        margin-bottom: 1rem;
    }
    .prediction-box {
        background-color: #F0F9FF;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin: 20px 0;
    }
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
        border: none;
        padding: 10px 24px;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #2563EB;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🚗 Car Price Prediction System</h1>', unsafe_allow_html=True)
st.markdown("""
This app predicts car prices using Machine Learning (Linear Regression).
Adjust the parameters in the sidebar and click **Predict Price** to get an estimate.
""")

@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model = joblib.load('car_price_model.pkl')
        return model
    except:
        st.error("Model not found. Please run model_training.py first.")
        return None

def predict_price(model, input_data):
    """Make prediction using the loaded model"""
    try:
        # Create a DataFrame from input data
        input_df = pd.DataFrame([input_data])
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        return prediction
    except Exception as e:
        st.error(f"Error in prediction: {e}")
        return None

def main():
    # Load model
    model = load_model()
    if model is None:
        return
    
    # Sidebar for user input
    st.sidebar.markdown('<h2 class="sub-header">🚘 Car Specifications</h2>', unsafe_allow_html=True)
    
    # Brand selection
    brands = ['Toyota', 'Honda', 'Ford', 'BMW', 'Mercedes', 'Audi', 
              'Hyundai', 'Nissan', 'Chevrolet', 'Volkswagen']
    brand = st.sidebar.selectbox("Brand", brands, index=0)
    
    # Create columns for better layout
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        # Model year
        current_year = datetime.now().year
        model_year = st.slider("Model Year", 2000, current_year, 2018)
        
        # Age (calculated from model year)
        age = current_year - model_year
        st.info(f"Car Age: {age} years")
        
        # Mileage
        mileage = st.slider("Mileage (km)", 0, 300000, 50000, step=1000)
        
        # Engine Size
        engine_size = st.slider("Engine Size (L)", 1.0, 5.0, 2.0, 0.1)
    
    with col2:
        # Horsepower
        horsepower = st.slider("Horsepower", 50, 500, 150, step=10)
        
        # Fuel Type
        fuel_type = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'Hybrid', 'Electric'])
        
        # Transmission
        transmission = st.selectbox("Transmission", ['Manual', 'Automatic', 'CVT'])
        
        # Owner Count
        owner_count = st.slider("Number of Owners", 1, 5, 1)
        
        # Accident History
        accident_history = st.slider("Accident Count", 0, 3, 0)
    
    # Calculate brand encoding
    brand_encoding = {brand: idx for idx, brand in enumerate(brands)}
    brand_encoded = brand_encoding[brand]
    
    # Prepare input data
    input_data = {
        'brand': brand,
        'model_year': model_year,
        'age': age,
        'mileage': mileage,
        'engine_size': engine_size,
        'horsepower': horsepower,
        'fuel_type': fuel_type,
        'transmission': transmission,
        'owner_count': owner_count,
        'accident_history': accident_history,
        'brand_encoded': brand_encoded
    }
    
    # Prediction button
    st.sidebar.markdown("---")
    predict_button = st.sidebar.button("📊 Predict Price", type="primary")
    
    # Main content area
    if predict_button:
        with st.spinner("Predicting price..."):
            # Make prediction
            predicted_price = predict_price(model, input_data)
            
            if predicted_price is not None:
                # Display prediction
                st.markdown("---")
                st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                st.markdown(f"### 🎯 Predicted Car Price")
                st.markdown(f"# **${predicted_price:,.2f}**")
                
                # Add some context
                if predicted_price < 10000:
                    st.info("💡 This is an economical/budget car")
                elif predicted_price < 30000:
                    st.info("💡 This is a mid-range car")
                elif predicted_price < 60000:
                    st.info("💡 This is a premium car")
                else:
                    st.info("💡 This is a luxury car")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Display car details
                st.markdown("### 📋 Car Specifications Summary")
                details_col1, details_col2 = st.columns(2)
                
                with details_col1:
                    st.write(f"**Brand:** {brand}")
                    st.write(f"**Model Year:** {model_year}")
                    st.write(f"**Age:** {age} years")
                    st.write(f"**Mileage:** {mileage:,} km")
                    st.write(f"**Engine Size:** {engine_size}L")
                
                with details_col2:
                    st.write(f"**Horsepower:** {horsepower} HP")
                    st.write(f"**Fuel Type:** {fuel_type}")
                    st.write(f"**Transmission:** {transmission}")
                    st.write(f"**Owners:** {owner_count}")
                    st.write(f"**Accidents:** {accident_history}")
                
                # Create visualization
                st.markdown("### 📈 Price Analysis")
                
                # Create a comparison with average prices
                fig, ax = plt.subplots(1, 2, figsize=(12, 4))
                
                # Price by brand comparison
                brand_prices = {
                    'Toyota': 20000, 'Honda': 22000, 'Ford': 18000,
                    'BMW': 50000, 'Mercedes': 56000, 'Audi': 46000,
                    'Hyundai': 16000, 'Nissan': 19000, 
                    'Chevrolet': 17000, 'Volkswagen': 24000
                }
                
                brands_list = list(brand_prices.keys())
                avg_prices = list(brand_prices.values())
                
                ax[0].bar(brands_list, avg_prices, color='skyblue', alpha=0.7)
                ax[0].axhline(y=predicted_price, color='red', linestyle='--', 
                             label='Predicted Price')
                ax[0].set_xlabel('Brand')
                ax[0].set_ylabel('Average Price ($)')
                ax[0].set_title('Brand Price Comparison')
                ax[0].tick_params(axis='x', rotation=45)
                ax[0].legend()
                
                # Factors affecting price
                factors = ['Brand', 'Age', 'Mileage', 'Engine', 'Accidents']
                impact = [
                    brand_encoded * 1000,  # Simplified impact
                    -age * 1000,
                    -mileage * 0.1,
                    engine_size * 5000,
                    -accident_history * 3000
                ]
                
                colors = ['green' if x > 0 else 'red' for x in impact]
                ax[1].barh(factors, impact, color=colors, alpha=0.7)
                ax[1].set_xlabel('Impact on Price ($)')
                ax[1].set_title('Factors Affecting Price')
                ax[1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Price adjustment suggestions
                st.markdown("### 💡 Price Improvement Suggestions")
                
                suggestions = []
                if mileage > 150000:
                    suggestions.append("Consider reducing mileage (high mileage reduces value)")
                if accident_history > 0:
                    suggestions.append("No accident history increases value significantly")
                if owner_count > 2:
                    suggestions.append("Fewer owners generally means higher value")
                if age > 10:
                    suggestions.append("Older cars have higher depreciation")
                
                if suggestions:
                    for suggestion in suggestions:
                        st.write(f"• {suggestion}")
                else:
                    st.success("✅ Your car specifications are good for maintaining value!")
                
                # Download prediction as CSV
                st.markdown("### 💾 Export Prediction")
                result_df = pd.DataFrame([{
                    'Predicted_Price': predicted_price,
                    'Brand': brand,
                    'Model_Year': model_year,
                    'Mileage_km': mileage,
                    'Engine_Size_L': engine_size,
                    'Horsepower': horsepower,
                    'Fuel_Type': fuel_type,
                    'Transmission': transmission,
                    'Owner_Count': owner_count,
                    'Accident_Count': accident_history
                }])
                
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Prediction Details",
                    data=csv,
                    file_name=f"car_price_prediction_{brand}_{model_year}.csv",
                    mime="text/csv"
                )
    
    # Information section (when no prediction yet)
    else:
        st.markdown("### ℹ️ How to Use This App")
        st.write("""
        1. **Select your car specifications** using the controls in the sidebar
        2. **Click the 'Predict Price' button** to get an estimated price
        3. **View detailed analysis** including price breakdown and suggestions
        
        ### 📊 Model Information
        - **Algorithm:** Linear Regression
        - **Training Data:** 1000+ car records
        - **Features Used:** Brand, Age, Mileage, Engine Size, Horsepower, Fuel Type, Transmission, Owner Count, Accident History
        
        ### ⚠️ Important Notes
        - Predictions are estimates based on historical data
        - Actual market prices may vary
        - Condition, location, and market demand affect final price
        """)
        
        # Show sample data
        if st.checkbox("Show Sample Training Data"):
            try:
                sample_data = pd.read_csv('car_data.csv').head(10)
                st.dataframe(sample_data)
            except:
                st.warning("Sample data not available. Run data_generator.py first.")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>Built with ❤️ using Streamlit & Scikit-learn</p>
            <p>Car Price Prediction System • ML Linear Regression Model</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()