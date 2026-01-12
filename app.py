import streamlit as st
import pickle
import pandas as pd

#load
with open ('f1_model.pkl', 'rb') as f:
    model = pickle.load(f)
    
with open('team_dict.pkl', 'rb') as f:
    team_dict = pickle.load(f)

#UI
st.title("F1 Podium Prediction")
st.write("Enter race details to predict if a driver will finish in the Top 3.")

#grid position is always from 1 to 20 

grid_pos = st.slider("Starting Grid Position",1,20,1)

#team selection
team_name = st.selectbox("Select Team", list(team_dict.keys()))
team_id = team_dict[team_name]

#year
year = st.number_input("Select Race Year", 1950, 2026, 2025)


#logic of prediction

if st.button("Predict Race Outcome"):
    input_data = [[grid_pos, team_id, year]]
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"The driver is predicted to finish on the Podium! (Probability: {probability*100:.2f}%)")
        st.balloons
    else:
        st.error(f"The driver is not predicted to finish on the Podium. (Probability: {probability*100:.2f}%)")
        st.write("Reason: Starting position too low or team performance data suggests otherwise.")
        
st.markdown("---")
st.caption("Built by Aditya Ranjan | Model: Random Forest Classifier")
    
    
