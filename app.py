import streamlit as st
import pickle
import pandas as pd

model=pickle.load(open("model.pkl","rb"))
le=pickle.load(open("label_encode.pkl","rb"))
columns=pickle.load(open("columns.pkl","rb"))

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌱")
st.title(" Smart Crop Recommendation System 🌾")

st.write("Enter soil and weather details :")

col1,col2=st.columns(2)

with col1:
  N=st.number_input("Nitrogen (N)",0,140,90)
  P=st.number_input("Phosphorus (P)",0,145,40)
  K = st.number_input("Potassium (K)", 0, 205, 40)
  ph = st.number_input("pH Value", 0.0, 14.0, 6.5)


with col2:
    temp = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, 80.0)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 300.0, 200.0)

if st.button("Predict Crop"):
   input_data=pd.DataFrame([{
      'N':N,
      'P': P,
        'K': K,
        'temperature': temp,
        'humidity': humidity,
        'ph': ph,
        'rainfall': rainfall

   }])

   input_data['NPK']=(input_data['N']+input_data['P']+input_data['K'])/3
   input_data['THI']=input_data['temperature']*input_data['humidity']/100

   input_data['rainfall_level']=pd.cut(
      input_data['rainfall'],
      bins=[0, 50, 100, 200, 300],
      labels=['Low', 'Medium', 'High', 'Very High']
   )
   def ph_category(p):
      if p < 5.5:
         return 'Acidic'
      elif p <= 7.5:
         return 'Neutral'
      else:
         return 'Alkaline'
   input_data['ph_category']=input_data['ph'].apply(ph_category)
  
   input_data['temp_rain']=input_data['temperature']*input_data['rainfall']
   input_data['ph_rain']=input_data['ph']*input_data['rainfall']
   input_data=pd.get_dummies(input_data)

   input_data=input_data.reindex(columns=columns,fill_value=0)

   prediction=model.predict(input_data)
   crop=le.inverse_transform(prediction)

   st.success(f"Recommended Crop :{crop[0]}")

   crop_prices={
        "rice": 2000,
        "maize": 1800,
        "cotton": 2500,
        "coffee": 3000,
        "banana": 2200,
        "apple": 3500
   }

   profit=crop_prices.get(crop[0],1500)
   st.info(f"Estimated Profit per acre: ₹{profit}")