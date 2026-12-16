import streamlit as st
import pandas as pd
import numpy as np
import pickle 
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder

model=load_model('model2.h5')

with open('label_gender2.pkl','rb') as file:
    label=pickle.load(file)

with open('encoder2.pkl','rb') as file:
    ohe=pickle.load(file)

with open('scaler2.pkl','rb') as file:
    scaler=pickle.load(file)

## 1 bsically creating thse structure of web application without using html streamlit creates its own
st.title("Customer Churn Prediction")

CreditScore = st.number_input("Credit Score")
Geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
Gender = st.selectbox("Gender", ["Male", "Female"])
Age = st.slider("Age",18,92)
Tenure = st.slider("Tenure",0,10)
Balance = st.number_input("Balance")
NumOfProducts = st.slider("Number of Products",1,4)
HasCrCard = st.selectbox("Has Credit Card", [0, 1])
IsActiveMember = st.selectbox("Is Active Member", [0, 1])
Exited=st.selectbox("isExited",[0,1])


# 2 Prepare the input data
input_data = pd.DataFrame({
    'CreditScore': [CreditScore],
    'Gender':[label.transform([Gender])[0]],
    'Age': [Age],
    'Tenure': [Tenure],
    'Balance': [Balance],
    'NumOfProducts': [NumOfProducts],
    'HasCrCard': [HasCrCard],
    'IsActiveMember': [IsActiveMember],
    'Exited': [Exited]
})
encoded_data=ohe.transform([[Geography]])
encoded_data_df=pd.DataFrame(encoded_data,columns=ohe.get_feature_names_out(['Geography']))

input_df=pd.concat([input_data.reset_index(drop=True),encoded_data_df],axis=1)



# 3. Apply scaler
input_scaled=scaler.transform(input_df)

# 4. Predict when button is clicked




# Predict
if st.button("Predict"):
    prediction = model.predict(input_scaled)
    st.success(f"Predicted Value: {prediction[0][0]:.2f}")
    