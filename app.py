import streamlit as st
import numpy as np
import joblib

model = joblib.load("modelo_ann.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

st.title("Predicción de Credit Score con ANN")

st.write("Ingrese los datos del cliente para predecir su categoría de riesgo.")

st.subheader("Datos del Cliente")

age = st.slider("Edad",18,80,30)

income = st.number_input("Ingreso anual",10000,200000,50000)

bank_accounts = st.slider("Número de cuentas bancarias",0,10,2)

credit_cards = st.slider("Número de tarjetas de crédito",0,10,3)

interest_rate = st.slider("Tasa de interés (%)",1,30,10)

debt = st.number_input("Deuda pendiente",0,100000,5000)

monthly_balance = st.number_input("Balance mensual",-5000,20000,2000)

st.subheader("Categorías de Credit Score")

st.info("""
0 → Riesgo Alto  
1 → Riesgo Medio  
2 → Riesgo Bajo (Buen Cliente)
""")

if st.button("Predecir Credit Score"):

    datos = np.array([[

        age,
        income,
        bank_accounts,
        credit_cards,
        interest_rate,
        debt,
        monthly_balance

    ]])

    datos_scaled = scaler.transform(datos)

    datos_pca = pca.transform(datos_scaled)

    pred = model.predict(datos_pca)

    if pred[0] == 0:
        categoria = "Riesgo Alto"
    elif pred[0] == 1:
        categoria = "Riesgo Medio"
    else:
        categoria = "Riesgo Bajo"

    st.success(f"Categoría Predicha: {pred[0]} - {categoria}")