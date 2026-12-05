import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configuración de página de Streamlit para una interfaz moderna
st.set_page_config(
    page_title="Predicción de Rendimiento (MPG)",
    page_icon="🚗",
    layout="centered"
)

# Estilo CSS personalizado para mejorar la interfaz
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #2e7d32;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        color: white;
    }
    .result-card {
        background-color: #e8f5e9;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2e7d32;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Título de la aplicación con ícono y descripción
st.title("🚗 Predicción de Rendimiento de Combustible")
st.markdown(
    """
    Bienvenido a la herramienta de estimación de consumo de combustible. 
    Esta aplicación utiliza un modelo predictivo optimizado de **Árbol de Decisión** 
    para calcular las Millas Por Galón (MPG) estimadas de un vehículo basándose en sus especificaciones.
    """
)

# Cargar el modelo serializado (Pipeline completo)
@st.cache_resource
def cargar_modelo():
    try:
        return joblib.load('decision_tree_model.joblib')
    except Exception as e:
        st.error(f"Error al cargar el archivo 'decision_tree_model.joblib': {e}")
        return None

model = cargar_modelo()

if model is not None:
    st.subheader("🔧 Especificaciones del Vehículo")
    st.write("Ajusta los parámetros para obtener la predicción instantánea:")
    
    # Crear columnas para organizar los controles interactivos
    col1, col2 = st.columns(2)
    
    with col1:
        cylinders = st.selectbox(
            "Número de Cilindros",
            options=[3, 4, 5, 6, 8],
            index=1,  # Defecto en 4
            help="Cantidad de cilindros del motor del vehículo."
        )
        
        weight = st.slider(
            "Peso del Vehículo (lbs)",
            min_value=1500,
            max_value=5200,
            value=2800,
            step=50,
            help="Peso bruto del auto expresado en libras."
        )
        
        acceleration = st.slider(
            "Aceleración (0-60 mph en segundos)",
            min_value=8.0,
            max_value=25.0,
            value=15.5,
            step=0.1,
            help="Tiempo en segundos que tarda en acelerar de 0 a 60 millas por hora."
        )

    with col2:
        model_year = st.slider(
            "Año del Modelo (1970 - 1982)",
            min_value=70,
            max_value=82,
            value=76,
            step=1,
            format="19%d",
            help="Año de fabricación del modelo (rango del dataset)."
        )
        
        origin = st.radio(
            "Región de Origen",
            options=['usa', 'europe', 'japan'],
            index=0,
            format_func=lambda x: x.upper(),
            help="País o continente de fabricación."
        )

    # Crear el botón para ejecutar la predicción
    if st.button("⚡ Calcular Rendimiento Estimado"):
        # Construir el DataFrame de entrada con las variables originales de entrenamiento
        # Nota: El pipeline de scikit-learn se encarga del preprocesamiento interno (OneHotEncoder y StandardScaler)
        input_data = pd.DataFrame({
            'cylinders': [cylinders],
            'weight': [weight],
            'acceleration': [acceleration],
            'model_year': [model_year],
            'origin': [origin]
        })
        
        try:
            # Ejecutar la predicción con el Pipeline completo
            prediction = model.predict(input_data)[0]
            
            # Mostrar el resultado bonito en la interfaz
            st.markdown(f"""
                <div class="result-card">
                    <h3 style='margin:0; color:#1b5e20;'>📉 Rendimiento Estimado:</h3>
                    <p style='font-size: 32px; font-weight: bold; margin: 5px 0 0 0; color: #2e7d32;'>
                        {prediction:.2f} MPG
                    </p>
                    <span style='font-size: 14px; color: #555;'>
                        Equivalente a aprox. {235.215 / prediction:.2f} L/100km
                    </span>
                </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Ocurrió un error al procesar la predicción: {e}")
else:
    st.warning("⚠️ Por favor, asegúrate de que el archivo 'decision_tree_model.joblib' esté en el mismo directorio que este script para que funcione la app.")
