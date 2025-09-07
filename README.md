# Clasificación de Enfermedades Cardiovasculares con Aprendizaje Automático

## 📌 Descripción
Este proyecto corresponde al **Trabajo de Fin de Máster** en Inteligencia Artificial orientado a salud.  
El objetivo es desarrollar y evaluar modelos de **aprendizaje automático** para la predicción de **enfermedad cardiovascular**, utilizando la base de datos pública **UCI Heart Disease**.

## 🎯 Objetivos
- Realizar un análisis exploratorio de los datos.  
- Entrenar y comparar diferentes modelos de clasificación.  
- Seleccionar el modelo con mejor rendimiento.  
- Evaluar su calibración y explicabilidad.  

## 📂 Estructura del repositorio
```
TFM-Cardio/
│
├── data/                 # Dataset utilizado
├── notebooks/            # Jupyter notebooks con el flujo de trabajo
├── src/                  # Scripts en Python
├── report/
│   ├── figures/          # Gráficas generadas (EDA, ROC, PR, calibración, SHAP…)
│   ├── tables/           # Tablas de métricas y resultados
│
├── docs/                 # Documento de la memoria del TFM
└── README.md             # Descripción general del proyecto
```

## 📊 Resultados principales
- El modelo **XGBoost** obtuvo el mejor rendimiento (AUC ≈ 0.95).  
- Buen equilibrio entre sensibilidad y especificidad (matriz de confusión).  
- Curvas **Precision–Recall** y **calibración** demostraron fiabilidad en las predicciones.  
- El análisis con **SHAP** permitió identificar las variables más influyentes: número de vasos coronarios afectados, talasemia y depresión del segmento ST.  

## 🛠️ Requisitos
- Python ≥ 3.9  
- Bibliotecas: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `xgboost`, `shap`  

## 🚀 Ejecución
1. Clonar el repositorio:  
   ```bash
   git clone https://github.com/toscar2202/TFM-Cardio.git
   cd TFM-Cardio
   ```
2. Instalar dependencias:  
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecutar notebooks desde `notebooks/` o scripts desde `src/`.  

## 📖 Documento
El documento completo del TFM se encuentra en la carpeta `docs/`.

## 👤 Autor
Trabajo desarrollado por **Leo Toscano** (2025).
