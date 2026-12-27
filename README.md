# ACA 1 — Sistema Predictivo de Retención CRM (Grupo 13)

**Autor:** Gabriel Jaime Montoya Betancur (participación individual)  
**Programa:** Especialización en Inteligencia Artificial (CUN)  
**Repositorio:** https://github.com/GabrielMontoyaBetancur/aca1-crm-churn-grupo13

## Estructura del proyecto
- `train_pipeline.py` y `ACA1_CRM_Olist_Grupo13.ipynb`: preprocesamiento (Olist), validación cruzada estratificada (5-Fold) y entrenamiento.
- `app.py`: aplicación interactiva en Streamlit (simulación individual y evaluación por lotes mediante CSV).
- `artifacts/`: modelos `.joblib`, `model_comparison.csv` y `metadata.json`.
- `requirements.txt` e `INSTRUCCIONES_WINDOWS.txt`: dependencias y guía de ejecución en Windows.

## Ejecución local en Windows
```powershell
.venv\Scripts\activate
python train_pipeline.py
streamlit run app.py
