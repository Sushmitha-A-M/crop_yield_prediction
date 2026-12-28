
# 🌾 Crop Yield Prediction Based on Agricultural Conditions

## Project Overview
This project estimates crop yield (tonnes per hectare) from growing conditions. A user will enter the conditions in an app and get an estimated yield. It is part of the Big Bucks Innovation ML internship.

## Dataset
`04_crop_yield.csv`: 4,000 synthetic records.

| Column | Meaning |
|---|---|
| region | central, east, north, south, west |
| crop_type | cotton, maize, millet, rice, wheat |
| rainfall_mm | Rainfall (mm) |
| temperature_c | Temperature (°C) |
| soil_nitrogen, soil_phosphorus, soil_potassium | Soil N, P, K (unit not stated) |
| irrigation_hours_week | Irrigation hours per week |
| yield_tonnes_hectare | Crop yield (target) |

## Data Analysis
- No missing values or duplicate rows.
- The IQR rule flagged 33 temperature and 69 yield outliers. They are in realistic ranges, so they were kept.
- Rainfall (0.46) and irrigation (0.34) have the strongest correlation with yield.
- Rice has the highest typical yield and millet the lowest.
- Yields are similar across regions.

## Preprocessing
- **For training:** one-hot encode `region` and `crop_type`, and scale the numeric columns. Fit on training data only.
- `crop_yield_encoded.csv` shows label encoding.

## Files
- `crop_yield_prediction.ipynb`: data analysis
- `crop_yield_clean.csv`: cleaned data
- `crop_yield_encoded.csv`: label-encoded data

## Status
- [x] Data analysis
- [x] Model training and comparison
- [x] Application

## Model Performance
| Model | R² | RMSE | MAE |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting** *(Best)* | **0.8003** | **0.3739** | **0.3001** |
| XGBoost | 0.7978 | 0.3763 | 0.3026 |
| Linear Regression | 0.7935 | 0.3803 | 0.3052 |
| Ridge Regression | 0.7935 | 0.3803 | 0.3052 |
| Random Forest | 0.7817 | 0.3910 | 0.3154 |

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
- [x] Data analysis
- [ ] Model training and comparison
- [ ] Application

## Limitations
The data is synthetic and has no season or year column. Predictions are estimates, not farming advice.
