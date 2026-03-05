# E-commerce Customer Churn Analysis

Análisis exploratorio de datos y modelado predictivo de churn en un entorno de e-commerce, utilizando un dataset de 250.000 transacciones sintéticas.

---

## Descripción del proyecto

Este proyecto aborda el desafío de **customer churn** en e-commerce a partir de un conjunto de 250.000 transacciones que integra datos demográficos, comportamiento de compra, importes, medios de pago y la etiqueta de abandono.

El objetivo es combinar un análisis exploratorio exhaustivo con técnicas de machine learning para:

- Descubrir patrones de consumo e identificar las variables con mayor incidencia en la retención.
- Validar hipótesis de negocio sobre el impacto de descuentos, métodos de pago y categorías de producto.
- Construir y comparar modelos predictivos de churn con métricas rigurosas.
- Generar un score de propensión al abandono por cliente, listo para integrarse en campañas de retención personalizadas.

---

## Estructura del repositorio

```
ecommerce-customer-churn/
├── Dataset/
│   └── ecommerce_customer_data_large.csv   # Dataset de transacciones
├── Notebook/
│   └── data_exploratory_analisys.ipynb     # Notebook principal (EDA + ML)
└── README.md
```

---

## Dataset

| Campo | Descripción |
|---|---|
| `Customer ID` | Identificador único por cliente |
| `Customer Name` | Nombre del cliente (generado con Faker) |
| `Customer Age` | Edad del cliente |
| `Gender` | Género del cliente |
| `Purchase Date` | Fecha de cada compra |
| `Product Category` | Categoría del producto adquirido |
| `Product Price` | Precio unitario del producto |
| `Quantity` | Cantidad de unidades compradas |
| `Total Purchase Amount` | Importe total de la transacción |
| `Payment Method` | Método de pago (Credit Card, PayPal, Cash) |
| `Returns` | Indicador de devolución (0 = no, 1 = sí) |
| `Churn` | Variable objetivo: abandono del cliente (0/1) |

El dataset es sintético, generado con la librería Faker de Python. Disponible en [Kaggle](https://www.kaggle.com/datasets/shriyashjagtap/e-commerce-customer-for-behavior-analysis).

---

## Hipótesis analizadas

1. **Gasto y frecuencia vs. churn**: Los clientes con mayor frecuencia de compra presentan menor propensión al abandono y mayor lifetime value.
2. **Método de pago vs. retención**: Los usuarios de wallets digitales (PayPal) muestran menor tasa de churn que quienes usan tarjeta.
3. **Categoría de producto vs. revenue**: Clientes concentrados en Electrónica o Libros tienen ticket promedio más alto y menor churn.
4. **Descuentos y fidelización**: Los programas de descuento y fidelización impactan positivamente en la recurrencia.
5. **Distribución geográfica**: La región de residencia del cliente influye en el comportamiento de compra.

---

## Metodología

### 1. Carga y calidad de datos
- Evaluación de nulos, duplicados y tipos de columnas.
- Detección de outliers por método IQR.
- Eliminación de columna duplicada (`AGE` == `CUSTOMER_AGE`).
- Imputación de nulos en `RETURNS` con 0 (sin devolución).

### 2. Análisis Exploratorio de Datos (EDA)

- **Univariado**: distribuciones de edad, precio, monto total, cantidad, género, método de pago y categoría.
- **Bivariado**: precio por categoría, gasto por método de pago, churn por género, matriz de correlación.
- **Multivariado**: segmentación por edad/gasto/churn, análisis cruzado categoría × método de pago × churn.
- **Temporal**: evolución mensual de compras entre 2020 y 2023.

### 3. Modelado de Machine Learning

#### Preprocesamiento
- `StandardScaler` para variables numéricas.
- `OneHotEncoder` para variables categóricas.
- Feature selection con `RandomForestClassifier`.

#### Modelos evaluados (9 configuraciones)

| Modelo | Variante |
|---|---|
| Random Forest | Baseline, `class_weight='balanced'`, SMOTE |
| Gradient Boosting | Baseline |
| Logistic Regression | Balanced + ajuste de umbral |
| XGBoost | `scale_pos_weight` + ajuste de umbral |
| LightGBM | `scale_pos_weight` + ajuste de umbral |

#### Métricas de evaluación
Accuracy, Precision, Recall, F1-score (clase churn) y ROC-AUC / PR-AUC.

---

## Resultados principales

### Variables más influyentes en el churn (Random Forest)
1. `TOTAL_PURCHASE_AMOUNT` — 30%
2. `PRODUCT_PRICE` — 29%
3. `CUSTOMER_AGE` — 21%

Las variables categóricas (`PRODUCT_CATEGORY`, `PAYMENT_METHOD`, `GENDER`) aportaron menos del 1% individualmente.

### Benchmark de modelos

| Modelo | Recall (churn) | Precision (churn) | F1 (churn) | ROC-AUC |
|---|---|---|---|---|
| Random Forest (baseline) | ~1% | 21% | 2% | ~0.50 |
| Random Forest (balanced) | <1% | 20% | 1.6% | ~0.50 |
| Random Forest (SMOTE) | 12% | 20% | 16% | ~0.50 |
| Gradient Boosting | ~0% | 0% | ~0% | ~0.50 |
| Logistic Regression (umbral 0.50) | 48% | 20% | 29% | ~0.50 |
| Logistic Regression (umbral 0.48) | ~100% | 20% | 33% | — |
| XGBoost + ajuste umbral | — | — | — | — |
| **LightGBM + ajuste umbral** | **mejor F1** | — | — | — |

### Conclusión

- **Random Forest y Gradient Boosting** no lograron captar churners (AUC ≈ 0.50, predicciones cercanas al azar).
- **Logistic Regression balanceada** fue el primer modelo útil: con umbral 0.48 detecta el ~100% de churners a costa de mayor tasa de falsos positivos.
- **XGBoost y LightGBM** con ajuste de umbral ofrecieron el mejor equilibrio general entre Recall y Precision.
- El dataset presenta señal muy débil para predecir churn, lo que sugiere que las variables disponibles no capturan suficientemente el comportamiento de abandono.

---

## Tecnologías utilizadas

- **Python 3**
- `pandas`, `numpy` — manipulación de datos
- `matplotlib`, `seaborn` — visualización
- `scipy` — estadística
- `missingno` — análisis de valores nulos
- `scikit-learn` — preprocesamiento, modelos y métricas
- `imbalanced-learn` — SMOTE y pipelines desbalanceados
- `xgboost`, `lightgbm` — modelos de gradient boosting

---

## Cómo ejecutar el proyecto

1. Clonar el repositorio:
   ```bash
   git clone <url-del-repositorio>
   ```

2. Instalar las dependencias:
   ```bash
   pip install pandas numpy matplotlib seaborn scipy missingno scikit-learn imbalanced-learn xgboost lightgbm
   ```

3. Descargar el dataset desde [Kaggle](https://www.kaggle.com/datasets/shriyashjagtap/e-commerce-customer-for-behavior-analysis) y colocarlo en `Dataset/ecommerce_customer_data_large.csv`.

4. Actualizar la ruta del archivo en la función `data_upload()` del notebook y ejecutar las celdas en orden.

---

## Autor

Nicolas Guisande

Proyecto Final — Carrera de Data Scientist · Data Science I · CoderHouse
