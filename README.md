# Acerca del desafío Telecom X - Parte 2: Análisis de evasión de clientes
La misión es desarrollar modelos predictivos capaces de prever qué clientes tienen mayor probabilidad de cancelar sus servicios en TelecomX.

La empresa quiere anticiparse al problema de la cancelación, y se necesita construir un pipeline robusto para esta etapa inicial de modelado.

🧠 Objetivos del Desafío

* Preparar los datos para el modelado (tratamiento, codificación, normalización).

* Realizar análisis de correlación y selección de variables.

* Entrenar dos o más modelos de clasificación.

* Evaluar el rendimiento de los modelos con métricas.

* Interpretar los resultados, incluyendo la importancia de las variables.

* Crear una conclusión estratégica señalando los principales factores que influyen en la cancelación.

# Preparación de los datos

## Extracción del Archivo Tratado
Se debió utilizar el mismo archivo tratado en la Parte 1 del desafío Telecom X. Debe contener solo las columnas relevantes, ya con los datos corregidos y estandarizados.
El archivo se pued descargar de: https://github.com/paulinarothermel/Challenge3_Telecomx_2parte_Alura/blob/main/datos_tratados.csv

## Análisis exploratorio
**Observaciones:**
* No se encuentran registros nulos
* El dataset está bien estructurado
* No se registran insistencia en cuanto al tipo de datos
* El conjunto de datos tratados ya no posee columnas irrelevantes a los modelos predictivos, como identificadores únicos (por ejemplo, el ID del cliente)

## Verificación de la Proporción de Cancelación (Churn)
* Se observa desbalance de clases con solamente un 26,5% de clientes que cancelaron, factor a tener cuenta pues afecta al rendimiento de los modelos.

**Observaciones**
* A la exploración visual, existen variables categóricas altamente correlacionadas con Cancelación:

    - Tipo_comtrato: Los clientes con contrato "Month_to_month" tienen una tasa de abandono notablemente más alta.

    - Metodo_pago: "Electronic_check" tiene mayor Cancelación que pagos automáticos.

* Servivios como soporte_tecnico, tv_streaming, seguridad_online: en presencia de estos servicios los clientes tienden menos a cancelar..
* Otros factores como tener dependientes tienen influencia leve, mostrando que en general los clientes con vínculos familiares tienden a ser más leales.
* El género no influye en la permanencia de los clientes, tampoco el tener teléfono (pues casi todos tienen teléfono)
* En cuanto a la Permanencia, se observó que la mayoría de las cancelaciones ocurren en los primeros meses de contratación.
* Por su parte los cargos mensuales y diarios elevados se relacionan con una mayor tasa de cancelación, mientras que los cargos totales elevados tienen menor tasa de Cancelación, en coincidencia con lo hallado en la permanencia. La columna Cuentas_diarias ofrece la misma información que Cargo_mensual
* Las variables numéricas poseen escalas muy diferentes y deben ser normalizadas.
* Variables en las que se no observa relación con la cancelación o es muy leve: 'Genero', 'Tiene_pareja', 'Tiene_telefono', 'Tv_stream', 'Peliculas_streaming'

## Encoding
Transforma las variables categóricas a formato numérico para hacerlas compatibles con los algoritmos de machine learning

## Correlación y Selección de Variables
Se calculó matriz de correlación y se eliminaron variables que presentaron correlación entre -0.15 y 0.15, dejando solamente las más importantes.

# Modelado predictivo
Separación de Datos
Divide el conjunto de datos en entrenamiento y prueba para evaluar el rendimiento del modelo. Se empleó una división de 70% para entrenamiento y 30% para prueba.

## Estandarización
Se evaluó la necesidad de normalizar o estandarizar los datos, según los modelos que se aplicarán. Aunque los modelos basados en árboles, como Decision Tree, Random Forest y XGBoost, no son sensibles a la escala de los datos, los modelos basados en distancia euclidiana, como KNN, Regresión Logística y Redes Neuronales, sí requieren este preprocesamiento para que los coeficientes o las distancias se calculen correctamente, por lo tanto se realizará esta práctica para este desafío.

La Estandarización con StandardScaler convierte cada variable a una escala común, con media 0 y desviación estándar 1. La práctica correcta es ajustar el StandardScaler a los datos de entrenamiento y luego aplicar la misma transformación a los datos de entrenamiento y prueba, para que las estadísticas empleadas para escalar los datos de prueba sean consistentes con las del conjunto de entrenamiento.

## Creación de Modelos
El entrenamiento de estos modelos se realizó con optimización de hiperparámetros y validación cruzada. Además se evaluaron modelos con y sin balaneo de clases con SMOTE, para los algoritmos de Regresión Logística, KNN, Naive Bayes y Árboles de decisión.
Consideración: En el contexto de tener que detectar clientes que eventualmente podrían darse de baja, es más importante minimizar los falsos negativos, incluso si esto implicara tener más falsos positivos. Por lo tanto, en la optimización de hiperparámetros el enfoque fue maximizar la sensibilidad (recall) para la clase minoritaria (Cancelación = 1), es decir que en la optimización de los hiperparámetros se buscaron en primera instancia los modelos con el mejor recall, y luego, como scoring=recall generó demasiados falsos positivos, se utilizaró scoring=roc_auc.

## Evaluación de los Modelos
Se evaló cada modelo utilizando las siguientes métricas: Precisión, Recall, F1-score y AUC-ROC. La exactitud es una métrica que no se tuvo en consideración debido al desbalance de clases.
**Análisis por métricas clave:**
* Recall (Clase 1 o positiva): De acuerdo a esta métrica, la Regresión Logística (optimizada para Recall), Naive Bayes (con SMOTE, optimizado para ROC-AUC), la Regresión Logística (con SMOTE, optimizado para ROC-AUC) y el Árbol de decisión (con SMOTE, optimizado para ROC-AUC) son modelos que muestran un rendimiento sólido con un recall que va de 0.82 a 0.78, o sea que detectan entre un 82% y un 78% de los clientes que van a cancelar.
* Precisión (Clase 1 o positiva): En este sentido los modelos entrenados no muestran tan buena performance, pues los modelos de Regresión Logística y Naive Bayes (con y sin SMOTE) aunque poseen alto Recall, su precisión se ubica en el rango de 0.48-0.51, o sea que casi la mitad de los clientes que detecta en riesgo de cancelación son en realidad falsos positivos.
* F1-Score (Clase 1 o positiva): esta métrica es interesante para observar porque es un balance entre entre recall y precision. En este sentido los mejores modelos resultan Regresión Logística (con SMOTE, optimizado para ROC-AUC) y el Árbol de decisión (con SMOTE, optimizado para ROC-AUC) con 0.62 indicando buen equilibrio entre capturar la mayor cantidad de clientes en fuga sin producir tantos falsos positivos.
* ROC-AUC: mide la capacidad de un modelo para distinguir entre clases. Y al respecto, se observa que todos los modelos con balance de clases (SMOTE) poseen puntuaciones entre 0.73 y 0.76. Los mdelos de Árbol de decisión y Regresión Logística que emplean SMOTE mejoran esta métrica, o sea que fueron benefiados por el balanceo de clases.

**Conclusión**
El modelo que brinda un enfoque más equilibrado entre Recall y Precisión podría ser el Árbol de decisión con SMOTE optimizado para ROC-AUC, o bien (Recall: 0.79, Precision: 0.51, F1: 0.62) o la Regresión Logística con SMOTE optimizada para ROC AUC (Recall: 0.80, Precision: 0.50, F1: 0.62).

## Importancia de las variables en el modelo elegido
De los dos modelos considerados como posibles, la Regresión Logística es uno de los modelos más interpretables.
En este modelo la importancia de una variable se mide por el valor absoluto de su coeficiente. Un coeficiente positivo indica que un aumento en el valor de la variable incrementa la probabilidad de que el cliente se fugue, mientras que un coeficiente negativo tiene el efecto contrario.

Analizando estas métricas se puede determinar la relevancia de cada característica. Analicemos las más importantes.
* La Permanenecia posee el coeficiente de valor absoluto más alto, la permanencia o antigüedad del cliente es el predictor más importante. Es un coeficiente negativo: a mayor timpo de permanencia, menor es la probabilidad de que un cliente se dé de baja: Se relaciona con la lealtad del cliente.
* el Cargo total es un coeficiente positivo y alto, o sea que a mayor cargo total, mayor es la probabilidad de cancelación del servicio.
* Contrato de dos años: es un coeficiente negativo, por tanto es un factor que reduce posibilidad de cancelación.
* Contrato mensual: es un coeficiente positivo, entonces al contrario que el coeficiente anterior, un contrato mes a mes aumenta la inestabilidad del cliente.
* Otro factor que parece pesar bastante es la facturación electrónica y el cheque electrónico, aumentando riesgo de fuga.

## Estrategias de retención propuestas

- Prestar especial atención en los contratos mensuales y tratar de migrar a contratos anuales.
- Promocionar los sistemas de pagos automáticos y eliminar el uso de cheques electrónicos.
- Implementar programas de retención para clientes nuevos con seguimiento, bonificaciones y soporte
- Analizar precios, especialmente en clientes con cargos mensuales muy elevados.
- Investigar qué es lo que hace que la factura eléctrónica se relacione con la cancelación de servicios, ya que es el medio más barato y ecológico para hacer llegar una factura y no se puede eliminar de plano, quizás se deba a falta de claridad en estas facturas.

# 🛠️ Herramientas y bibliotecas

Python

- pandas
- numpy
- matplotlib
- seaborn
- plotly.express
- plotly.graph_objects
- plotly.subplots make_subplots
- sklearn



# 🚀 Cómo ejecutar el código

Clonar el repositorio y la base de datos.

Asegurarse de tener instaladas las bibliotecas mencionadas.

Ejecutar las celdas secuencialmente para replicar el análisis.



## ✉️ Autora

Alejandra Paulina Rothermel

