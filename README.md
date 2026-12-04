# CDMX: Destino en dos voces

## 1. Descripción

Proyecto académico de análisis de datos textuales que compara la imagen turística proyectada por SECTUR (DMO) con la imagen percibida por los usuarios mediante contenido generado en plataformas digitales (UGC).

Fuentes consideradas:
- SECTUR
- TripAdvisor
- Instagram
- Reddit

El proyecto integra procesamiento de lenguaje natural, análisis de sentimientos, detección de valores atípicos, modelado de temas, análisis semántico y visualizaciones interactivas.

## 2. Requisitos

- Python 3.13.
- pip.
- Conexión a internet para la descarga inicial de los modelos.

## 3. Instalación

Clonar el repositorio:

```bash
git clone https://github.com/USUARIO/CDMX-Destino-en-dos-voces.git
cd CDMX-Destino-en-dos-voces
pip install -r requirements.txt  ```

## 4. Formato del archivo CSV

El archivo de entrada debe contener, como mínimo, dos columnas:

| Columna | Descripción |
|---|---|
| comentario | Texto que será analizado |
| fuente | Procedencia del comentario |

Ejemplo:

```csv
comentario,fuente
"La ciudad tiene una gran oferta cultural",TripAdvisor
"Los museos son excelentes",Instagram
"Conoce los atractivos de la ciudad",SECTUR ```


## 5. Ejecución del programa

El archivo principal para ejecutar el proyecto es `ejecutar_proyecto.py`.

Ejemplo de ejecución:

```bash
python ejecutar_proyecto.py --csv "ejemplo_corpus.csv" --col-texto "comentario" --col-fuente "fuente" --dmo "SECTUR" --idioma es --titulo "CDMX: Destino en dos voces" --paleta viridis
```

### Parámetros obligatorios

| Parámetro | Función |
|---|---|
| --csv | Ruta del archivo CSV |
| --col-texto | Columna que contiene los comentarios |
| --col-fuente | Columna que identifica la fuente |
| --dmo | Fuente que representa a la DMO |
| --idioma | Idioma: es, en o fr |
| --titulo | Título del reporte |
| --paleta | viridis, cividis, plasma o inferno |


### Parámetros opcionales

| Parámetro | Función |
|---|---|
| `--salida` | Ruta de salida del dashboard |
| `--modelo-sentimiento` | Modelo utilizado para analizar sentimientos |
| `--modelo-semantico` | Modelo utilizado para el análisis semántico |
| `--contaminacion` | Proporción estimada de valores atípicos |
| `--topicos` | Número de temas a identificar |
| `--max-puntos` | Máximo de puntos en la visualización |
| `--reutilizar-procesado` | Reutiliza un corpus previamente procesado |
| `--carpeta-resultados` | Directorio donde se guardan los resultados |

Para consultar todos los parámetros disponibles:

```bash
python ejecutar_proyecto.py --help
```

## 6. Modelos utilizados

El proyecto utiliza modelos de lenguaje para realizar el análisis de sentimientos y la representación semántica de los comentarios.

**Modelo de sentimientos:**
`cardiffnlp/twitter-xlm-roberta-base-sentiment`

**Modelo semántico:**
`paraphrase-multilingual-MiniLM-L12-v2`

La primera ejecución puede requerir conexión a internet para descargar los modelos. Para trabajar sin conexión, estos deben estar previamente descargados y disponibles en el equipo.

## 7. Resultados

El sistema genera un dashboard HTML interactivo y archivos CSV complementarios.

Los resultados contemplan:

- Distribución de sentimientos por fuente.
- Detección de valores atípicos.
- Análisis de unigramas, bigramas y trigramas de los valores atípicos.
- Modelado de temas positivos y negativos.
- Comparación entre imagen proyectada y percepción de usuarios.
- Análisis de similitud semántica.
- Exploración del concepto precio, valor y costo.

## 8. Consideraciones

- Los resultados dependen de la calidad, idioma y cantidad de registros del conjunto de datos.
- La similitud semántica representa proximidad entre textos; no equivale a un porcentaje de acuerdo ni a una medida de sentimiento.
- Cuando existen pocos registros para el modelado de temas, el sistema puede utilizar un análisis alternativo basado en frecuencias de palabras.

## 9. Autores

Proyecto académico: **CDMX: Destino en dos voces**.

---

## Autor y contacto

Alberto Delgado Zavala**  
Correo electrónico: albertozavala1029@gmail.com

*Proyecto:** CDMX: Destino en dos voces  
*Universidad:** Universidad de Guanajuato
