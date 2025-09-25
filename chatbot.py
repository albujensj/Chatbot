from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Crear FastAPI
app = FastAPI(title="Chatbot Educativo de Inglés Básico")

# 2. Dataset (ejercicios de traducción simple)
data = pd.DataFrame([
    {
        "pregunta": "¿Cómo se dice 'rojo' en inglés?",
        "respuesta_estudiante": "reed",
        "respuesta_correcta": "red",
        "tipo_error": "Error ortográfico",
        "retroalimentacion": "Cuidado con la ortografía, 'reed' es 'caña'. Lo correcto es 'red'."
    },
    {
        "pregunta": "¿Cómo se dice 'gato' en inglés?",
        "respuesta_estudiante": "kat",
        "respuesta_correcta": "cat",
        "tipo_error": "Error de pronunciación escrita",
        "retroalimentacion": "Escribes como suena. La forma correcta es 'cat'."
    },
    {
        "pregunta": "¿Cómo se dice 'perro' en inglés?",
        "respuesta_estudiante": "dogg",
        "respuesta_correcta": "dog",
        "tipo_error": "Letra extra",
        "retroalimentacion": "Has puesto una letra de más. La respuesta correcta es 'dog'."
    },
    {
        "pregunta": "¿Cómo se dice 'gracias' en inglés?",
        "respuesta_estudiante": "tanks",
        "respuesta_correcta": "thanks",
        "tipo_error": "Confusión fonética",
        "retroalimentacion": "Cuidado, escribiste 'tanks' (tanques). Lo correcto es 'thanks'."
    },
    {
        "pregunta": "¿Cómo se dice 'adiós' en inglés?",
        "respuesta_estudiante": "good by",
        "respuesta_correcta": "goodbye",
        "tipo_error": "Separación incorrecta",
        "retroalimentacion": "La palabra se escribe junta: 'goodbye'."
    },
    {
        "pregunta": "¿Cómo se dice 'carro' en inglés?",
        "respuesta_estudiante": "kar",
        "respuesta_correcta": "car",
        "tipo_error": "Error de pronunciación escrita",
        "retroalimentacion": "La palabra se escribe : 'car'."
    }
])

# 3. Modelo
X = data["respuesta_estudiante"]
y = data["tipo_error"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

# 4. Esquema de entrada
class RespuestaEntrada(BaseModel):
    pregunta: str
    respuesta_estudiante: str

# 5. Ruta principal
@app.post("/clasificar/")
def clasificar_error(entrada: RespuestaEntrada):
    fila = data[data["pregunta"] == entrada.pregunta]
   
    if fila.empty:
        return {"error": "Pregunta no encontrada en el dataset."}

    respuesta_correcta = fila["respuesta_correcta"].iloc[0]
   
    if entrada.respuesta_estudiante.strip().lower() == respuesta_correcta.strip().lower():
        return {
            "tipo_error": "Ninguno",
            "retroalimentacion": "¡Excelente! Tu respuesta es correcta."
        }

    entrada_vec = vectorizer.transform([entrada.respuesta_estudiante])
    tipo_error = model.predict(entrada_vec)[0]
   
    retro = data[data["tipo_error"] == tipo_error]["retroalimentacion"].iloc[0]
   
    return {
        "tipo_error": tipo_error,
        "retroalimentacion": retro
    }
