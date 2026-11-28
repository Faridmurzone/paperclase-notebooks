"""Etiquetas puestas A MANO para ep10 (rag-b, 13/11/2026, corpus castellano firma 99fbdff38583), leyendo cada respuesta de
la condición «rerank» de lab/datos/ep09_respuestas.json contra su documento correcto. Es la revisión a mano con la que se
mide al evaluador automático (_respuestas.acierta). Las puso el agente que escribió ep06–ep10, no una persona del equipo.
  correcta   : responde lo que dice el documento (aunque con otras palabras)
  parcial    : dice algo cierto pero incompleto, o agrega un dato que el documento no dice
  equivocada : responde con otro documento, inventa o no contesta la pregunta
"""

# Las 16 que el evaluador rechazó teniendo el documento correcto en el contexto y sin decir «No sé».
RECHAZADAS = {
    "q045": "correcta",     # «se considera abandonada»: la clave pide el plural
    "q050": "correcta",     # «qué hago con el error»: da la acción correcta; la clave pide el componente
    "q057": "correcta",     # ídem
    "q089": "correcta",     # ídem
    "q100": "correcta",     # ídem
    "q099": "correcta",     # «el cliente se hace cargo»: la clave pide «los paga el cliente»
    "q035": "parcial",      # voltaje fuera de rango, sin decir de qué componente
    "q041": "parcial",      # dice que vence, no cuándo (un año)
    "q059": "parcial",      # «error de velocidad»: es el sensor de velocidad con voltaje fuera de rango
    "q076": "parcial",      # contesta solo el título: «Baja de cuenta»
    "q005": "equivocada",   # responde con la política de daños en la entrega
    "q031": "equivocada",   # dice que no hay información, con el dato (90 por ciento) delante
    "q052": "equivocada",   # divaga con una lista de preguntas
    "q068": "equivocada",   # «mediante las acciones mencionadas»: no dice nada
    "q072": "equivocada",   # responde con la lubricación de la cadena
    "q093": "equivocada",   # responde con el descuento por choque
}

# Revisión de las 31 que el evaluador aceptó: todas correctas salvo estas dos.
ACEPTADAS_DUDOSAS = {
    "q037": "parcial",      # agrega «en el cable trasero», que el documento no dice
    "q096": "parcial",      # nombra 1 de 3 modelos y sin el documento en el contexto: casualidad
}
