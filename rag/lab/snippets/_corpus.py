"""Corpus SINTÉTICO de la serie «Embeddings y RAG» (compartido por ep01–ep10). Dueño: agente de ep01–ep05.

Qué es: el manual interno, el catálogo y las preguntas frecuentes de Quillon Cycles, una empresa de bicicletas
INVENTADA. Nada de datos reales de personas ni de salud: no hay nombres de personas en ningún texto.

Idioma: castellano rioplatense neutro. El encoder de la serie es
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (multilingüe); el reranker,
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingüe). ep03 muestra que all-MiniLM-L6-v2, entrenado en inglés,
falla con este mismo tipo de texto.

Determinista: todo sale de random.Random(SEMILLA) y de listas fijas; no usa hash() ni sets para ordenar.
Si se importa dos veces en procesos distintos, DOCS y PREGUNTAS son idénticos (firma() lo verifica).

API (CONGELADA en cuanto otro episodio la use; no cambiar textos ni ids después):
  DOCS       lista de dict(id="d000", tipo, titulo, texto)
             tipo ∈ {"modelo", "error", "repuesto", "politica", "local", "manual"}
             "manual": 5 documentos de 7 párrafos (≈ 200–270 palabras). El encoder corta a los 128 tokens
             (max_seq_length del modelo), así que los cinco pasan el límite y la respuesta está en un párrafo tardío.
  PREGUNTAS  lista de dict(id="q000", texto, doc="dNNN", tipo, respuesta)
             tipo ∈ {"parafrasis", "codigo", "largo"}
               parafrasis: casi sin palabras en común con el documento (sinónimos): terreno de la búsqueda densa.
               codigo:     nombra un código o nombre exacto (QX-###, E-###, SP-####, «local Puerto»): terreno de BM25.
                           Los documentos hermanos (otros modelos, otros errores) son casi iguales: distractores difíciles.
               largo:      la respuesta está en un párrafo tardío de un documento "manual".
             respuesta: string corto que aparece TEXTUAL en el documento correcto (para medir al generador).
             Cada pregunta tiene UN solo documento que la responde (doc).
  texto_doc(d)   título + texto, lo que se embebe y se indexa.
  POR_ID         dict id → doc.
  firma()        sha256 corto de DOCS + PREGUNTAS (para invalidar caches).
"""
import hashlib
import json
import random

SEMILLA = 7
EMPRESA = "Quillon Cycles"

# ---------------------------------------------------------------- modelos (catálogo con códigos)
_NOMBRES = ["Hornero", "Calandria", "Benteveo", "Zorzal", "Tordo", "Chingolo", "Cardenal", "Jilguero",
            "Golondrina", "Carancho", "Chimango", "Lechuza", "Biguá", "Garza", "Cigüeña", "Flamenco",
            "Pingüino", "Albatros", "Halcón", "Cóndor", "Ñandú", "Martineta", "Perdiz", "Paloma",
            "Torcaza", "Cotorra", "Loro", "Tucán", "Picaflor", "Carpintero", "Gaviota", "Petrel",
            "Cormorán", "Macá", "Pato", "Cisne", "Chajá", "Junco", "Urraca", "Mirlo"]
_TIPOS = [("urbana", "moverse por calles asfaltadas"), ("de montaña", "senderos de tierra y bajadas con piedras"),
          ("de ruta", "salidas largas sobre asfalto a buena velocidad"), ("plegable", "combinar tren y trayectos cortos"),
          ("eléctrica urbana", "ir al trabajo con pedaleo asistido"), ("infantil", "chicos que están aprendiendo a andar"),
          ("de gravel", "caminos de ripio y senderos livianos"), ("de carga", "llevar bultos o una silla para chicos")]
_CUADROS = ["aluminio", "acero", "fibra de carbono", "acero cromoly"]
_RUEDAS = ["rodado 20", "rodado 24", "rodado 26", "rodado 27,5", "rodado 28", "rodado 29"]
_CAMBIOS = ["una sola velocidad", "maza interna de 3 velocidades", "7 velocidades", "8 velocidades", "9 velocidades",
            "10 velocidades", "11 velocidades", "12 velocidades"]
_FRENOS = ["frenos de llanta", "frenos de disco mecánicos", "frenos de disco hidráulicos", "freno contrapedal"]
_COLORES = ["negro mate", "verde bosque", "arena", "azul petróleo", "rojo ladrillo", "blanco", "grafito", "naranja"]


def _modelos(rng):
    docs, codigos = [], rng.sample(range(100, 999), len(_NOMBRES))
    for i, nombre in enumerate(_NOMBRES):
        tipo, uso = _TIPOS[i % len(_TIPOS)]
        peso = round(rng.uniform(8.5, 26.0), 1)
        m = dict(codigo=f"QX-{codigos[i]}", nombre=nombre, tipo=tipo, uso=uso,
                 cuadro=rng.choice(_CUADROS), rueda=rng.choice(_RUEDAS), cambios=rng.choice(_CAMBIOS),
                 frenos=rng.choice(_FRENOS), peso=str(peso).replace(".", ","),
                 precio=rng.randrange(380, 4200, 10), carga=rng.choice([100, 110, 120, 130, 150, 180]),
                 colores=rng.sample(_COLORES, 2))
        frases = [f"La {m['codigo']} {nombre} es una bicicleta {tipo} pensada para {uso}.",
                  f"Tiene cuadro de {m['cuadro']}, {m['rueda']}, transmisión de {m['cambios']} y {m['frenos']}.",
                  f"Pesa {m['peso']} kg y soporta una carga máxima de {m['carga']} kg, ciclista incluido.",
                  f"El precio de lista es de {m['precio']} dólares.",
                  f"Colores disponibles: {m['colores'][0]} y {m['colores'][1]}."]
        cola = frases[1:]
        rng.shuffle(cola)
        docs.append(dict(tipo="modelo", titulo=f"Modelo {m['codigo']} {nombre}", texto=" ".join([frases[0]] + cola), _m=m))
    return docs


# ---------------------------------------------------------------- códigos de error del display de las bicis eléctricas
_COMPONENTES = ["sensor de torque", "sensor de velocidad", "controlador del motor", "paquete de batería", "display",
                "acelerador", "corte de freno", "puerto de carga", "sensor hall del motor", "sensor de temperatura",
                "sensor de cadencia", "circuito de la luz delantera", "puerto USB", "cable de comunicación",
                "circuito de la luz trasera", "botón de asistencia para caminar"]
_FALLAS = [("no envía ninguna señal", "Revisá que el conector esté bien encastrado y con los pines secos, y reiniciá la bici."),
           ("informa un voltaje fuera de rango", "Cargá la batería por completo; si el código vuelve, llevá la bici al taller."),
           ("se está recalentando", "Dejá de pedalear, esperá 30 minutos a que se enfríe y evitá subidas largas en asistencia alta."),
           ("detectó un cortocircuito", "Apagá la bici de inmediato y no la uses hasta que un técnico revise el cableado."),
           ("perdió la calibración", "Corré la rutina de calibración desde el menú de ajustes con la bici quieta.")]


def _errores(rng):
    docs, usados = [], set()
    pares = [(c, f) for c in _COMPONENTES for f in _FALLAS]
    rng.shuffle(pares)
    for comp, (falla, arreglo) in pares[:32]:
        while True:
            cod = f"E-{rng.randrange(100, 999)}"
            if cod not in usados:
                usados.add(cod)
                break
        docs.append(dict(tipo="error", titulo=f"Error del display {cod}",
                         texto=f"Cuando el display muestra el error {cod}, el {comp} {falla}. {arreglo} "
                               f"El error {cod} no afecta la garantía si se resuelve como se indica.",
                         _e=dict(codigo=cod, comp=comp, falla=falla)))
    return docs


# ---------------------------------------------------------------- repuestos con código
_PIEZAS = ["cadena de 11 velocidades", "cadena de 12 velocidades", "pastillas de freno de disco orgánicas",
           "pastillas de freno de disco sinterizadas", "zapatas de freno de llanta", "cámara rodado 29",
           "cámara rodado 27,5", "cámara rodado 28", "cámara rodado 20", "piñón 11-34", "piñón 10-51",
           "plato de 38 dientes", "caja pedalera", "rulemanes de dirección", "patita de cambio", "cable de cambio",
           "cable de freno", "puños", "asiento", "caño de asiento de 27,2 mm", "pedales planos", "pie de apoyo",
           "portaequipaje trasero", "juego de guardabarros", "luz delantera", "luz trasera", "cargador de batería de 4 A",
           "batería de repuesto de 500 Wh", "juego de rayos", "núcleo de válvula", "kit de bisagra plegable",
           "acople para silla de chico"]


def _repuestos(rng, modelos):
    docs, skus = [], rng.sample(range(1000, 9999), len(_PIEZAS))
    for i, pieza in enumerate(_PIEZAS):
        sku = f"SP-{skus[i]}"
        compat = rng.sample([m["_m"]["codigo"] for m in modelos], 3)
        precio = rng.randrange(4, 420)
        docs.append(dict(tipo="repuesto", titulo=f"Repuesto {sku}",
                         texto=f"El repuesto {sku} es: {pieza}. Es compatible con la {compat[0]}, la {compat[1]} y la {compat[2]}. "
                               f"Precio: {precio} dólares. El stock se repone cada dos semanas.",
                         _r=dict(sku=sku, pieza=pieza, compat=compat)))
    return docs


# ---------------------------------------------------------------- locales
_LOCALES = [("local Puerto", "de lunes a sábado de 9 a 19", "taller y alquiler"),
            ("local Barranca", "de lunes a viernes de 10 a 20", "solo taller"),
            ("local Molino", "de martes a domingo de 9 a 18", "alquiler y pruebas de manejo"),
            ("local Ribera", "de lunes a sábado de 8 a 17", "bicis infantiles y ajuste a medida"),
            ("local Estación", "todos los días de 7 a 21", "bicis plegables y arreglos rápidos"),
            ("local Faro", "de miércoles a domingo de 11 a 19", "bicis de carga y eléctricas"),
            ("local Mercado", "de lunes a sábado de 9 a 13", "solo punto de retiro"),
            ("local Universidad", "de lunes a viernes de 8 a 18", "descuentos para estudiantes y arreglos")]


def _locales():
    return [dict(tipo="local", titulo=n[0].upper() + n[1:],
                 texto=f"El {n} abre {h}. Servicios del {n}: {s}. Los pedidos se pueden retirar ahí dos días después de la compra.",
                 _l=dict(horario=h, nombre=n))
            for n, h, s in _LOCALES]


# ---------------------------------------------------------------- políticas y preguntas frecuentes (escritas a mano)
# (título, texto, pregunta parafraseada con otras palabras, respuesta: texto literal del documento)
_POLITICAS = [
    ("Devoluciones", "Podés devolver cualquier producto sin uso dentro de los 30 días de la entrega. Reintegramos el importe completo al medio de pago original en un plazo de 10 días hábiles.",
     "¿Me puedo arrepentir después de comprar y recuperar la plata?", "30 días"),
    ("Garantía del cuadro", "Todos los cuadros tienen 5 años de garantía contra defectos de fabricación. Quedan excluidos los daños por choques, mal uso o competencias.",
     "¿Qué pasa si la estructura de mi bicicleta se rajó sola a los dos años?", "5 años"),
    ("Garantía de componentes", "Cambios, frenos, ruedas y demás componentes tienen 2 años de cobertura. Las piezas de desgaste, como cubiertas, cadenas y pastillas, no están cubiertas.",
     "¿Están protegidos los shifters y el sistema para detenerme si se rompen?", "2 años"),
    ("Garantía de la batería", "Las baterías de las bicis eléctricas tienen 2 años o 500 ciclos completos de carga, lo que ocurra primero, si la capacidad cae por debajo del 70 por ciento.",
     "Mi pila eléctrica dura mucho menos que antes, ¿eso lo cubren?", "500 ciclos"),
    ("Envíos nacionales", "Los pedidos dentro del país se entregan en 3 a 5 días hábiles por correo privado. Las cajas grandes pueden requerir que alguien firme en el domicilio.",
     "¿Cuánto tarda en llegar un paquete a mi casa en otra ciudad?", "3 a 5 días hábiles"),
    ("Envíos internacionales", "Enviamos al exterior a países seleccionados. Los aranceles de aduana y los impuestos de importación los paga el cliente al recibir.",
     "Si compro desde afuera, ¿quién se hace cargo de lo que cobran en la frontera?", "los paga el cliente"),
    ("Costo de envío", "El envío es gratis en compras de más de 150 dólares. Por debajo de ese monto se cobra una tarifa fija de 12 dólares.",
     "¿Mandarlo me sale algo o es sin cargo para compras chicas?", "12 dólares"),
    ("Seguimiento del pedido", "Apenas el correo retira la caja te mandamos por mail un enlace de seguimiento. El enlace se actualiza cada pocas horas.",
     "¿Dónde veo por dónde anda mi paquete ahora mismo?", "enlace de seguimiento"),
    ("Retiro en local", "Podés elegir retirar tu pedido sin costo en cualquiera de nuestros locales. Traé el número de pedido y un documento de identidad.",
     "¿Puedo ir a buscar mi compra en persona en vez de esperar al mensajero?", "número de pedido"),
    ("Medios de pago", "Aceptamos tarjetas de crédito y débito, transferencias bancarias y billeteras virtuales. El efectivo se acepta solo en los locales.",
     "¿De qué formas puedo abonar mi orden?", "billeteras virtuales"),
    ("Cuotas", "Las compras de más de 300 dólares se pueden pagar en 3, 6 o 12 cuotas mensuales sin interés con tarjetas seleccionadas.",
     "¿Puedo repartir el costo de una bici cara en varios meses?", "3, 6 o 12 cuotas"),
    ("Tarjetas de regalo", "Las tarjetas de regalo van de 20 a 500 dólares y valen por un año. No se pueden cambiar por efectivo.",
     "¿Puedo comprarle un vale de obsequio a un amigo, y tiene vencimiento?", "un año"),
    ("Igualamos precios", "Si un competidor vende el mismo artículo más barato dentro de los 14 días de tu compra, te devolvemos la diferencia.",
     "Encontré lo mismo a menor valor en otro negocio una semana después, ¿pueden hacer algo?", "la diferencia"),
    ("Plan canje", "Traé tu bici usada y recibí crédito en el local por hasta el 30 por ciento del valor de una nueva, según su estado.",
     "¿Puedo entregar mi bicicleta vieja como parte de pago de una nueva?", "30 por ciento"),
    ("Alquiler", "Las bicis se alquilan por día o por semana. Se retiene un depósito en la tarjeta que se libera cuando la bici vuelve sin daños.",
     "¿Es posible tomar prestada una bicicleta para unas vacaciones cortas?", "por día o por semana"),
    ("Pruebas de manejo", "Cualquier modelo en stock se puede probar hasta 30 minutos en la zona de pruebas del local. Prestamos casco.",
     "¿Puedo andar en una bici antes de decidirme?", "30 minutos"),
    ("Ajuste a medida", "Una sesión profesional de ajuste regula la altura del asiento, el alcance y la posición del manubrio según tu cuerpo. Dura alrededor de una hora.",
     "Me duelen las rodillas al pedalear, ¿alguien me puede adaptar la bicicleta a mis medidas?", "una hora"),
    ("Armado", "Las bicis enviadas en caja llegan armadas en un 90 por ciento. Solo hay que colocar el manubrio, los pedales y la rueda delantera.",
     "¿Cuánto trabajo da montar la bicicleta cuando llega?", "90 por ciento"),
    ("Primer service gratis", "El primer service dentro de los 60 días de la compra es gratis. Los cables se estiran en las primeras semanas y hay que ajustarlos.",
     "¿Tengo que pagar la revisión inicial después de comprar?", "60 días"),
    ("Plan de mantenimiento", "El plan anual de mantenimiento incluye dos services completos, ajustes menores ilimitados y 10 por ciento de descuento en repuestos.",
     "¿Hay una suscripción por año para tener mi bici siempre en condiciones?", "dos services completos"),
    ("Seguro contra robo", "El seguro opcional contra robo cubre el valor de reposición durante 3 años si la bici estaba atada con un candado aprobado.",
     "¿Y si alguien se lleva mi bicicleta de la vereda?", "candado aprobado"),
    ("Reposición por choque", "Si el cuadro se daña en un accidente, podés comprar uno de reemplazo con 40 por ciento de descuento durante los primeros 3 años.",
     "Me caí y doblé el marco, ¿hay alguna rebaja en uno nuevo?", "40 por ciento"),
    ("Datos de clientes", "Guardamos solo los datos necesarios para entregar pedidos y gestionar garantías. Nunca vendemos información de clientes a terceros.",
     "¿Comparten mi información personal con otras empresas?", "Nunca vendemos"),
    ("Baja de cuenta", "Podés pedir que borremos tu cuenta en cualquier momento desde la página de perfil. Los registros que exige la ley impositiva se conservan por el plazo legal.",
     "¿Cómo cierro mi usuario y elimino mis datos?", "página de perfil"),
    ("Newsletter", "Para dejar de recibir correos promocionales, hacé clic en desuscribirse al pie de cualquier mensaje. Tiene efecto dentro de las 48 horas.",
     "Me llegan demasiados mensajes de marketing, ¿cómo hago que paren?", "desuscribirse"),
    ("Puntos de fidelidad", "Cada dólar gastado suma un punto. Con 500 puntos obtenés un vale de 25 dólares. Los puntos vencen a los 2 años.",
     "¿Gano recompensas por comprar seguido?", "un punto"),
    ("Descuento para estudiantes", "Quienes presenten una credencial universitaria vigente tienen 10 por ciento de descuento en bicis y 15 por ciento en mano de obra del taller.",
     "¿Hay un precio más barato para gente que todavía cursa en la facultad?", "10 por ciento"),
    ("Flotas corporativas", "Las empresas que compran cinco bicis o más acceden a precios por volumen, un contacto dedicado y visitas de mantenimiento en sus oficinas.",
     "Mi empleador quiere comprar bicicletas para todo el equipo, ¿hay algún trato?", "precios por volumen"),
    ("Cambio de talle infantil", "Las bicis infantiles se pueden cambiar por el talle siguiente dentro de los 2 años, pagando solo el 50 por ciento de la diferencia de precio.",
     "Los chicos crecieron y la bicicleta ya les queda chica, ¿qué podemos hacer?", "50 por ciento"),
    ("Cascos", "El casco es obligatorio en alquileres y pruebas de manejo. Por higiene y seguridad, un casco usado no se puede devolver.",
     "¿Puedo reintegrar una protección que ya me puse para andar?", "no se puede devolver"),
    ("Guardado de la batería", "Guardá las baterías bajo techo, entre 10 y 25 grados, con alrededor de 60 por ciento de carga si no las vas a usar por semanas.",
     "¿Cómo conservo la pila eléctrica durante los meses fríos en que no salgo?", "60 por ciento de carga"),
    ("Reciclado de baterías", "Las baterías viejas se pueden dejar gratis en cualquier local para su reciclado. Nunca tires baterías de litio a la basura domiciliaria.",
     "¿Dónde llevo una pila eléctrica agotada para que no termine en el tacho?", "cualquier local"),
    ("Carga segura", "Cargá solo con el cargador original, sobre una superficie dura y lejos de objetos inflamables. No cargues justo después de pedalear con calor.",
     "¿Es peligroso enchufar la bici toda la noche arriba del sillón?", "cargador original"),
    ("Presión de las cubiertas", "Usá el rango de presión impreso en el flanco de la cubierta. Las de ruta suelen llevar de 80 a 100 psi y las de montaña de 25 a 35 psi.",
     "¿Cuánto aire le pongo a las ruedas?", "de 80 a 100 psi"),
    ("Lubricación de la cadena", "Lubricá la cadena cada 300 km o después de andar con lluvia. Sacá el excedente para que no junte tierra.",
     "¿Cada cuánto le pongo aceite a la pieza que mueve la rueda de atrás?", "cada 300 km"),
    ("Desgaste de pastillas", "Cambiá las pastillas de freno cuando queda menos de 1,5 mm de material o cuando escuchás metal rozando.",
     "Hace un ruido chirriante cuando paro, ¿qué tengo que reemplazar?", "1,5 mm"),
    ("Guardado de invierno", "Antes de guardar la bici para el invierno, limpiala, lubricá la cadena, inflá las cubiertas y dejala en un lugar seco.",
     "¿Qué hago con mi bicicleta en la temporada de frío en que no la uso?", "lugar seco"),
    ("Limpieza", "Lavá la bici con agua a baja presión y jabón suave. Los chorros de alta presión pueden meter agua en los rulemanes.",
     "¿Puedo usar una hidrolavadora para limpiar mi bicicleta?", "baja presión"),
    ("Transporte en auto", "Usá un portabicis de techo o de enganche apto para el peso de la bici. Las eléctricas tienen que viajar sin la batería puesta.",
     "¿Cómo llevo mi bicicleta en un viaje por la ruta en el coche?", "sin la batería puesta"),
    ("Viajes en avión", "Para volar, guardá la bici en una valija rígida, desinflá un poco las cubiertas y sacá los pedales. Las aerolíneas no aceptan baterías sueltas de más de 100 Wh.",
     "Quiero subir mi bicicleta a un vuelo, ¿cómo la preparo?", "valija rígida"),
    ("Ticket perdido", "Si perdiste el ticket, podemos encontrar la compra con la tarjeta que usaste o con el mail del pedido.",
     "No encuentro el comprobante de lo que compré, ¿igual puedo reclamar la garantía?", "el mail del pedido"),
    ("Daños en la entrega", "Si la caja llega dañada, sacale fotos antes de abrirla y avisanos dentro de las 48 horas para recibir un reemplazo gratis.",
     "El paquete vino aplastado por el mensajero, ¿qué hago?", "48 horas"),
    ("Cancelación de pedidos", "Los pedidos se pueden cancelar sin costo hasta que salen del depósito. Después de eso aplica la política de devoluciones.",
     "Me arrepentí de la orden y todavía no la despacharon, ¿la puedo frenar?", "salen del depósito"),
    ("Cambio de domicilio", "La dirección de entrega se puede cambiar hasta que el pedido se embala. Escribile a soporte con el número de pedido.",
     "Me mudé y el paquete va a mi casa anterior, ¿lo pueden corregir?", "se embala"),
    ("Pedidos sin stock", "Si un artículo no tiene stock podés reservarlo; lo cobramos recién cuando se despacha y te damos una fecha estimada.",
     "El modelo que quiero está agotado, ¿puedo esperarlo sin pagar ahora?", "fecha estimada"),
    ("Seguridad en el taller", "En el taller, el personal debe usar anteojos de seguridad al trabajar con aire comprimido o al cortar cables, y mantener el piso libre de aceite.",
     "¿Qué equipo de protección necesitan los mecánicos cuando usan un compresor?", "anteojos de seguridad"),
    ("Manejo de caja", "Al cierre, dos personas del personal cuentan la caja juntas y anotan el total en la planilla diaria antes de guardarlo en la caja fuerte.",
     "¿Cómo se controla la plata de la registradora al terminar el día?", "planilla diaria"),
    ("Escalamiento de reclamos", "Los reclamos que no se resuelven en 48 horas pasan al encargado del local; si siguen abiertos después de una semana, pasan a la oficina regional.",
     "¿Quién se ocupa de un problema de un cliente que sigue sin solución después de un par de días?", "encargado del local"),
    ("Cambios de turno", "El personal puede intercambiar turnos con un compañero si ambos están de acuerdo y el encargado lo aprueba con al menos 3 días de anticipación.",
     "Como empleado, ¿cómo le cambio mi horario de trabajo a un colega?", "3 días de anticipación"),
    ("Uniforme", "El personal recibe dos remeras y un delantal por año. En el taller es obligatorio usar calzado cerrado.",
     "¿Qué ropa les da la empresa a los trabajadores?", "dos remeras y un delantal"),
]

# ---------------------------------------------------------------- documentos largos (la respuesta está tarde)
# (título, párrafos, (pregunta, índice del párrafo que la responde, respuesta literal))
_MANUALES = [
    ("Manual de la bici eléctrica", [
        "Bienvenido a tu nueva bicicleta eléctrica. Este manual explica los controles, los niveles de asistencia y los cuidados básicos que necesita. Leelo completo antes de la primera salida y guardalo con los papeles de la compra.",
        "El control del manubrio tiene tres botones. El de arriba sube la asistencia, el de abajo la baja y el del medio prende o apaga el sistema. Mantené apretado el del medio dos segundos para encender las luces.",
        "Hay cinco niveles de asistencia. Eco da la mayor autonomía y es ideal para trayectos planos. Tour y Sport suman fuerza para las cuestas. Turbo usa el motor a pleno y vacía la batería rápido.",
        "La autonomía depende del peso de quien pedalea, del terreno, de la presión de las cubiertas y de la temperatura. En una mañana fría la batería entrega menos energía que en una tarde templada, así que en invierno esperá menos kilómetros.",
        "El motor deja de asistir a los 25 km/h, como exige la ley en la mayoría de los países. Podés ir más rápido, pero solo con tus piernas, y por encima de esa velocidad el motor no agrega resistencia.",
        "El modo de asistencia para caminar ayuda a empujar la bici por una rampa. Apretá el botón de abajo dos segundos y mantenelo: la bici avanza a paso de caminata, hasta 6 km/h.",
        "Las actualizaciones de software del motor se instalan solo en talleres autorizados. Una actualización suele tardar veinte minutos y no borra las estadísticas de tus salidas ni los ajustes guardados.",
    ], ("Si empujo la bicicleta en una subida a mano, ¿me puede ayudar el motor y a qué velocidad va?", 5, "hasta 6 km/h")),
    ("Manual de servicio del taller", [
        "Este manual describe cómo el taller recibe, repara y devuelve las bicis de los clientes. Cada bici recibe una orden con un número, el problema que describe el cliente y la fecha estimada.",
        "Al ingresar, el mecánico hace una inspección de doce puntos: cubiertas, ruedas, frenos, cambios, cadena, dirección, caja pedalera, cables, cuadro, luces, tornillos y, en las eléctricas, los conectores.",
        "Los presupuestos de más de 80 dólares necesitan la aprobación por escrito del cliente antes de empezar. Los trabajos más chicos se pueden hacer directamente y figuran en la factura final.",
        "Las piezas usadas que se reemplazan se guardan siete días en una bolsa con etiqueta, para que el cliente las pueda ver. Después se reciclan.",
        "Las ruedas se centran en el soporte hasta que el movimiento lateral quede por debajo de medio milímetro. La tensión de los rayos se controla con un tensiómetro, nunca solo por el sonido.",
        "Antes de devolver una bici, el mecánico la prueba al menos cinco minutos en la zona de pruebas para confirmar que frenos y cambios funcionan con carga.",
        "Las bicis que no se retiran dentro de los 90 días de terminada la reparación se consideran abandonadas; antes de eso se le avisa al cliente dos veces por mail.",
    ], ("¿Qué pasa con una bicicleta reparada que su dueño nunca vuelve a buscar?", 6, "se consideran abandonadas")),
    ("Guía de operaciones de envío", [
        "Esta guía explica cómo se mueven los pedidos desde el depósito hasta el cliente. Aplica a todas las bicis, repuestos y accesorios vendidos por internet.",
        "Los pedidos hechos antes de las 14 se embalan el mismo día. Los pedidos posteriores, o de fin de semana, se embalan el día hábil siguiente.",
        "Cada bici va en una caja de doble pared, con goma espuma en los caños del cuadro y un protector plástico en el cambio trasero. Los pedales viajan en una bolsita aparte dentro de la caja.",
        "Los repuestos y accesorios se agrupan en una sola caja siempre que se pueda, para usar menos cartón y reducir emisiones de transporte.",
        "El correo se elige según destino y peso. Las cajas de más de 30 kg viajan con el socio de cargas, que requiere coordinar un turno de entrega.",
        "Si una entrega falla tres veces, el paquete vuelve al depósito y el cliente puede elegir entre un nuevo intento o un reintegro menos el costo de envío.",
        "Las baterías de más de 100 Wh viajan solo por tierra, y la caja lleva la etiqueta de batería de litio que exigen las mercancías peligrosas.",
    ], ("¿Se puede mandar en avión una pila eléctrica grande, y cómo se marca su embalaje?", 6, "solo por tierra")),
    ("Manual del personal", [
        "Este manual explica las reglas básicas para todas las personas que trabajan en los locales, el depósito y el taller. Se actualiza una vez por año.",
        "Los horarios se publican con dos semanas de anticipación. Cada persona trabaja cinco días por semana y tiene dos días de franco seguidos.",
        "Quienes ingresan hacen una inducción de dos semanas que incluye capacitación en productos, seguridad en el taller y el sistema de ventas.",
        "Todo el personal tiene 30 por ciento de descuento en bicis y repuestos para uso propio, con un límite de una bici por año.",
        "Las vacaciones son de quince días hábiles en los primeros cinco años y de veinte días después. Se piden con al menos un mes de anticipación.",
        "Presupuesto de capacitación: cada persona puede gastar hasta 400 dólares por año en cursos de mecánica, ventas o idiomas, con aprobación del encargado.",
        "Quienes van a trabajar en bicicleta reciben un adicional mensual de 20 dólares para mantenimiento, que se paga con el sueldo.",
    ], ("¿Los empleados que van pedaleando al trabajo reciben algo de dinero para mantener su rodado?", 6, "20 dólares")),
    ("Guía de compra de bicis infantiles", [
        "Elegir la primera bici es sobre todo una cuestión de talle. Sentado en el asiento, el chico tiene que poder apoyar en el piso la parte delantera de los dos pies.",
        "Las bicis de equilibrio, sin pedales, se recomiendan desde los dos años aproximadamente. Enseñan a mantener el equilibrio antes de pedalear y facilitan el paso a una bici con pedales.",
        "El rodado depende del largo de la entrepierna más que de la edad. Medí la parte interna de la pierna, desde el piso hasta la entrepierna, sin zapatillas y contra una pared.",
        "Para manos chicas son clave las manijas de freno de alcance corto. El freno contrapedal, que frena al pedalear hacia atrás, es común en los talles más chicos.",
        "Las rueditas de apoyo demoran el aprendizaje del equilibrio, así que sugerimos usarlas poco tiempo o directamente no usarlas.",
        "El peso importa mucho: la bici debería pesar menos del 40 por ciento del peso del chico para que pueda manejarla y levantarla con facilidad.",
        "Nuestro programa de cambio de talle permite pasar al siguiente a medida que el chico crece, así la primera compra no se desperdicia.",
    ], ("¿Cuánto es lo máximo que debería pesar una bicicleta comparada con el pequeño ciclista?", 5, "40 por ciento")),
]


def _construir():
    rng = random.Random(SEMILLA)
    modelos = _modelos(rng)
    errores = _errores(rng)
    repuestos = _repuestos(rng, modelos)
    locales = _locales()
    politicas = [dict(tipo="politica", titulo=t, texto=x) for t, x, _, _ in _POLITICAS]
    manuales = [dict(tipo="manual", titulo=t, texto=" ".join(ps)) for t, ps, _ in _MANUALES]
    todos = modelos + errores + repuestos + locales + politicas + manuales
    orden = list(range(len(todos)))
    rng.shuffle(orden)                       # mezclado: el id no delata el tipo
    docs = []
    for nuevo, viejo in enumerate(orden):
        d = todos[viejo]
        d["id"] = f"d{nuevo:03d}"
        docs.append(d)

    preg = []
    for (t, x, q, r), d in zip(_POLITICAS, politicas):
        preg.append(dict(texto=q, doc=d["id"], tipo="parafrasis", respuesta=r))
    for (t, ps, (q, _par, r)), d in zip(_MANUALES, manuales):
        preg.append(dict(texto=q, doc=d["id"], tipo="largo", respuesta=r))
    plant_m = [("¿Cuánto pesa la {codigo}?", lambda m: f"{m['peso']} kg"),
               ("¿Cuál es el precio de la {codigo}?", lambda m: f"{m['precio']} dólares"),
               ("¿En qué colores viene la {codigo}?", lambda m: m["colores"][0]),
               ("¿Qué frenos usa la {codigo}?", lambda m: m["frenos"]),
               ("¿Cuál es la carga máxima de la {codigo}?", lambda m: f"{m['carga']} kg")]
    for i, d in enumerate(rng.sample(modelos, 16)):
        q, r = plant_m[i % len(plant_m)]
        preg.append(dict(texto=q.format(**d["_m"]), doc=d["id"], tipo="codigo", respuesta=r(d["_m"])))
    plant_e = ["El display me muestra {codigo}, ¿qué significa?", "¿Qué tengo que hacer con el error {codigo}?",
               "La pantalla dice {codigo}. ¿Es grave?"]
    for i, d in enumerate(rng.sample(errores, 16)):
        preg.append(dict(texto=plant_e[i % len(plant_e)].format(**d["_e"]), doc=d["id"], tipo="codigo", respuesta=d["_e"]["comp"]))
    for d in rng.sample(repuestos, 10):
        preg.append(dict(texto=f"¿Con qué bicis es compatible el repuesto {d['_r']['sku']}?", doc=d["id"], tipo="codigo",
                         respuesta=d["_r"]["compat"][0]))
    for d in rng.sample(locales, 4):
        preg.append(dict(texto=f"¿Qué horario tiene el {d['_l']['nombre']}?", doc=d["id"], tipo="codigo",
                         respuesta=d["_l"]["horario"]))
    rng.shuffle(preg)
    for i, p in enumerate(preg):
        p["id"] = f"q{i:03d}"
    limpios = [{k: d[k] for k in ("id", "tipo", "titulo", "texto")} for d in docs]
    return limpios, [{k: p[k] for k in ("id", "texto", "doc", "tipo", "respuesta")} for p in preg]


DOCS, PREGUNTAS = _construir()
POR_ID = {d["id"]: d for d in DOCS}


def texto_doc(d):
    """Lo que se embebe y se indexa: título + texto."""
    return f"{d['titulo']}. {d['texto']}"


def firma():
    return hashlib.sha256(json.dumps([DOCS, PREGUNTAS], ensure_ascii=False).encode()).hexdigest()[:12]


if __name__ == "__main__":
    from collections import Counter
    print(len(DOCS), "docs", Counter(d["tipo"] for d in DOCS))
    print(len(PREGUNTAS), "preguntas", Counter(p["tipo"] for p in PREGUNTAS))
    largos = [len(texto_doc(d).split()) for d in DOCS]
    print("palabras por doc: min", min(largos), "max", max(largos))
    malas = [p["id"] for p in PREGUNTAS if p["respuesta"] not in POR_ID[p["doc"]]["texto"]]
    print("respuestas que no están textuales en su doc:", malas)
    print("firma", firma())
