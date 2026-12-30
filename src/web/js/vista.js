/* Representación de resultados: insignia, barras, avisos, visor Grad-CAM y ficha técnica.
   Todo el texto procedente del servidor se inserta con textContent, nunca como HTML. */

const LOCALE = "es-ES";
const COLOR_CLASE = {
  sana: "#009e73",
  mildiu: "#0072b2",
  oidio: "#cc79a7",
  yesca: "#d55e00",
};
const COLOR_RESPALDO = "#56b4e9";
const ETIQUETA_ABSTENCION = "No concluyente";
const REFERENCIA_UI = {
  ngld: "Dharrao, M., Dharrao, D., Sonawane, R. y Zade, N. (2025)",
};
const FORMATO_FECHA = new Intl.DateTimeFormat(LOCALE, { dateStyle: "short", timeStyle: "short" });

const formatoPorcentaje = new Intl.NumberFormat(LOCALE, {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const formatoDecimal = (digitos) =>
  new Intl.NumberFormat(LOCALE, { minimumFractionDigits: digitos, maximumFractionDigits: digitos });

export const porcentaje = (valor) => formatoPorcentaje.format(valor);
export const decimal = (valor, digitos = 4) => formatoDecimal(digitos).format(valor);
const milisegundos = (valor) => `${Math.round(valor).toLocaleString(LOCALE)} ms`;

function crear(etiqueta, clase, texto) {
  const nodo = document.createElement(etiqueta);
  if (clase) nodo.className = clase;
  if (texto !== undefined) nodo.textContent = texto;
  return nodo;
}

export function mostrarEstado(elemento, texto, tipo = "info") {
  elemento.hidden = !texto;
  elemento.textContent = texto ?? "";
  elemento.dataset.tipo = tipo;
}

function pintarInsignia(datos) {
  const insignia = document.getElementById("insignia");
  const concluyente = datos.es_concluyente;
  insignia.dataset.tipo = concluyente ? "concluyente" : "abstencion";
  document.getElementById("insignia-texto").textContent = concluyente
    ? datos.diagnostico
    : ETIQUETA_ABSTENCION;
  const confianza = porcentaje(datos.confianza);
  const motivo = datos.motivo_abstencion ? `Motivo: ${datos.motivo_abstencion}. ` : "";
  document.getElementById("insignia-detalle").textContent = concluyente
    ? `Confianza calibrada: ${confianza}`
    : `${motivo}Clase candidata: ${datos.etiqueta_candidata} (${confianza}).`;
}

function pintarBarras(datos) {
  const lista = document.getElementById("barras");
  lista.replaceChildren();
  for (const item of datos.probabilidades) {
    const fila = crear("li", "barra");
    if (item.clase === datos.clase_candidata) fila.classList.add("barra--candidata");
    const cabecera = crear("div", "barra__cabecera");
    cabecera.append(crear("span", "barra__nombre", item.etiqueta), crear("span", "barra__valor", porcentaje(item.probabilidad)));
    const pista = crear("div", "barra__pista");
    pista.setAttribute("role", "img");
    pista.setAttribute("aria-label", `${item.etiqueta}: ${porcentaje(item.probabilidad)}`);
    const relleno = crear("div", "barra__relleno");
    relleno.style.backgroundColor = COLOR_CLASE[item.clase] ?? COLOR_RESPALDO;
    const umbral = crear("div", "barra__umbral");
    umbral.style.left = `${datos.umbral_rechazo * 100}%`;
    pista.append(relleno, umbral);
    fila.append(cabecera, pista);
    lista.append(fila);
    requestAnimationFrame(() => {
      relleno.style.width = `${item.probabilidad * 100}%`;
    });
  }
  document.getElementById("leyenda-umbral").textContent =
    `Umbral de rechazo τ = ${porcentaje(datos.umbral_rechazo)}: por debajo, el resultado es «${ETIQUETA_ABSTENCION}».`;
}

function pintarAvisos(avisos) {
  const contenedor = document.getElementById("avisos");
  contenedor.replaceChildren();
  for (const texto of avisos) {
    const aviso = crear("p", "aviso", texto);
    if (/yesca/i.test(texto) && /madera/i.test(texto)) aviso.classList.add("aviso--yesca");
    contenedor.append(aviso);
  }
}

function pintarVisor(xai) {
  const visor = document.getElementById("visor-xai");
  visor.hidden = !xai;
  if (!xai) return;
  document.getElementById("img-original").src = xai.imagen_original;
  document.getElementById("img-mapa").src = xai.imagen_superpuesta;
  establecerModo("superpuesto");
}

const PIE_ORIGINAL = {
  superpuesto: "Original 224×224 con el mapa Grad-CAM 7×7 superpuesto",
  lado: "Original 224×224",
  original: "Original 224×224",
  mapa: "Mapa Grad-CAM 7×7",
};

export function establecerModo(modo) {
  document.getElementById("visor").dataset.modo = modo;
  document.getElementById("pie-original").textContent = PIE_ORIGINAL[modo];
  for (const boton of document.querySelectorAll(".modo")) {
    boton.setAttribute("aria-pressed", String(boton.dataset.modo === modo));
  }
  document.getElementById("opacidad").disabled = modo !== "superpuesto";
}

export function establecerOpacidad(porcentajeValor) {
  document.getElementById("visor").style.setProperty("--opacidad", String(porcentajeValor / 100));
  document.getElementById("opacidad-valor").textContent = `${porcentajeValor} %`;
}

function pintarLatencias(datos, idaVueltaMs) {
  const { inferencia, xai, total } = datos.latencia_ms;
  const partes = [`Servidor: ${milisegundos(total)} (inferencia ${milisegundos(inferencia)}`];
  partes[0] += xai > 0 ? `, Grad-CAM ${milisegundos(xai)})` : ")";
  partes.push(`Ida y vuelta total: ${milisegundos(idaVueltaMs)}`);
  document.getElementById("latencias").textContent = partes.join(" · ");
}

export function mostrarResultado(datos, idaVueltaMs) {
  pintarInsignia(datos);
  pintarBarras(datos);
  pintarAvisos(datos.avisos);
  pintarVisor(datos.xai);
  pintarLatencias(datos, idaVueltaMs);
  const seccion = document.getElementById("resultado");
  seccion.hidden = false;
  seccion.scrollIntoView({ behavior: "smooth", block: "start" });
}

function tabla(filas) {
  const tablaDom = crear("table");
  const cuerpo = crear("tbody");
  for (const [clave, valor] of filas) {
    const fila = crear("tr");
    fila.append(crear("th", "", clave), crear("td", "", valor));
    cuerpo.append(fila);
  }
  tablaDom.append(cuerpo);
  return tablaDom;
}

function referenciaVisible(fuente) {
  const autores = REFERENCIA_UI[fuente.source];
  return autores ? `${autores}, Niphad Grape Leaf Disease Dataset` : fuente.reference;
}

export function pintarFicha(modelo) {
  const contenedor = document.getElementById("ficha-contenido");
  const metricas = modelo.metricas_test;
  const ood = modelo.benchmark_ood_agregado;
  const eficiencia = modelo.eficiencia;
  const nombres = modelo.clases.join(", ");
  contenedor.replaceChildren(
    crear("h4", "", "Modelo y calibración"),
    tabla([
      ["Arquitectura", modelo.arquitectura],
      ["Clases", nombres],
      ["Entrada", `${modelo.tamano_entrada}×${modelo.tamano_entrada} px`],
      ["Temperatura T", decimal(modelo.temperatura)],
      ["Umbral de rechazo τ", decimal(modelo.umbral_rechazo)],
    ]),
    crear("h4", "", "Rendimiento en test interno"),
    tabla([
      ["Exactitud", porcentaje(metricas.accuracy)],
      ["Exactitud equilibrada", porcentaje(metricas.balanced_accuracy)],
      ["F1 macro", decimal(metricas.macro_f1, 3)],
      ["ECE sin calibrar", decimal(metricas.ece_uncalibrated)],
      ["ECE calibrado", decimal(metricas.ece_calibrated)],
    ]),
    crear("h4", "", "Detección de imágenes fuera de dominio (NGLD, intradominio)"),
    tabla([
      ["AUROC OOD", decimal(ood.auroc_ood, 3)],
      ["FPR al 95 % de TPR", porcentaje(ood.fpr_at_95_tpr)],
      ["Tasa de rechazo solo con τ", porcentaje(ood.rejection_rate_at_tau)],
      ...(ood.rejection_rate_dual_gate === undefined
        ? []
        : [["Tasa de rechazo con la puerta dual", porcentaje(ood.rejection_rate_dual_gate)]]),
      ["Imágenes OOD evaluadas", String(ood.ood_images)],
    ]),
    crear("h4", "", "Puerta de seguridad y preprocesado"),
    tabla([
      ["Puerta latente (energía, Mahalanobis, lámina foliar)", modelo.puerta_seguridad.activa ? "Activa" : "No incluida"],
      ["Igualación de la resolución a 256 px", modelo.preprocesado.equalize_resolution ? "Sí" : "No"],
      ["Neutralización del fondo no foliar", modelo.preprocesado.suppress_background ? "Sí" : "No"],
    ]),
    crear("h4", "", "Eficiencia"),
    tabla([
      ["Parámetros", Number(eficiencia.parameters).toLocaleString("es-ES")],
      ["Tamaño en disco", `${decimal(eficiencia.size_mb, 1)} MB`],
      ["Latencia en CPU (mediana)", `${decimal(eficiencia.latency_ms.cpu_p50, 1)} ms`],
    ]),
    crear("h4", "", "Datos de entrenamiento (CC BY 4.0, Mendeley Data)"),
    ...modelo.datos_entrenamiento.map((fuente) =>
      crear("p", "", `${referenciaVisible(fuente)}. DOI ${fuente.doi}. Licencia ${fuente.license}.`),
    ),
    crear("h4", "", "Advertencia agronómica"),
    crear("p", "aviso aviso--yesca", modelo.aviso_agronomico),
  );
}

export function marcarFichaNoDisponible(mensaje) {
  document.getElementById("ficha-contenido").replaceChildren(crear("p", "", mensaje));
}

function nombreCaptura(captura) {
  const fecha = FORMATO_FECHA.format(new Date(captura.creada));
  return captura.nota ? `${fecha} · ${captura.nota}` : fecha;
}

/** Muestra las capturas guardadas sin conexión y habilita las acciones de la cola. */
export function pintarCola(capturas, enLinea) {
  const tarjeta = document.getElementById("cola");
  const lista = document.getElementById("cola-lista");
  tarjeta.hidden = capturas.length === 0;
  lista.replaceChildren(
    ...capturas.map((captura) => crear("li", "cola__elemento", nombreCaptura(captura))),
  );
  document.getElementById("cola-resumen").textContent =
    `${capturas.length} ${capturas.length === 1 ? "captura pendiente" : "capturas pendientes"} de diagnóstico`;
  document.getElementById("cola-conexion").textContent = enLinea
    ? "Hay conexión: puede enviarlas ahora."
    : "Sin conexión: se enviarán automáticamente al recuperar la señal.";
}

/** Lista los resultados de la cola con un botón para ver el detalle de cada uno. */
export function pintarResultadosCola(resultados, verResultado) {
  const contenedor = document.getElementById("cola-resultados");
  contenedor.hidden = resultados.length === 0;
  document.getElementById("cola-resultados-lista").replaceChildren(
    ...resultados.map(({ captura, datos, idaVueltaMs, error }) => {
      const fila = crear("li", "cola__elemento");
      const texto = datos
        ? `${nombreCaptura(captura)}: ${datos.es_concluyente ? datos.diagnostico : ETIQUETA_ABSTENCION}`
        : `${nombreCaptura(captura)}: no se pudo diagnosticar. ${error}`;
      fila.append(crear("span", "", texto));
      if (datos) {
        const boton = crear("button", "modo", "Ver resultado");
        boton.type = "button";
        boton.addEventListener("click", () => verResultado(datos, idaVueltaMs));
        fila.append(boton);
      }
      return fila;
    }),
  );
}
