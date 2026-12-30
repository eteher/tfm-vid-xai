/* Saneado de la imagen en el dispositivo: orienta, reduce y recodifica en un <canvas>.
   El JPEG resultante no conserva EXIF ni GPS, que nunca llegan a la red. */

export const LADO_MAXIMO_PX = 1024;
export const CALIDAD_JPEG = 0.88;
const TIPO_SALIDA = "image/jpeg";
const FONDO_RELLENO = "#ffffff";
const MENSAJE_ILEGIBLE = "No se pudo leer la imagen. Pruebe con una fotografía JPEG o PNG.";

/** Decodifica el fichero aplicando la orientación EXIF para que quede derecha. */
async function decodificar(fichero) {
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(fichero, { imageOrientation: "from-image" });
    } catch {
      /* Se prueba con un elemento <img>, que también respeta la orientación. */
    }
  }
  const url = URL.createObjectURL(fichero);
  try {
    const imagen = new Image();
    imagen.src = url;
    await imagen.decode();
    return imagen;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function dimensionesOrigen(origen) {
  return { ancho: origen.naturalWidth ?? origen.width, alto: origen.naturalHeight ?? origen.height };
}

function aBlob(lienzo) {
  return new Promise((resolver, rechazar) => {
    lienzo.toBlob(
      (blob) => (blob ? resolver(blob) : rechazar(new Error(MENSAJE_ILEGIBLE))),
      TIPO_SALIDA,
      CALIDAD_JPEG,
    );
  });
}

/** Devuelve un Blob JPEG sin metadatos cuyo lado mayor no supera LADO_MAXIMO_PX. */
export async function sanearImagen(fichero) {
  let origen;
  try {
    origen = await decodificar(fichero);
  } catch {
    throw new Error(MENSAJE_ILEGIBLE);
  }
  const { ancho, alto } = dimensionesOrigen(origen);
  if (!ancho || !alto) {
    throw new Error(MENSAJE_ILEGIBLE);
  }
  const escala = Math.min(1, LADO_MAXIMO_PX / Math.max(ancho, alto));
  const lienzo = document.createElement("canvas");
  lienzo.width = Math.max(1, Math.round(ancho * escala));
  lienzo.height = Math.max(1, Math.round(alto * escala));
  const contexto = lienzo.getContext("2d");
  contexto.fillStyle = FONDO_RELLENO;
  contexto.fillRect(0, 0, lienzo.width, lienzo.height);
  contexto.drawImage(origen, 0, 0, lienzo.width, lienzo.height);
  if (typeof origen.close === "function") {
    origen.close();
  }
  return aBlob(lienzo);
}
