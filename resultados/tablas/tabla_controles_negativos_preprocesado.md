**Controles negativos y sensibilidad del preprocesado del modelo desplegado (probabilidades calibradas con T y umbral τ, sin reentrenar)**

| Modelo | Condición | Conjunto | N | N con etiqueta de dominio | Exactitud | Macro-F1 | Concordancia con la referencia (%) | Δp máx. | Δp media | Concluyentes con τ calibrado (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0 desplegado | Referencia (canalización elegida) | Test interno | 631 | 631 | 0.9952 | 0.9958 | — | — | — | 98.2567 |
| efficientnet_b0 desplegado | Solo fondo (hoja borrada) | Test interno | 631 | 631 | 0.7322 | 0.7136 | 73.0586 | 0.9878 | 0.1555 | 42.1553 |
| efficientnet_b0 desplegado | Canvas de la PWA (JPEG 0,88) | Test interno | 631 | 631 | 0.9937 | 0.9930 | 99.8415 | 0.3419 | 0.0012 | 98.5737 |
| efficientnet_b0 desplegado | Redimensión anisótropa directa | Test interno | 631 | 631 | 0.9952 | 0.9958 | 100.0000 | 0.0005 | 0.0000 | 98.2567 |
| efficientnet_b0 desplegado | Referencia (canalización elegida) | Campo (exactitud sobre las imágenes de dominio) | 69 | 24 | 0.2917 | 0.1997 | — | — | — | 69.5652 |
| efficientnet_b0 desplegado | Solo fondo (hoja borrada) | Campo (exactitud sobre las imágenes de dominio) | 69 | 24 | 0.3750 | 0.2333 | 79.7101 | 0.8845 | 0.1040 | 49.2754 |
| efficientnet_b0 desplegado | Canvas de la PWA (JPEG 0,88) | Campo (exactitud sobre las imágenes de dominio) | 69 | 24 | 0.2917 | 0.1997 | 100.0000 | 0.0505 | 0.0032 | 69.5652 |
| efficientnet_b0 desplegado | Redimensión anisótropa directa | Campo (exactitud sobre las imágenes de dominio) | 69 | 24 | 0.2917 | 0.1997 | 100.0000 | 0.0027 | 0.0001 | 69.5652 |
| Sonda logística (histogramas y GLCM) | Solo fondo (hoja borrada) | Test interno | 631 | 631 | 0.9303 | 0.9162 | — | — | — | 81.6165 |
| Sonda logística (histogramas y GLCM) | Solo hoja con fondo neutro | Test interno | 631 | 631 | 0.9223 | 0.9084 | — | — | — | 71.3154 |
| Predictor constante («sana») | Sin imagen | Test interno | 631 | 631 | 0.4406 | 0.1529 | — | — | — | 100.0000 |
