**Benchmark OOD por comparación: AUROC con IC95 por bootstrap de grupos y FPR@95TPR (la referencia entre dominios combina cambio de dominio y semántico y no es el resultado principal)**

| Comparación | Unidad | Puntuación | Positivos (n) | Negativos (n) | AUROC_OOD | IC95 AUROC inferior | IC95 AUROC superior | FPR@95TPR |
|---|---|---|---|---|---|---|---|---|
| OOD intradominio NGLD: Bacterial Leaf Spot frente al test interno de NGLD | imagen (grupo dHash) | Confianza calibrada (MSP) | 365 | 100 | 0.9368 | 0.9049 | 0.9632 | 0.2900 |
| OOD intradominio NGLD: Bacterial Leaf Spot frente al test interno de NGLD | imagen (grupo dHash) | Energía libre (−E) | 365 | 100 | 0.9293 | 0.8967 | 0.9554 | 0.3400 |
| OOD intradominio NGLD: Bacterial Leaf Spot frente al test interno de NGLD | imagen (grupo dHash) | Distancia de Mahalanobis (−d) | 365 | 100 | 0.4675 | 0.4035 | 0.5284 | 1.0000 |
| OOD intradominio de campo: especímenes OOD frente a hojas de dominio | espécimen físico | Confianza calibrada (MSP) | 20 | 32 | 0.4781 | 0.3031 | 0.6547 | 0.9688 |
| OOD intradominio de campo: especímenes OOD frente a hojas de dominio | espécimen físico | Energía libre (−E) | 20 | 32 | 0.5781 | 0.4141 | 0.7391 | 0.9688 |
| OOD intradominio de campo: especímenes OOD frente a hojas de dominio | espécimen físico | Distancia de Mahalanobis (−d) | 20 | 32 | 0.3484 | 0.2047 | 0.5016 | 1.0000 |
| OOD intradominio de campo: OOD foliar frente a hojas de dominio | espécimen físico | Confianza calibrada (MSP) | 20 | 11 | 0.2909 | 0.1227 | 0.5000 | 1.0000 |
| OOD intradominio de campo: OOD foliar frente a hojas de dominio | espécimen físico | Energía libre (−E) | 20 | 11 | 0.3773 | 0.1818 | 0.6000 | 1.0000 |
| OOD intradominio de campo: OOD foliar frente a hojas de dominio | espécimen físico | Distancia de Mahalanobis (−d) | 20 | 11 | 0.6273 | 0.4044 | 0.8318 | 1.0000 |
| OOD intradominio de campo: OOD no foliar frente a hojas de dominio | espécimen físico | Confianza calibrada (MSP) | 20 | 21 | 0.5762 | 0.3810 | 0.7548 | 0.9524 |
| OOD intradominio de campo: OOD no foliar frente a hojas de dominio | espécimen físico | Energía libre (−E) | 20 | 21 | 0.6833 | 0.5095 | 0.8381 | 0.9524 |
| OOD intradominio de campo: OOD no foliar frente a hojas de dominio | espécimen físico | Distancia de Mahalanobis (−d) | 20 | 21 | 0.2024 | 0.0762 | 0.3571 | 1.0000 |
| Referencia entre dominios: test interno frente a todos los OOD | imagen (grupo dHash o espécimen) | Confianza calibrada (MSP) | 631 | 145 | 0.9185 | 0.8873 | 0.9456 | 0.3862 |
| Referencia entre dominios: test interno frente a todos los OOD | imagen (grupo dHash o espécimen) | Energía libre (−E) | 631 | 145 | 0.8998 | 0.8652 | 0.9306 | 0.4276 |
| Referencia entre dominios: test interno frente a todos los OOD | imagen (grupo dHash o espécimen) | Distancia de Mahalanobis (−d) | 631 | 145 | 0.5052 | 0.4429 | 0.5675 | 0.9586 |
