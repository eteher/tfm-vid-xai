**Fidelidad XAI (N = 100 imágenes): medias con IC95 bootstrap y contrastes de Wilcoxon pareados (Holm–Bonferroni)**

| Tipo | Elemento | Métrica | Imágenes | Media o diferencia media | IC95 inferior | IC95 superior | p Wilcoxon | p Wilcoxon (Holm) |
|---|---|---|---|---|---|---|---|---|
| Método | Grad-CAM 7×7 | AUC Deletion | 100 | 0.7328 | 0.6923 | 0.7726 | — | — |
| Método | Grad-CAM 14×14 | AUC Deletion | 100 | 0.7054 | 0.6625 | 0.7469 | — | — |
| Método | Grad-CAM++ 7×7 | AUC Deletion | 100 | 0.7762 | 0.7393 | 0.8125 | — | — |
| Comparación pareada (A − B) | Grad-CAM 7×7 frente a Grad-CAM 14×14 | AUC Deletion | 100 | 0.0275 | -0.0037 | 0.0592 | 0.1137 | 0.1137 |
| Comparación pareada (A − B) | Grad-CAM 7×7 frente a Grad-CAM++ 7×7 | AUC Deletion | 100 | -0.0433 | -0.0634 | -0.0252 | 0.0000 | 0.0000 |
| Comparación pareada (A − B) | Grad-CAM 14×14 frente a Grad-CAM++ 7×7 | AUC Deletion | 100 | -0.0708 | -0.1031 | -0.0404 | 0.0006 | 0.0011 |
| Método | Grad-CAM 7×7 | AUC Insertion | 100 | 0.9501 | 0.9362 | 0.9612 | — | — |
| Método | Grad-CAM 14×14 | AUC Insertion | 100 | 0.9316 | 0.9109 | 0.9475 | — | — |
| Método | Grad-CAM++ 7×7 | AUC Insertion | 100 | 0.9473 | 0.9326 | 0.9586 | — | — |
| Comparación pareada (A − B) | Grad-CAM 7×7 frente a Grad-CAM 14×14 | AUC Insertion | 100 | 0.0185 | 0.0057 | 0.0325 | 0.0043 | 0.0130 |
| Comparación pareada (A − B) | Grad-CAM 7×7 frente a Grad-CAM++ 7×7 | AUC Insertion | 100 | 0.0028 | -0.0047 | 0.0097 | 0.0469 | 0.0590 |
| Comparación pareada (A − B) | Grad-CAM 14×14 frente a Grad-CAM++ 7×7 | AUC Insertion | 100 | -0.0157 | -0.0297 | -0.0026 | 0.0295 | 0.0590 |
