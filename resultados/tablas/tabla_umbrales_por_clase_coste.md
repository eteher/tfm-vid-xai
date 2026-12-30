**Umbrales por clase sensibles al coste frente al umbral global (selección solo con validación)**

| Política | Partición | τ sana | τ mildiu | τ oidio | τ yesca | Umbrales en el borde de la rejilla | Cobertura | Exactitud selectiva | Coste medio por imagen | Falsos negativos (enferma aceptada como sana) | Falsos negativos mildiu | Falsos negativos oidio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| τ global exportado (0.9053) | Validación | 0.9053 | 0.9053 | 0.9053 | 0.9053 | 0 | 0.9742 | 1.0000 | 0.0129 | 0.0000 | 0.0000 | 0.0000 |
| τ global exportado (0.9053) | Test interno | 0.9053 | 0.9053 | 0.9053 | 0.9053 | 0 | 0.9826 | 0.9952 | 0.0151 | 0.0000 | 0.0000 | 0.0000 |
| τ por clase, validación pura (sin prior) | Validación | 0.8900 | 0.6200 | 0.3000 | 0.4700 | 1 | 0.9838 | 1.0000 | 0.0081 | 0.0000 | 0.0000 | 0.0000 |
| τ por clase, validación pura (sin prior) | Test interno | 0.8900 | 0.6200 | 0.3000 | 0.4700 | 1 | 0.9889 | 0.9952 | 0.0119 | 0.0000 | 0.0000 | 0.0000 |
| τ por clase con prior de anomalía 0.05 (elegidos en validación) | Validación | 0.9900 | 0.8500 | 0.8900 | 0.9500 | 1 | 0.9742 | 1.0000 | 0.0129 | 0.0000 | 0.0000 | 0.0000 |
| τ por clase con prior de anomalía 0.05 (elegidos en validación) | Test interno | 0.9900 | 0.8500 | 0.8900 | 0.9500 | 1 | 0.9651 | 0.9967 | 0.0206 | 0.0000 | 0.0000 | 0.0000 |
