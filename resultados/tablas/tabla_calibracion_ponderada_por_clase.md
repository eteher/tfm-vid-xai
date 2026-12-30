**Calibración por clase con T sin ponderar y con T ponderada (τ fijo = 0.9053, el exportado)**

| Variante de T | T | Partición | Clase | N verdaderas | N predichas | ECE (imágenes predichas como la clase) | Confianza media (predichas) | Cobertura selectiva (verdaderas) | Exactitud selectiva (verdaderas) |
|---|---|---|---|---|---|---|---|---|---|
| T exportada (NLL sin ponderar) | 1.7884 | Validación | sana | 280 | 278 | 0.0058 | 0.9950 | 0.9750 | 1.0000 |
| T exportada (NLL sin ponderar) | 1.7884 | Validación | mildiu | 143 | 144 | 0.0233 | 0.9831 | 0.9580 | 1.0000 |
| T exportada (NLL sin ponderar) | 1.7884 | Validación | oidio | 62 | 62 | 0.0122 | 0.9878 | 0.9677 | 1.0000 |
| T exportada (NLL sin ponderar) | 1.7884 | Validación | yesca | 134 | 135 | 0.0057 | 0.9938 | 0.9925 | 1.0000 |
| T exportada (NLL sin ponderar) | 1.7884 | Test interno | sana | 278 | 276 | 0.0073 | 0.9927 | 0.9784 | 0.9926 |
| T exportada (NLL sin ponderar) | 1.7884 | Test interno | mildiu | 157 | 158 | 0.0168 | 0.9905 | 0.9745 | 0.9935 |
| T exportada (NLL sin ponderar) | 1.7884 | Test interno | oidio | 64 | 64 | 0.0103 | 0.9897 | 0.9844 | 1.0000 |
| T exportada (NLL sin ponderar) | 1.7884 | Test interno | yesca | 132 | 133 | 0.0078 | 0.9987 | 1.0000 | 1.0000 |
| T ponderada por frecuencia inversa | 1.6933 | Validación | sana | 280 | 278 | 0.0043 | 0.9954 | 0.9750 | 1.0000 |
| T ponderada por frecuencia inversa | 1.6933 | Validación | mildiu | 143 | 144 | 0.0227 | 0.9845 | 0.9720 | 1.0000 |
| T ponderada por frecuencia inversa | 1.6933 | Validación | oidio | 62 | 62 | 0.0111 | 0.9889 | 0.9839 | 1.0000 |
| T ponderada por frecuencia inversa | 1.6933 | Validación | yesca | 134 | 135 | 0.0055 | 0.9942 | 0.9925 | 1.0000 |
| T ponderada por frecuencia inversa | 1.6933 | Test interno | sana | 278 | 276 | 0.0066 | 0.9934 | 0.9784 | 0.9926 |
| T ponderada por frecuencia inversa | 1.6933 | Test interno | mildiu | 157 | 158 | 0.0170 | 0.9915 | 0.9745 | 0.9935 |
| T ponderada por frecuencia inversa | 1.6933 | Test interno | oidio | 64 | 64 | 0.0092 | 0.9908 | 0.9844 | 1.0000 |
| T ponderada por frecuencia inversa | 1.6933 | Test interno | yesca | 132 | 133 | 0.0065 | 0.9990 | 1.0000 | 1.0000 |
