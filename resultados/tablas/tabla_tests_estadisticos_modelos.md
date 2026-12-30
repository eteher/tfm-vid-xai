**Contrastes entre arquitecturas: McNemar exacto (semilla canónica, Holm–Bonferroni) y Wilcoxon pareado entre semillas**

| Modelo A | Modelo B | Solo acierta A | Solo acierta B | p McNemar exacto | p McNemar (Holm) | Significativo (Holm, α = 0,05) | Dif. media Macro-F1 (A − B) | Δ Macro-F1 por semilla (A − B) | p Wilcoxon entre semillas | p Wilcoxon mínimo alcanzable | p Wilcoxon (Holm) | Semillas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mobilenetv2_100 | mobilenetv3_small_100 | 6 | 3 | 0.5078 | 1.0000 | no | 0.0077 | 42: +0.0050; 123: +0.0300; 456: +0.0225; 789: -0.0131; 2026: -0.0059 | 0.6250 | 0.0625 | 1.0000 | 5 |
| mobilenetv2_100 | efficientnet_b0 | 1 | 4 | 0.3750 | 1.0000 | no | -0.0070 | 42: -0.0091; 123: +0.0017; 456: -0.0051; 789: -0.0134; 2026: -0.0091 | 0.1250 | 0.0625 | 0.6250 | 5 |
| mobilenetv2_100 | resnet50 | 9 | 4 | 0.2668 | 1.0000 | no | 0.0065 | 42: +0.0048; 123: -0.0013; 456: +0.0113; 789: +0.0007; 2026: +0.0173 | 0.1875 | 0.0625 | 0.6250 | 5 |
| mobilenetv3_small_100 | efficientnet_b0 | 1 | 7 | 0.0703 | 0.3516 | no | -0.0147 | 42: -0.0141; 123: -0.0284; 456: -0.0277; 789: -0.0002; 2026: -0.0032 | 0.0625 | 0.0625 | 0.3750 | 5 |
| mobilenetv3_small_100 | resnet50 | 4 | 2 | 0.6875 | 1.0000 | no | -0.0012 | 42: -0.0002; 123: -0.0314; 456: -0.0113; 789: +0.0138; 2026: +0.0232 | 1.0000 | 0.0625 | 1.0000 | 5 |
| efficientnet_b0 | resnet50 | 9 | 1 | 0.0215 | 0.1289 | no | 0.0135 | 42: +0.0139; 123: -0.0030; 456: +0.0164; 789: +0.0140; 2026: +0.0264 | 0.1250 | 0.0625 | 0.6250 | 5 |
