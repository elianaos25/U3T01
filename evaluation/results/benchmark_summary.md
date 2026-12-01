# Benchmark de recuperación (k = 5)
Consultas evaluadas: **18** (excluidas por no tener relevantes: q13, q16, q21). Chunks juzgados: 261; acuerdo inicial entre jueces: 0.5632; kappa de Cohen: 0.1846.

## Tabla comparativa
| Configuración | Recall@5 | MRR@5 | nDCG@5 | Consultas con ≥1 acierto | Latencia media (ms) |
|---|---|---|---|---|---|
| custom | 0.471 | 0.796 | 0.661 | 16/18 | 191 |
| symmetric | 0.448 | 0.796 | 0.644 | 16/18 | 81 |
| e5 | 0.486 | 0.782 | 0.652 | 17/18 | 212 |
| e5_wrong_noprefix | 0.561 | 0.801 | 0.700 | 18/18 | 65 |
| e5_wrong_inverted | 0.517 | 0.741 | 0.660 | 17/18 | 68 |

## Ganador por tipo de consulta (nDCG@5)
| Tipo | n | custom | symmetric | e5 | e5_wrong_noprefix | e5_wrong_inverted | Ganador |
|---|---|---|---|---|---|---|---|
| conceptual | 8 | 0.768 | 0.756 | 0.780 | 0.789 | 0.735 | e5_wrong_noprefix |
| cross-lingual | 3 | 0.510 | 0.518 | 0.512 | 0.636 | 0.693 | e5_wrong_inverted |
| factual | 4 | 0.761 | 0.761 | 0.639 | 0.626 | 0.706 | custom, symmetric |
| keyword | 2 | 0.340 | 0.366 | 0.208 | 0.434 | 0.215 | e5_wrong_noprefix |
| paraphrase | 1 | 0.509 | 0.214 | 1.000 | 1.000 | 0.655 | e5, e5_wrong_noprefix |

## Ganador por idioma de la consulta (nDCG@5)
| Idioma | n | custom | symmetric | e5 | e5_wrong_noprefix | e5_wrong_inverted | Ganador |
|---|---|---|---|---|---|---|---|
| en | 8 | 0.717 | 0.773 | 0.635 | 0.663 | 0.624 | symmetric |
| es | 10 | 0.616 | 0.541 | 0.667 | 0.729 | 0.688 | e5_wrong_noprefix |

## Costo de configurar mal E5 (diferencia contra E5 correcto)
| Configuración | ΔRecall@5 | ΔMRR@5 | ΔnDCG@5 | ΔnDCG@5 relativo | Consultas que empeoran | Consultas que mejoran |
|---|---|---|---|---|---|---|
| e5_wrong_noprefix | +0.075 | +0.019 | +0.047 | +7.2 % | 2 | 8 |
| e5_wrong_inverted | +0.031 | -0.042 | +0.007 | +1.1 % | 6 | 9 |

## U2T02 vs. modelo base (ΔnDCG@5 por consulta, custom − symmetric)
| Consulta | Tipo | Idioma | ΔnDCG@5 |
|---|---|---|---|
| q01 | conceptual | es | +0.131 |
| q02 | factual | en | +0.027 |
| q03 | cross-lingual | es | +0.131 |
| q04 | conceptual | en | -0.131 |
| q05 | keyword | es | +0.000 |
| q06 | conceptual | es | +0.199 |
| q07 | factual | en | +0.000 |
| q08 | conceptual | es | +0.000 |
| q09 | cross-lingual | en | -0.155 |
| q10 | factual | es | +0.000 |
| q11 | keyword | en | -0.053 |
| q12 | conceptual | es | +0.000 |
| q14 | cross-lingual | es | +0.000 |
| q15 | conceptual | en | +0.000 |
| q17 | conceptual | en | -0.106 |
| q18 | conceptual | es | +0.000 |
| q19 | factual | en | -0.027 |
| q20 | paraphrase | es | +0.295 |

Mejora en 5 consultas, empeora en 5, igual en 8.

## Consultas con peor resultado (candidatas a análisis de fallos)
| Consulta | Configuración | nDCG@5 | Top-5 recuperado |
|---|---|---|---|
| q05 | custom | 0.000 | 06_INEGI_ENDUTIH_2024_es.pdf#54<br>06_INEGI_ENDUTIH_2024_es.pdf#33<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#502<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#245<br>02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#90 |
| q05 | symmetric | 0.000 | 02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#90<br>06_INEGI_ENDUTIH_2024_es.pdf#33<br>06_INEGI_ENDUTIH_2024_es.pdf#37<br>06_INEGI_ENDUTIH_2024_es.pdf#40<br>01_ITU_Facts_and_Figures_2024_en.pdf#96 |
| q05 | e5 | 0.000 | 05_ITU_Global_Connectivity_Report_2022_en.pdf#238<br>06_INEGI_ENDUTIH_2024_es.pdf#38<br>07_CEPAL_Avances_en_el_desarrollo_de_las_TIC_es.pdf#60<br>01_ITU_Facts_and_Figures_2024_en.pdf#12<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#523 |
| q14 | custom | 0.000 | 02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#76<br>02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#73<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#429<br>02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#107<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#320 |
| q14 | symmetric | 0.000 | 02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#76<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#138<br>02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf#73<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#312<br>05_ITU_Global_Connectivity_Report_2022_en.pdf#429 |
| q20 | symmetric | 0.214 | 07_CEPAL_Avances_en_el_desarrollo_de_las_TIC_es.pdf#29<br>06_INEGI_ENDUTIH_2024_es.pdf#27<br>07_CEPAL_Avances_en_el_desarrollo_de_las_TIC_es.pdf#43<br>07_CEPAL_Avances_en_el_desarrollo_de_las_TIC_es.pdf#51<br>07_CEPAL_Avances_en_el_desarrollo_de_las_TIC_es.pdf#49 |
