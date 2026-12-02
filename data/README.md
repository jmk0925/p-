# 데이터셋 원본 (raw) — UCI ML Repository에서 다운로드 (2026-12-01, 교체분 2026-12-02)

| 폴더 | 데이터셋 | UCI ID | n | 특성 | 레이블 / 비고 |
|---|---|---|---|---|---|
| secom | SECOM | 179 | 1,567 | 590 | secom_labels.data 1열 (-1 정상 1,463 / 1 불량 104). 결측 41,951개 |
| wine_quality | Wine Quality | 186 | 1,599 + 4,898 | 11 (+is_red) | `;` 구분. red/white 통합, quality<=5 를 저품질(양성)로 이진화. 로더에서 완전 중복 1,177행 제거 → 5,320행(양성 1,988) |
| steel_plates_faults | Steel Plates Faults | 198 | 1,941 | 27 | Faults.NNA 마지막 7열 one-hot (7종 결함). 열 이름은 Faults27x7_var |
| seismic_bumps | Seismic Bumps | 266 | 2,584 | 18 | ARFF. `class` 1 위험 170. 범주형 seismic·seismoacoustic·ghazard(a~d), shift(W/N) |
| hydraulic_systems | Hydraulic Systems | 447 | 2,205 사이클 | 센서 17종 | profile.txt 5열 (cooler/valve/pump_leak/accumulator/stable). 사이클별 특성 추출 필요 |
| breast_cancer_wdbc | Breast Cancer Wisconsin (Diagnostic) | 17 | 569 | 30 | 2열 M/B, 1열 ID |
| ionosphere | Ionosphere | 52 | 351 | 34 | 마지막 열 g/b |
| sonar | Sonar (Mines vs Rocks) | 151 | 208 | 60 | sonar.all-data 마지막 열 M/R |
| qsar_biodeg | QSAR Biodegradation | 254 | 1,055 | 41 | `;` 구분, 마지막 열 RB(356)/NRB |
| diabetic_retinopathy | Diabetic Retinopathy Debrecen | 329 | 1,151 | 19 | ARFF. `Class` 1 DR(611)/0 |

검증: `python3 -I ../scripts/verify_raw.py raw` · 무결성: `SHA256SUMS.txt`

이전 계획의 ai4i2020·aps_failure·spambase·banknote 폴더는 보조 데이터로 남겨 두었다(체크섬 목록에서는 제외).
