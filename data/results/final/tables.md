## Table 1. Error at N = R and shots to 10% (report split, 554 frames)

| R | policy | rel. RMSE % at N=R | best % (N) | pixels/shots to 10% | floor % |
|---|---|---|---|---|---|
| 40 | qr | 20.47 | 20.47 (N=40) | not reached | 10.75 |
| 40 | sem_layout | 27.03 | 27.03 (N=40) | not reached | 10.75 |
| 40 | sem_object | 21.68 | 21.68 (N=40) | not reached | 10.75 |
| 40 | sem_mix | 20.83 | 20.83 (N=40) | not reached | 10.75 |
| 40 | random (100 x N = 4000 px) | 10.89 | 10.89 (4000 px) | not reached | 10.75 |
| 80 | qr | 16.89 | 16.89 (N=80) | not reached | 9.06 |
| 80 | sem_layout | 27.05 | 27.05 (N=80) | not reached | 9.06 |
| 80 | sem_object | 19.75 | 19.75 (N=80) | not reached | 9.06 |
| 80 | sem_mix | 17.76 | 17.76 (N=80) | not reached | 9.06 |
| 80 | random (100 x N = 8000 px) | 9.16 | 9.16 (8000 px) | 800 px (above at 600 px) | 9.06 |
| 120 | qr | 15.60 | 15.60 (N=120) | not reached | 8.30 |
| 120 | sem_layout | 27.46 | 27.46 (N=120) | not reached | 8.30 |
| 120 | sem_object | 19.47 | 19.47 (N=120) | not reached | 8.30 |
| 120 | sem_mix | 16.97 | 16.97 (N=120) | not reached | 8.30 |
| 120 | random (100 x N = 12000 px) | 8.37 | 8.37 (12000 px) | 600 px (above at 500 px) | 8.30 |
| 150 | qr | 15.75 | 15.75 (N=150) | not reached | 7.91 |
| 150 | sem_layout | 27.72 | 27.72 (N=150) | not reached | 7.91 |
| 150 | sem_object | 19.44 | 19.44 (N=150) | not reached | 7.91 |
| 150 | sem_mix | 16.51 | 16.51 (N=150) | not reached | 7.91 |
| 150 | random (100 x N = 15000 px) | 7.98 | 7.98 (15000 px) | 600 px (above at 500 px) | 7.91 |
| 200 | qr | 14.73 | 14.73 (N=200) | not reached | 7.45 |
| 200 | sem_layout | 27.96 | 27.96 (N=200) | not reached | 7.45 |
| 200 | sem_object | 19.45 | 19.45 (N=200) | not reached | 7.45 |
| 200 | sem_mix | 16.15 | 16.15 (N=200) | not reached | 7.45 |
| 200 | random (100 x N = 20000 px) | 7.52 | 7.52 (20000 px) | 600 px (above at 500 px) | 7.45 |
| 250 | qr | 14.70 | 14.70 (N=250) | not reached | 7.10 |
| 250 | sem_layout | 28.13 | 28.13 (N=250) | not reached | 7.10 |
| 250 | sem_object | 19.54 | 19.54 (N=250) | not reached | 7.10 |
| 250 | sem_mix | 15.94 | 15.94 (N=250) | not reached | 7.10 |
| 250 | random (100 x N = 25000 px) | 7.17 | 7.17 (25000 px) | 800 px (above at 600 px) | 7.10 |
| 400 | qr | 14.97 | 14.97 (N=400) | not reached | 6.44 |
| 400 | sem_layout | 28.45 | 28.45 (N=400) | not reached | 6.44 |
| 400 | sem_object | 19.85 | 19.85 (N=400) | not reached | 6.44 |
| 400 | sem_mix | 15.62 | 15.62 (N=400) | not reached | 6.44 |
| 400 | random (100 x N = 40000 px) | 6.49 | 6.49 (40000 px) | 1000 px (above at 800 px) | 6.44 |

## Table 2. Equal sensed-pixel counts (relative RMSE, %)

| sensed pixels | R | QR % | random % | lower error |
|---|---|---|---|---|
| 100 | 120 | 22.13 | 22.25 | QR |
| 100 | 150 | 27.43 | 23.75 | random |
| 100 | 200 | 31.12 | 25.55 | random |
| 100 | 250 | 32.49 | 26.81 | random |
| 100 | 400 | 35.41 | 28.92 | random |
| 200 | 200 | 14.73 | 19.04 | QR |
| 200 | 250 | 23.65 | 20.98 | random |
| 200 | 400 | 30.94 | 24.76 | random |

## Table 3. Checks

```json
{
  "random_100R_at_or_above_floor": {
    "40": true,
    "80": true,
    "120": true,
    "150": true,
    "200": true,
    "250": true,
    "400": true
  },
  "qr_at_N_eq_R_at_or_above_floor": {
    "40": true,
    "80": true,
    "120": true,
    "150": true,
    "200": true,
    "250": true,
    "400": true
  },
  "R120_B400_vs_R120_maxabs_N_le_120": 0.0
}
```

## Table 4. Conditioning of QR picks at N = R

| R | frames | cond(V_s) median | cond max | lambda_min(V_s'V_s) median | gamma |
|---|---|---|---|---|---|
| 40 | 554 | 6.62 | 6.62 | 1.19e-05 | 0.0001 |
| 80 | 554 | 9.85 | 9.85 | 1.21e-05 | 0.0001 |
| 120 | 554 | 12.8 | 12.8 | 1.15e-05 | 0.0001 |
| 150 | 554 | 16.4 | 16.4 | 8.71e-06 | 0.0001 |
| 200 | 554 | 24.7 | 24.7 | 5.39e-06 | 0.0001 |
| 250 | 554 | 32.5 | 32.5 | 4.27e-06 | 0.0001 |
| 400 | 554 | 45.2 | 45.2 | 3.57e-06 | 0.0001 |
