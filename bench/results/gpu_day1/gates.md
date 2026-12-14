# Gate evaluation (computed from bench JSON; margin 2%)

## E128_N768_H2048_k8
- **G0**: FAIL
- **G1**: FAIL
- **G2**: FAIL
- **G3**: PASS

| M | Triton W4A16 us | Marlin us | speedup | result |
|---:|---:|---:|---:|---|
| 1 | 56.5 | 45.1 | 0.797 | loss |
| 2 | 91.2 | 54.2 | 0.594 | loss |
| 4 | 160.4 | 79.1 | 0.493 | loss |
| 8 | 234.0 | 110.5 | 0.472 | loss |
| 16 | 349.1 | 158.0 | 0.453 | loss |

## E64_N1408_H2048_k6
- **G0**: FAIL
- **G1**: FAIL
- **G2**: FAIL
- **G3**: PASS

| M | Triton W4A16 us | Marlin us | speedup | result |
|---:|---:|---:|---:|---|
| 1 | 72.6 | 56.8 | 0.783 | loss |
| 2 | 116.6 | 68.9 | 0.591 | loss |
| 4 | 197.9 | 100.7 | 0.509 | loss |
| 8 | 297.5 | 142.6 | 0.479 | loss |
| 16 | 407.3 | 186.5 | 0.458 | loss |
