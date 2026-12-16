# Stage 0 Dataset Audit — Unified BDD100K Index

## 1. Split Totals & Anti-Leakage Check

- Total unique image stems indexed: **105,740**
- Leakage check (`val` or `test` in `multitask_split='train'`): **val_in_train=0**, **test_in_train=0**

| `multitask_split` | Total | Det (`box2d`) | Drivable (`poly2d`) | Lanes (`poly2d`) | Seg (`_train_id.png`) | All 4 Tasks |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 73,570 | 69,863 | 66,806 | 66,533 | 6,546 | 2,714 |
| `val` | 11,000 | 10,000 | 9,546 | 9,526 | 1,454 | 422 |
| `test` | 21,170 | 0 | 0 | 0 | 0 | 0 |

### Cross-Split Overlap Matrix

| `split_100k` | `split_10k_seg` | Assigned `multitask_split` | Images |
|---|---|---|---:|
| `train` | `none` | `train` | 67,024 |
| `test` | `none` | `test` | 19,170 |
| `val` | `none` | `val` | 9,546 |
| `none` | `train` | `train` | 3,570 |
| `train` | `train` | `train` | 2,976 |
| `none` | `test` | `test` | 1,170 |
| `none` | `val` | `val` | 1,000 |
| `test` | `test` | `test` | 830 |
| `val` | `train` | `val` | 454 |

## 2. Poly2D Bezier Geometry Validation (`100k_val`)

- Polygons / polylines parsed: **93,711**
- Parse errors: **0**
- Total sampled polyline/polygon vertices: **639,403**

## 3. 100K Annotation Summary (`train` vs `val`)

- Images with 100K JSON labels: train **69,863**, val **10,000**
- Total 2D boxes: train **1,286,871**, val **185,526**

| Detection Class | Train Boxes | Val Boxes |
|---|---:|---:|
| `car` | 713,211 | 102,506 |
| `traffic sign` | 239,686 | 34,908 |
| `traffic light` | 186,117 | 26,885 |
| `person` | 91,349 | 13,262 |
| `truck` | 29,971 | 4,245 |
| `bus` | 11,672 | 1,597 |
| `bike` | 7,210 | 1,007 |
| `rider` | 4,517 | 649 |
| `motor` | 3,002 | 452 |
| `train` | 136 | 15 |

### Drivable Area & Lane Counts

| Attribute | Train | Val |
|---|---:|---:|
| Drivable `alternative` | 61,775 | 8,834 |
| Drivable `direct` | 63,948 | 9,147 |
| Lane `crosswalk` | 108,258 | 15,342 |
| Lane `double other` | 26 | 1 |
| Lane `double white` | 5,672 | 831 |
| Lane `double yellow` | 37,484 | 5,426 |
| Lane `road curb` | 109,724 | 15,821 |
| Lane `single other` | 249 | 40 |
| Lane `single white` | 247,026 | 35,452 |
| Lane `single yellow` | 20,204 | 2,817 |

## 4. Domain Shift Coverage (`100k_val`)

### Time of Day

| `timeofday` | Train | Val |
|---|---:|---:|
| `daytime` | 36,728 | 5,258 |
| `night` | 27,971 | 3,929 |
| `dawn/dusk` | 5,027 | 778 |
| `undefined` | 137 | 35 |

### Weather

| `weather` | Train | Val |
|---|---:|---:|
| `clear` | 37,344 | 5,346 |
| `overcast` | 8,770 | 1,239 |
| `undefined` | 8,119 | 1,157 |
| `snowy` | 5,549 | 769 |
| `rainy` | 5,070 | 738 |
| `partly cloudy` | 4,881 | 738 |
| `foggy` | 130 | 13 |
