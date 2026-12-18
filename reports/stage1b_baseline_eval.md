# Multi-Task Evaluation Report

- Images evaluated: **11000** (native resolution: `True`)
- Composite score (mean of active task headline metrics): **57.60%**

## Headline Metrics

| Task | Metric | Score |
|---|---|---:|
| Semantic Seg (19 cls) | mIoU | 58.80% |
| Semantic Seg (19 cls) | Pixel Acc | 92.12% |
| Drivable Area (3 cls) | mIoU | 84.80% |
| Lane Markings (3 fg cls) | fg-mIoU | 49.36% |
| 2D Detection (10 cls) | mAP@0.50 | 37.43% |
| 2D Detection (10 cls) | mAP@0.75 | 16.12% |
| Traffic Light Color | Accuracy (IoU>=0.50, n=13285) | 92.16% |

## Semantic Segmentation Per-Class IoU

| Class | IoU | Flag |
|---|---:|---|
| `road` | 93.12% |  |
| `sidewalk` | 64.67% |  |
| `building` | 82.35% |  |
| `wall` | 32.47% |  |
| `fence` | 46.95% |  |
| `pole` | 43.07% |  |
| `traffic light` | 53.47% |  |
| `traffic sign` | 48.68% |  |
| `vegetation` | 84.40% |  |
| `terrain` | 48.63% |  |
| `sky` | 93.90% |  |
| `person` | 60.85% |  |
| `rider` | 41.46% |  |
| `car` | 89.01% |  |
| `truck` | 61.20% |  |
| `bus` | 77.03% |  |
| `train` | 0.00% | 0% IoU |
| `motorcycle` | 55.52% |  |
| `bicycle` | 40.40% |  |

## Drivable Area & Lane Per-Class IoU

| Task | Class | IoU |
|---|---|---:|
| Drivable | `background` | 97.35% |
| Drivable | `direct` | 84.21% |
| Drivable | `alternative` | 72.83% |
| Lane | `background` | 98.70% |
| Lane | `lane_divider` | 56.31% |
| Lane | `road_curb` | 41.12% |
| Lane | `crosswalk` | 50.66% |

## 2D Detection Per-Class AP@0.50

| Class | GT Boxes | AP@0.50 |
|---|---:|---:|
| `person` | 13,262 | 43.49% |
| `rider` | 649 | 31.50% |
| `car` | 102,506 | 64.06% |
| `truck` | 4,245 | 47.47% |
| `bus` | 1,597 | 48.15% |
| `train` | 15 | 0.00% |
| `motor` | 452 | 28.06% |
| `bike` | 1,007 | 33.49% |
| `traffic light` | 26,885 | 35.28% |
| `traffic sign` | 34,908 | 42.84% |

## Domain Slice: `timeofday`

| Value | Images | Drivable mIoU | Lane fg-mIoU | Seg mIoU |
|---|---:|---:|---:|---:|
| `dawn/dusk` | 778 | 85.14% | 49.44% | 48.67% |
| `daytime` | 5,258 | 85.03% | 50.88% | 56.12% |
| `night` | 3,929 | 84.42% | 47.24% | 35.02% |
| `undefined` | 1,035 | 86.16% | 36.22% | 60.99% |

## Domain Slice: `weather`

| Value | Images | Drivable mIoU | Lane fg-mIoU | Seg mIoU |
|---|---:|---:|---:|---:|
| `clear` | 5,346 | 85.46% | 48.93% | 51.37% |
| `foggy` | 13 | 76.06% | 39.92% | N/A |
| `overcast` | 1,239 | 86.30% | 52.35% | 53.80% |
| `partly cloudy` | 738 | 83.99% | 51.67% | 51.46% |
| `rainy` | 738 | 80.53% | 45.51% | 56.94% |
| `snowy` | 769 | 79.75% | 43.11% | 47.03% |
| `undefined` | 2,157 | 85.16% | 51.19% | 60.78% |

## Domain Slice: `scene`

| Value | Images | Drivable mIoU | Lane fg-mIoU | Seg mIoU |
|---|---:|---:|---:|---:|
| `city street` | 6,112 | 83.67% | 49.28% | 52.64% |
| `gas stations` | 7 | 85.37% | 12.10% | N/A |
| `highway` | 2,499 | 87.22% | 48.91% | 52.94% |
| `parking lot` | 49 | 64.07% | 40.10% | 48.67% |
| `residential` | 1,253 | 82.88% | 49.57% | 51.85% |
| `tunnel` | 27 | 87.42% | 49.32% | 35.58% |
| `undefined` | 1,053 | 74.84% | 36.40% | 60.99% |
