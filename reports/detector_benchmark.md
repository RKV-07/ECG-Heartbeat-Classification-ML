# Detector benchmark (fusion vs library baselines)

records: 48 | TP tolerance: 30 ms (greedy one-to-one) | beat refs: AAMI-mappable .atr annotations

## Protocol

- Every library detector is scored **raw** and **refined** (apex snap: butter-3 5-18 Hz filtfilt, argmax |x| within +-120 ms of the raw peak).
- Raw library outputs are not signal-domain argmax (median lag +14..+26 samples for pan/ham, -12 for gqrs); refined columns restore literature comparability.
- **Fusion peaks are used raw** - the fusion argmax is already apex-aligned; refinement hurts it, its refined column is transparency only.
- SE = TP/refs, +Pr = TP/dets, Err = (FP+FN)/refs (Paper 1 definitions).
- MIT-BIH has no P/T annotations: P/T are coverage stats only, never SE.

## Pooled SE (+Pr, Err) - mean over records (%)

| detector | mode | SE | +Pr | Err |
|---|---|---|---|---|
| fusion | raw | 87.74 | 87.89 | 24.73 |
| fusion | refined | 93.19 | 93.29 | 13.83 |
| gqrs | raw | 1.28 | 1.28 | 198.14 |
| gqrs | refined | 96.80 | 96.16 | 7.11 |
| hamilton | raw | 6.84 | 6.83 | 186.23 |
| hamilton | refined | 94.81 | 95.11 | 10.30 |
| pan_tompkins | raw | 10.88 | 10.80 | 178.97 |
| pan_tompkins | refined | 94.82 | 94.47 | 11.08 |
| two_average | raw | 16.41 | 16.28 | 169.11 |
| two_average | refined | 94.89 | 93.44 | 12.16 |
| xqrs | raw | 94.12 | 94.21 | 11.83 |
| xqrs | refined | 95.84 | 95.86 | 8.38 |

## Fusion per-record extremes (raw mode)

### worst SE
- 107: SE 20.73, +Pr 20.84, Err 158.03 (refs 2137, dets 2126)
- 217: SE 24.23, +Pr 24.64, Err 149.86 (refs 2208, dets 2171)
- 118: SE 34.86, +Pr 34.84, Err 130.33 (refs 2278, dets 2279)
- 104: SE 35.08, +Pr 35.21, Err 129.48 (refs 2229, dets 2221)
- 228: SE 37.02, +Pr 50.94, Err 98.64 (refs 2053, dets 1492)
- 108: SE 77.03, +Pr 75.65, Err 47.76 (refs 1763, dets 1795)
- 222: SE 77.49, +Pr 82.61, Err 38.82 (refs 2483, dets 2329)
- 112: SE 78.06, +Pr 86.47, Err 34.15 (refs 2539, dets 2292)

### best SE
- 100: SE 100.00, +Pr 100.00, Err 0.00 (refs 2273, dets 2273)
- 115: SE 100.00, +Pr 99.59, Err 0.41 (refs 1953, dets 1961)
- 114: SE 100.00, +Pr 100.00, Err 0.00 (refs 1879, dets 1879)
- 122: SE 100.00, +Pr 100.00, Err 0.00 (refs 2476, dets 2476)
- 103: SE 99.95, +Pr 99.90, Err 0.14 (refs 2084, dets 2085)

## P/T assignment coverage (no annotations exist)

| record | R dets | P coverage | T coverage |
|---|---|---|---|
| 100 | 2273 | 99.8% | 99.6% |
| 101 | 1870 | 34.7% | 99.8% |
| 102 | 2193 | 91.0% | 99.3% |
| 103 | 2085 | 91.3% | 99.6% |
| 104 | 2221 | 73.0% | 97.4% |
| 105 | 2580 | 93.1% | 93.4% |
| 106 | 2010 | 52.7% | 81.5% |
| 107 | 2126 | 77.3% | 93.7% |
| 108 | 1795 | 96.5% | 94.4% |
| 109 | 2527 | 21.6% | 99.7% |
| 111 | 2110 | 92.8% | 90.9% |
| 112 | 2292 | 99.4% | 97.1% |
| 113 | 1981 | 4.7% | 80.8% |
| 114 | 1879 | 18.9% | 99.9% |
| 115 | 1961 | 83.7% | 91.5% |
| 116 | 2390 | 73.9% | 93.6% |
| 117 | 1536 | 33.5% | 96.4% |
| 118 | 2279 | 82.4% | 91.2% |
| 119 | 1983 | 55.4% | 91.4% |
| 121 | 1880 | 10.6% | 74.9% |
| 122 | 2476 | 41.3% | 94.9% |
| 123 | 1525 | 97.7% | 99.1% |
| 124 | 1619 | 27.4% | 99.9% |
| 200 | 2588 | 30.6% | 64.8% |
| 201 | 1938 | 73.4% | 61.2% |
| 202 | 2139 | 41.0% | 76.1% |
| 203 | 2548 | 39.7% | 66.3% |
| 205 | 2638 | 94.0% | 61.6% |
| 207 | 1924 | 21.8% | 93.9% |
| 208 | 2903 | 37.1% | 85.5% |
| 209 | 3002 | 27.2% | 90.9% |
| 210 | 2623 | 22.2% | 96.7% |
| 212 | 2749 | 27.5% | 93.5% |
| 213 | 3240 | 6.8% | 97.6% |
| 214 | 2262 | 8.2% | 94.4% |
| 215 | 3200 | 84.0% | 98.7% |
| 217 | 2171 | 46.2% | 93.3% |
| 219 | 2155 | 15.4% | 98.1% |
| 220 | 2048 | 93.6% | 96.9% |
| 221 | 2425 | 52.8% | 84.0% |
| 222 | 2329 | 76.3% | 65.0% |
| 223 | 2596 | 21.7% | 99.3% |
| 228 | 1492 | 72.1% | 73.9% |
| 230 | 2257 | 69.6% | 75.5% |
| 231 | 2605 | 78.1% | 49.1% |
| 232 | 1788 | 36.8% | 99.1% |
| 233 | 3053 | 76.7% | 80.5% |
| 234 | 2753 | 98.6% | 99.6% |
