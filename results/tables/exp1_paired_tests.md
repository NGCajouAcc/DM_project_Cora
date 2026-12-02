| A                | B                 |   mean RR(A) |   mean RR(B) | A better / tie / B better   |   Wilcoxon p |
|:-----------------|:------------------|-------------:|-------------:|:----------------------------|-------------:|
| PPR (undirected) | RWR (undirected)  |        0.319 |        0.304 | 474 / 1149 / 377            |     0.00078  |
| PPR (undirected) | PPR (directed)    |        0.319 |        0.208 | 1350 / 289 / 361            |     8e-113   |
| RWR (undirected) | Text (TF-IDF) (-) |        0.304 |        0.121 | 1452 / 57 / 491             |     1.9e-104 |
| PR (undirected)  | Popularity (-)    |        0.063 |        0.063 | 690 / 140 / 1170            |     3.1e-15  |
| PPR (directed)   | RWR (directed)    |        0.208 |        0.207 | 1 / 1999 / 0                |     0.96     |