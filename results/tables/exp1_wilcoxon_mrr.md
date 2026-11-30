| Comparison             | A                 | B                 |   pairs |   MRR A |   MRR B |   A better |   B better |   tied |   p (Wilcoxon) |
|:-----------------------|:------------------|:------------------|--------:|--------:|--------:|-----------:|-----------:|-------:|---------------:|
| Graph view             | PPR (undirected)  | PPR (directed)    |    2000 |   0.319 |   0.208 |       1350 |        361 |    289 |       9.5e-103 |
| Graph view             | RWR (undirected)  | RWR (directed)    |    2000 |   0.304 |   0.207 |       1337 |        417 |    246 |       7.6e-77  |
| PPR vs RWR             | PPR (undirected)  | RWR (undirected)  |    2000 |   0.319 |   0.304 |        474 |        377 |   1149 |       5.2e-05  |
| PPR vs RWR             | PPR (directed)    | RWR (directed)    |    2000 |   0.208 |   0.207 |          1 |          0 |   1999 |       0.32     |
| Walk vs text           | PPR (undirected)  | Text (TF-IDF) (-) |    2000 |   0.319 |   0.121 |       1460 |        485 |     55 |       3.2e-107 |
| Walk vs text           | RWR (undirected)  | Text (TF-IDF) (-) |    2000 |   0.304 |   0.121 |       1452 |        491 |     57 |       4.4e-103 |
| Walk vs text           | PPR (directed)    | Text (TF-IDF) (-) |    2000 |   0.208 |   0.121 |        902 |       1068 |     30 |       0.19     |
| Personalised vs global | PPR (undirected)  | PR (undirected)   |    2000 |   0.319 |   0.063 |       1704 |        238 |     58 |       2.5e-229 |
| Baselines              | Text (TF-IDF) (-) | Popularity (-)    |    2000 |   0.121 |   0.063 |       1108 |        891 |      1 |       4.8e-14  |