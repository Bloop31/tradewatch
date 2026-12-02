# TradeWatch evaluation

Test run: seed 303, 600 s simulated, ML=on.

## Detection quality

| detector                 |   alerts |   true_pos |   precision |   episodes |   detected |   recall |      f1 |
|:-------------------------|---------:|-----------:|------------:|-----------:|-----------:|---------:|--------:|
| SPOOF-001                |        8 |          8 |       1     |          8 |          8 |    1     |   1     |
| LAYER-001                |        7 |          7 |       1     |          8 |          7 |    0.875 |   0.933 |
| WASH-001                 |        5 |          5 |       1     |          6 |          5 |    0.833 |   0.909 |
| WASH-002                 |        5 |          4 |       0.8   |          6 |          4 |    0.667 |   0.727 |
| ALL RULES                |       25 |         24 |       0.96  |         28 |         24 |    0.857 |   0.906 |
| iforest / spoofing       |       19 |         14 |     nan     |          8 |          8 |    1     | nan     |
| iforest / layering       |       19 |         14 |     nan     |          8 |          6 |    0.75  | nan     |
| iforest / wash_trade     |       19 |         14 |     nan     |         12 |          0 |    0     | nan     |
| iforest (all)            |       19 |         14 |       0.737 |         28 |         14 |    0.5   |   0.596 |
| autoencoder / spoofing   |       20 |          7 |     nan     |          8 |          4 |    0.5   | nan     |
| autoencoder / layering   |       20 |          7 |     nan     |          8 |          1 |    0.125 | nan     |
| autoencoder / wash_trade |       20 |          7 |     nan     |         12 |          0 |    0     | nan     |
| autoencoder (all)        |       20 |          7 |       0.35  |         28 |          5 |    0.179 |   0.236 |

## False positives by agent type

| group       | agent_kind      |   false_positives |
|:------------|:----------------|------------------:|
| WASH-002    | noise           |                 1 |
| autoencoder | legit_lookalike |                13 |
| iforest     | legit_lookalike |                 4 |
| iforest     | market_maker    |                 1 |

## Intensity sweep

Recall as the manipulation gets subtler.

|   spoof_size_x |   layer_count |   spoof_recall |   layer_recall |   rules_precision |   iforest_spoof_recall |   iforest_layer_recall |
|---------------:|--------------:|---------------:|---------------:|------------------:|-----------------------:|-----------------------:|
|            5   |             5 |          1     |          0.875 |             0.96  |                  1     |                  0.75  |
|            3.5 |             4 |          1     |          0.875 |             0.96  |                  1     |                  0.625 |
|            2.5 |             3 |          0.125 |          0     |             0.667 |                  1     |                  0.625 |
|            1.5 |             3 |          0     |          0     |             0.643 |                  0.875 |                  0.625 |
