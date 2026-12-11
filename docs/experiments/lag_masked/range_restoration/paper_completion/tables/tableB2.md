**Table B2. External adaptation on common query indices.**

**Common retrospective coverage**

| Method   | Setting    | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:-----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| LEFT     | Z          | Source           | 0.5048        | 0.7248        | 0.5162        | 0.7359        | **0.7914**    | 0.8423         | 0.6308        | 0.7341         | 0.5592        | 0.8740        | 0.6034        | 0.9162        |
| LEFT     | U only     | Source           | <u>0.5825</u> | **0.7698**    | <u>0.5901</u> | <u>0.7825</u> | 0.7800        | 0.8416         | 0.6329        | 0.7446         | <u>0.5722</u> | <u>0.8893</u> | <u>0.6185</u> | <u>0.9250</u> |
| LEFT     | U + replay | Source           | **0.5980**    | <u>0.7680</u> | **0.5975**    | **0.7832**    | 0.7862        | 0.8419         | 0.6339        | 0.7402         | **0.5766**    | **0.8967**    | **0.6231**    | **0.9283**    |
| MMA      | Z          | Source           | 0.4331        | 0.6418        | 0.4731        | 0.6828        | 0.7854        | 0.8499         | <u>0.6487</u> | <u>0.7862</u>  | 0.4982        | 0.8424        | 0.5276        | 0.8997        |
| MMA      | U          | Source           | 0.4545        | 0.6718        | 0.4968        | 0.7141        | 0.7828        | 0.8478         | **0.6572**    | **0.7921**     | 0.5093        | 0.8521        | 0.5434        | 0.9073        |
| MMA      | S          | Source           | 0.4397        | 0.6463        | 0.4807        | 0.6874        | 0.7849        | 0.8484         | 0.6420        | 0.7732         | 0.4985        | 0.8415        | 0.5279        | 0.8988        |
| Ours     | Z          | Source           | 0.4894        | 0.6907        | 0.5380        | 0.7330        | <u>0.7882</u> | **0.8537**     | 0.6438        | 0.7618         | 0.5124        | 0.8519        | 0.5456        | 0.9072        |
| Ours     | U          | Source           | 0.4947        | 0.7034        | 0.5481        | 0.7462        | 0.7873        | 0.8478         | 0.6406        | 0.7600         | 0.5295        | 0.8695        | 0.5689        | 0.9201        |
| Ours     | S          | Source           | 0.5010        | 0.7006        | 0.5484        | 0.7416        | 0.7857        | <u>0.8512</u>  | 0.6439        | 0.7609         | 0.5120        | 0.8525        | 0.5456        | 0.9081        |

One archived training repetition for each method. The time indices agree within each device. LEFT scores are retrospective by up to 191 samples and its width-specific networks have different source pools and exposures. SMD uses all 28 devices on the per-device intersection. Bold and underline identify the best and second distinct displayed means within a panel.
