**Table B1. Development-run query results.**

**Fixed-event cohort**

| Method   | Setting    | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:-----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | F          | Source           | **0.5720**    | **0.7465**    | **0.6168**    | **0.7846**    | 0.7815        | 0.8347         | 0.5443        | 0.6978         | 0.5353        | 0.8422        | 0.4988        | 0.8847        |
| MMA      | S          | Source           | 0.4397        | 0.6463        | 0.4807        | 0.6874        | 0.7849        | 0.8484         | 0.6420        | 0.7732         | 0.5379        | 0.8329        | 0.5271        | 0.8910        |
| MMA      | U          | Source           | 0.4545        | 0.6718        | 0.4968        | 0.7141        | 0.7828        | 0.8478         | **0.6572**    | **0.7921**     | 0.5436        | 0.8321        | 0.5397        | 0.8945        |
| MMA      | Z          | Source           | 0.4331        | 0.6418        | 0.4731        | 0.6828        | 0.7854        | 0.8499         | 0.6487        | 0.7862         | 0.5383        | 0.8346        | 0.5268        | 0.8922        |
| MMA      | Support    | Source           | 0.4640        | 0.6715        | 0.5043        | 0.7120        | 0.7849        | 0.8424         | 0.6362        | 0.7469         | 0.5364        | 0.8363        | 0.5242        | 0.8920        |
| Ours     | F          | Source           | <u>0.5198</u> | <u>0.7177</u> | <u>0.5603</u> | <u>0.7549</u> | 0.7742        | 0.8409         | 0.5752        | 0.7155         | **0.5845**    | **0.8545**    | <u>0.5855</u> | <u>0.9028</u> |
| Ours     | S          | Source           | 0.5010        | 0.7006        | 0.5484        | 0.7416        | 0.7857        | 0.8512         | 0.6439        | 0.7609         | 0.5572        | 0.8337        | 0.5660        | 0.8975        |
| Ours     | U          | Source           | 0.4947        | 0.7034        | 0.5481        | 0.7462        | 0.7873        | 0.8478         | 0.6406        | 0.7600         | <u>0.5783</u> | <u>0.8485</u> | **0.5912**    | **0.9076**    |
| Ours     | Z          | Source           | 0.4894        | 0.6907        | 0.5380        | 0.7330        | 0.7882        | <u>0.8537</u>  | 0.6438        | 0.7618         | 0.5588        | 0.8349        | 0.5680        | 0.8988        |
| Ours     | Support    | Source           | 0.4876        | 0.6925        | 0.5321        | 0.7334        | <u>0.7888</u> | 0.8499         | 0.6347        | 0.7465         | 0.5583        | 0.8435        | 0.5678        | 0.9021        |
| Ours     | F          | Random           | 0.4517        | 0.6606        | 0.4543        | 0.6661        | **0.8165**    | **0.8756**     | 0.6220        | 0.7682         | 0.5260        | 0.8374        | 0.4971        | 0.8790        |
| MMA      | N + replay | Source           | —             | —             | —             | —             | 0.7836        | 0.8475         | <u>0.6558</u> | <u>0.7897</u>  | —             | —             | —             | —             |
| Ours     | N + replay | Source           | —             | —             | —             | —             | 0.7806        | 0.8480         | 0.6374        | 0.7594         | —             | —             | —             | —             |

One development repetition, with the original support events and ten eligible SMD devices. The normal training diagnostic with source replay is available on SWaT. Its permission differs from the target-only normal training in Table 2. Bold and underline identify the best and second distinct displayed means within a panel.
