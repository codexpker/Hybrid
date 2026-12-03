# Relation-conditioned scale with a frozen receiver mean

## Public development results

On the original public endpoints, replacing the learned precision with simple physical precision increased AP over the old detector on all three domains at each of the three seeds. The gains averaged .03659 on PSM, .00697 on SWaT and .06900 on SMD. This recovers a public detection improvement at a measurable cost to controlled excess-delay detection. The fixed-mean conditional scale recovered some delay discrimination and raised SMD AP again. It did not preserve the simple-precision AP gain on PSM or SWaT. [Full four-metric tables](TABLES.md) · [Paired seed results](paired_seeds.csv)

| Frozen receiver readout | PSM AP | SWaT AP | SMD AP |
|---|---:|---:|---:|
| Network precision | .36483 ± .01256 | .72332 ± .00368 | .11861 ± .01186 |
| Simple precision | .40142 ± .00198 | .73029 ± .00008 | .18760 ± .00020 |
| Relation-conditioned scale | .35502 ± .00520 | .72293 ± .00036 | .21406 ± .00186 |

The SMD paired AP differences against simple precision were +.02438, +.02842 and +.02658. Respectively 21, 19 and 21 of the 28 machines improved, with no ties. All four SMD macro metrics improved. Relative to simple precision, SWaT lost .00737 AP and .00817 ROC-AUC but gained .02671 VUS-PR and .01766 VUS-ROC. On PSM the corresponding changes were −.04640, −.03213, −.00659 and +.00198. These are raw metric units. Each seed averages the 28 machines equally before the paired summary. The conditional fractional model exceeded its time-coordinate control on mean AP by .00858 on PSM, −.00019 on SWaT and .04640 on SMD. This coordinate comparison includes all differences learned in the two matched parent networks. The SMD conditional AP remains well below official TimeRadar (.44502) and target-normal LEFT (.49928). Training permissions and score availability differ. These public targets have prior development exposure. [Machine-level contrasts](paired_entities.csv) · [External results](../native_fraction/external.csv)

## Where local evidence is lost

Each cell below averages six fixed lag/noise strata. The same 96 record identities are used per stratum and per trained parent. Each entry compares extra delay with a normally propagated edit. The oracle uses the known generator only in this analysis.

| Readout | System AUC 2025 | 2026 | 2027 | Local receiver AUC 2025 |
|---|---:|---:|---:|---:|
| Archived receiver, network precision | .8573 | .8518 | .8623 | .9349 |
| Same mean, simple precision | .5219 | .5220 | .5289 | .9354 |
| Same mean, relation scale | .7340 | .7394 | .7473 | .9400 |
| Archived anchored joint NLL | .5425 | .5205 | .5285 | .8681 |
| Generator oracle | .9506 | — | — | .9918 |

For seed 2025 the delayed receiver entered the final high-score set in 95.7% of records with the old precision, 21.2% with simple precision and 84.4% with conditional scale. Its mean rank was respectively 1.34, 4.21 and 1.99. Under normal propagation, its inclusion rates were 28.0%, 2.6% and 12.0%. Pooling log-energy **before** source score calibration gave system AUCs .858, .537 and .748; after calibration these were .857, .522 and .734. The largest loss was already present when receivers competed on energy. The common pooling rule magnifies loss of affected-receiver rank. Calibration contributes a smaller further change on this bank. No top-set size was tuned. [Stratified AUCs](probe_auc.csv) · [Per-view traces](trace.csv.gz)

At seed 2025 the new affected receiver's mean contribution rose from .018 on normal propagation to .198 on extra delay. Other receivers' combined contribution fell from .457 to .372 as membership changed. The mean system change was therefore approximately +.095, compared with +.010 for simple precision, +.309 for the original precision and +1.090 for the oracle. Even with frequent inclusion, the new readout has a smaller contrast. The learned scalar scale cannot reproduce the original matrix's directional weighting, and the differences alone cannot identify the fraction lost to directional shape. The archived receiver's .857 remains attached to its own weights and readout. [Mean contributions by view, lag and noise](trace_summary.csv)

In clean low-noise controlled records (seed 2025, equally weighted lag strata), mean forecast marginal variance on the affected receiver was .0777 for network precision, 1.0330 for simple precision and .1182 for conditional scale. The oracle variance was .0016. The fixed mean was identical across the first three. The new scale still discounts a predictable receiver relative to its known conditional noise. At eight observations and a 0.35-noise-SD weak perturbation, the new system AUCs were .5015, .5048 and .5050, with a same-information system oracle of .5298. This experiment gives little evidence of usable system-level weak-change detection. [Controlled results](probe_seeds.csv)

## False-alarm pressure on normal receivers

On the lowest historical-volatility SMD stratum, the median over machines and seeds of the within-panel 99th-percentile normal energy was 4.104 under conditional scale, 2.297 under network precision and .344 under simple precision. A lower variance can restore sensitivity while amplifying legitimate low-volatility deviations. The direction varies by population. On the seed-2025 PSM normal panel, input column 2 contributed .247 on average under conditional scale (38 of 96 windows in the top set), while column 12 entered the set 52 times but contributed only .091 on average. On SWaT, column 2 contributed .110 (21/96). Columns use the original zero-based model order. Tail energy, inclusion frequency and system contributions have distinct meanings. A normal false-alarm probability requires an independently evaluated threshold and event/time convention. No operating point was added. [Normal quantiles](normal_tails.csv.gz) · [All receiver contributions](normal_contributions.csv.gz)

## Interpretation

The public advantage of the simple physical precision repeats across parents relative to their original readout. Tying scale to the selected relation improves the tradeoff on SMD and retains more affected-receiver evidence on controlled delays. The old detector still leads the delay experiment, and the simple precision still leads the three frozen-mean readouts on PSM and SWaT AP. Three parent seeds do not provide new target domains or independent generators. Mixed adaptation and one-event transfer remain open for this specific detector. The earlier [anchored controls](../anchored_receiver/RESULTS.md) keep their archived score and adaptation results.
