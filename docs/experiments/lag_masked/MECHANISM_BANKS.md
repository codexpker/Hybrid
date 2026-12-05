# Fixed mechanism records and release times

Frozen before any candidate mechanism scoring:
- archived exposed: seeds680001+i, platform721031+i, i=0..95;
- previous exposed resampling: seeds848021+i, platform948031+i;
- new same-process draw: seeds2026120500+i and platform2026121500+i.

All three retain lags4/8/16, noise0.04/0.4, the original propagation/extra-delay edits and exactly the original last-eight0.35sigma weak edit. No strength sweep or changed pooling is introduced. Model selection remains real-normal-source-only.

The old Gaussian generator uses a circular initialization for the first lag observations. The earlier72-point models did not see this prefix; a full192-point masked model does. We preserve both old banks byte-for-byte and label this startup artifact rather than silently fixing their records or declaring the old mechanism invalid.

For the one new draw, call the SAME generator with384 observations and retain the last192. Its circular startup lies outside the model input, leaving the same normal lag equation and original edit near the endpoint. The actual release time is383, with the input beginning192; this is a new record draw under the same assumptions, not an improved difficulty setting or longer evidence statistic. Weak duration/amplitude and model window remain8/.35sigma/192. Propagated versus delayed retained-window perturbation energy need not be identical; no energy equality is asserted.

The platform generator already initializes followers with separate past innovations, without circular future access. Its definition remains unchanged, releases at191, and all variables remain in the system score.

For each bank, report known-receiver local diagnostic and unknown-location final system score separately. The per-variable contributions average exactly to the fixed deployed system score. Known generator identity never enters reconstruction, alpha, attention or score selection. Prior banks remain development exposed; a new draw is not an independent external real-world test.
