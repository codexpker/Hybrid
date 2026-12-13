# Cover letter

[Submission date]  ·  [Journal name]

Dear Editor,

Please consider our research article, “Masked Cross-Channel Reconstruction with Lag-Aligned Fractional Fourier Features for Multivariate Anomaly Detection,” for publication in [journal name].

A sensor reading may look ordinary by itself while disagreeing with a delayed response elsewhere. Reconstructing it from other channels creates a practical problem. A transform applied to a complete record can carry the hidden sample into the model’s inputs. We first mask the observed time series, extract admissible segments at physical sample offsets and compare the segments in one fractional Fourier basis per patch and view. This lets the detector use neighboring measurements while respecting the information available at prediction time.

The manuscript tests how much of the improvement comes from access to other channels. Across three matched runs, the detector improves average precision over channel-independent reconstruction on PSM and SMD. Much of the PSM gain is already present with synchronous reading. SMD provides the clearest additional gain over this stronger control. The full model trails that control on SWaT and in transfer to SKAB. The paper also separates learning from mixed target observations from the effect of further source training.

The study should interest readers working on multivariate representation learning and sensor monitoring. It shows why better benchmark rankings need not translate into reliable detection of small changes or timing violations. The supplementary material includes paired estimates, the coverage of each comparison and a check of the published contrasts.

[Insert any journal-required statements on approval, exclusivity, related work and disclosures after author confirmation.]

Sincerely,

[Corresponding author name, affiliation and email]

# Highlights

- Masking precedes lag alignment to keep hidden samples out of the read.
- Each receiver compares visible sensor segments in a shared fractional basis.
- Cross-channel reconstruction improves average precision on PSM and SMD.
- A single learned order performs much like context-dependent orders.
- Mixed target learning helps on SMD but reduces average precision on PSM.

# Author contributions

CRediT roles

Record contributors by their agreed publication names. A role may have several contributors. Retain only applicable roles and obtain agreement from each author before transferring the statement to the journal form.

## Research and evidence

Conceptualization — [names]

Methodology — [names]

Investigation — [names]

Formal analysis — [names]

Validation — [names]

## Implementation and resources

Software — [names]

Data curation — [names]

Visualization — [names]

Resources — [names]

## Writing and coordination

Writing – original draft — [names]

Writing – review & editing — [names]

Supervision — [names]

Project administration — [names]

Funding acquisition — [names]

# Declaration of competing interests

[Enter the collective statement agreed by all authors after individual disclosure checks.]

## Disclosure record for each author

Author — [full name]

Organization or individual involved — [name]

Relevant relationship — [financial or nonfinancial interest, employment, consultancy, equity, patent, advisory role or other relationship]

Time period and relevance to this study — [details]

Management or disclosure required by the journal — [details]

## Before submission

Repeat the record for each author as needed. Replace this worksheet with the agreed declaration. Use the journal’s no-interest wording only if every author has confirmed it. Complete separate publisher forms where required.

# Funding and support

[Insert the verified funding statement for this work.]

## Award record

Funder’s official name — [name]

Award number and recipient — [identifier and name]

Work supported — [activities]

Computing, equipment, institutional or in-kind support — [provider and scope]

## Role of the funders

[Describe actual involvement in the study design, data collection, analysis, interpretation, writing and decision to submit.]

## Before submission

Repeat the award record as needed. Check grant acknowledgments, institutional requirements and publication charges separately. Use a no-specific-funding statement only after all authors confirm that it applies.

# Data availability

The study uses fault-free Tennessee Eastman Process simulations, HAI 21.03, PSM, SWaT, SMD and SKAB v0.9. Appendix A specifies the data partitions, scaling, window boundaries and support requirements. The supplementary files contain numerical summaries and paired results. They do not include sensor records or trained weights.

## Access to the data

Tennessee Eastman Process — [Insert the verified simulation release or generation procedure and its access terms for the 52-channel runs.]

HAI 21.03 — ICS Dataset Team, https://github.com/icsdataset/hai

PSM — eBay, https://github.com/eBay/RANSynCoders

SWaT — We credit iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design. Access requires a separate application to the provider. The authors cannot redistribute the dataset. See https://www.sutd.edu.sg/itrust/itrust-labs/datasets/

SMD — https://github.com/NetManAIOps/OmniAnomaly

SKAB v0.9 — https://github.com/waico/SKAB

## Version information

[Confirm the SWaT release, the source of the 31-channel selection, any release-specific acknowledgments and the authorized versions of the other datasets.]

# Code availability

The supplementary material includes a Python script that checks the agreement of numerical results across tables and reconstructs selected matched contrasts from the supplied summaries. It uses only the Python standard library. It does not perform inference, train models or recover individual sensor records.

The detector uses the common-channel implementation of MMA by Tang and colleagues and routines from the torch-frft library. The masked-view wrapper, lag-indexed read, representation scaling and endpoint scoring are described in the Methods section. Access to the numerical supplement does not provide access to the datasets or checkpoints.

## Implementation sources

MMA — https://github.com/richard-tang199/MMA

torch-frft — https://github.com/tunakasif/torch-frft

## Access to study-specific software

[Insert the approved availability statement for the implementation, preprocessing and evaluation scripts. Provide the reviewed archive identifier, version, applicable license and any access restrictions. If release is restricted, state the reason and the authorized review route.]

# Generative AI disclosure

## Research and software

OpenAI’s Codex was used to assist with formulating experimental comparisons, developing and checking model and evaluation code, organizing experiment execution, analyzing tabulated results, and preparing plotting and reproducibility scripts. Assistance also included locating literature and checking claims against the reported evidence. The detector scores in the study come from the experimental models and scoring procedures described in the manuscript.

[Specify any additional services, versions, dates and the extent of AI involvement in analysis or figure production. Describe the checks performed by the researchers.]

## Manuscript preparation

The authors used OpenAI’s Codex to assist with drafting, translation, revision of English prose, organization of tables and preparation of the LaTeX files.

[After verification, describe the authors’ review of the methods, code, numbers, sources, text and figures, and include the responsibility statement required by the journal.]

## Placement

Adapt the research-use description for Methods where required. Keep the writing disclosure separate if the journal requests a dedicated declaration. Verify data-handling and figure policies before submitting either statement.

# Title page

Masked Cross-Channel Reconstruction with Lag-Aligned Fractional Fourier Features for Multivariate Anomaly Detection

## Authors

[Full publication names in agreed order, affiliation markers and ORCID identifiers]

## Affiliations

[Department, institution, postal address, city and country for each affiliation. Give current addresses separately if required.]

## Corresponding author

Name — [full name]

Postal address — [department and institution]

Email — [verified professional address]

## Acknowledgments

[Insert the approved acknowledgment of contributors and facilities. Keep any identifying acknowledgments separate from an anonymous review file.]

## Article details

Original research article

Keywords — Multivariate anomaly detection, masked reconstruction, fractional Fourier transform, sensor coupling, transfer learning

# Supplementary material

Masked Cross-Channel Reconstruction with Lag-Aligned Fractional Fourier Features for Multivariate Anomaly Detection

## Appendix guide

- Appendix A describes preprocessing, data partitions, support selection and the timing of scores.
- Appendix B gives fixed-support and retrospective comparisons.
- Appendix C reports paired structural contrasts and controlled changes.
- Appendix D analyzes representation scale and standard normalization controls.
- Appendix E compares learned orders and examines the effect of one labeled event.

## Numerical files

Table1.csv contains the public comparisons. FrozenTransfer.csv reports SKAB separately. Table2.csv gives results on the held-out query interval. TableB1.csv and TableB2.csv preserve the narrower support and retrospective comparisons.

Table3.csv reports absolute structural results. Companion files cover factorial contrasts, controlled tests, scalar and contextual orders, normalization controls, and inference costs. Supplement.md describes every file group and the comparison units.

## Verification

Extract Supplement.zip and run python check_tables.py in the extracted folder. The checks use the supplied estimates and do not require access to restricted data. SMD contributes 28 machines in the full comparison and ten in the fixed-support comparison. Each run gives eligible machines equal weight.
