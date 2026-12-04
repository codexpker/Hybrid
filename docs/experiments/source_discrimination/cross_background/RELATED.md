# Targeted primary-source comparison

These are conceptual references, not imported implementations. No formula or combination of existing training methods is asserted as novelty.

| Work and verified operation | Data assumptions | This implementation and remaining test |
|---|---|---|
| [CAROTS, ICML 2025](https://proceedings.mlr.press/v267/kim25aa.html), Sections 4.1–4.3. A learned causal forecaster supplies causality-preserving and causality-destroying augmentation; contrastive representation learning uses these views. Its reported detector combines representation distance with forecast error. | Normal training and the learned causal structure support augmentation semantics; causal invariance is an assumption. | We reuse the principle of checking propagation semantics, not its forecaster or contrastive loss. Real source normal is the negative class; qualified disrupted views are the proxy positive class. Preserve is not certified normal. One logit replaces score combination. R/G matches bases, support and total perturbation energy; relation-informed support and waveform differences limit causal attribution. |
| [DACAD, author full text v2](https://arxiv.org/html/2404.11269v2), methodology. Source supervised contrastive training, target contrastive augmentation and domain-adversarial learning accompany a center-based classifier. | Source anomaly labels and injected anomalies are available; target correspondence/augmentation assumptions differ from normality. | We have normal-only source records plus declared proxies, no real source fault labels, domain adversary or center-distance score. Target positives are actual H/Y pairs; negatives are other nonoverlapping real windows, not newly injected target anomalies. The target task may include anomalies and offers no pollution guarantee. |
| [Contrastive Predictive Coding](https://arxiv.org/html/1807.03748v2), InfoNCE objective. Distinguishes a future latent paired with its context from alternative samples. | Sampling and representation assumptions determine the meaning of contrast. | Symmetric masked InfoNCE is an existing objective, temperature .2 fixed. H-only and Y-only encoders share detection parameters. Disjoint full footprints exclude obvious invalid negatives. U versus source-only S tests whether target data add detection value. |

CAROTS: Hyungi Kim, Jisoo Mok, Dongjun Lee, Jaihyun Lew, Sungjae Kim, Sungroh Yoon. *Causality-Aware Contrastive Learning for Robust Multivariate Time-Series Anomaly Detection*. PMLR 267, 30591–30608, 2025. The official full paper was read, including the causal estimation, augmentations and detection score.

DACAD: Zahra Zamanzadeh Darban, Yiyuan Yang, Geoffrey I. Webb, Charu C. Aggarwal, Qingsong Wen, Shirui Pan, Mahsa Salehi. *DACAD: Domain Adaptation Contrastive Learning for Anomaly Detection in Multivariate Time Series*, arXiv:2404.11269v2 (11 July 2024). The requested v2 author full text is the technical source, distinct from later published revisions.

CPC: Aaron van den Oord, Yazhe Li, Oriol Vinyals. *Representation Learning with Contrastive Predictive Coding*, arXiv:1807.03748, 2018.

The experiment can support only a statement about these complete proxy-learning arrangements. Independent FRFT benefit, cross-background supervision in isolation and general anomaly coverage remain untested.
