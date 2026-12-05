# Third-party provenance
MMA https://github.com/richard-tang199/MMA at01ab3687f620e04fd47dba2b8d2d6a345d237c47, Copyright(c)2024 richard-tang199, MIT. LICENSE is retained verbatim.
UPSTREAM.json lists original file hashes. config.py, utility.py and mixer.py retain upstream computations with package-relative imports. contrast.py retains the full contrastive loss and full contrast encoder classes; unused augmentation/demo and plotting imports are omitted. Only common_channel is instantiated.
The project implements a separate masked-view wrapper, explicit reproducible mask plans, endpoint-only scoring, and the lag/fractional read. No official weights or raw datasets are redistributed. Its normal-source multi-domain protocol and endpoint score are not a claimed exact reproduction of official paper results.

The standalone project wrapper omits unused constructor encoder allocations; its initial random draws are not claimed identical to the original wrapper. Same loaded encoder/head tensors have a direct forward/loss equivalence witness.
