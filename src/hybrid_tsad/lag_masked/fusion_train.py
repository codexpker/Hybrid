"""Only missing matched time control. Keep former trial endpoints immutable."""

from pathlib import Path

from .guided_train import E, Trial

OUT = Path("results/lag_masked_fusion_v1")


class TimeTrial(Trial):
    @staticmethod
    def endpoint(arm, stage, task=None):
        assert arm == "B1time" and stage == "source" and task is None
        return OUT / "time"


if __name__ == "__main__":
    E.train_source(2025, "B1time", experiment=TimeTrial)
