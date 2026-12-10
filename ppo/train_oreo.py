"""Train the two-phase Oreo expert from a Barilla checkpoint."""

from run_native_expert import run


if __name__ == "__main__":
    run("oreo", (("oreo_soft", 1000, 1800), ("oreo_strict", 1800, 2500)), requires_parent=True)
