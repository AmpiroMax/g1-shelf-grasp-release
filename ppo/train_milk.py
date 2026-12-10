"""Train the September milk expert from Barilla model_1000.pt."""

from run_native_expert import run


if __name__ == "__main__":
    run("milk", (("milk_soft", 1000, 1500), ("milk_strict", 1500, 1900)), requires_parent=True)
