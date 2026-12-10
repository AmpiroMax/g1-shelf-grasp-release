"""Train the September HavreGryn expert from Barilla model_1000.pt."""

from run_native_expert import run


if __name__ == "__main__":
    run("havregryn", (("havregryn_soft", 1000, 1600), ("havregryn_strict", 1600, 2100)), requires_parent=True)
