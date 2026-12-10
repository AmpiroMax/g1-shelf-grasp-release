"""Train Barilla from random weights on the September shelf."""

from run_native_expert import run


if __name__ == "__main__":
    run("barilla", (("barilla_v1", 0, 400), ("barilla_fr3", 400, 2500)))
