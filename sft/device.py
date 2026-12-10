"""Validate the device before starting an SFT trainer on Bohr."""

import os
import socket


def check_training_device():
    if socket.gethostname().split(".")[0].lower() in {"bohr", "borh22"}:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c":
            raise ValueError("Bohr requires the UUID of physical GPU 1")
