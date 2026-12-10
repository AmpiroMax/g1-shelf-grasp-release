from run_recorded import launch


if __name__ == "__main__":
    launch("cola", ablations=("common_only", "abs_ge_1_keep_time"))
