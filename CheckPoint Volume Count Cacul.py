# -*- coding: utf-8 -*-
def get_positive_float(prompt: str) -> float:
    """
    Get a positive float input until the user enters a valid one.
    """
    while True:
        try:
            value = float(input(prompt))
            if value > 0:
                return value
            else:
                print("Error: Please enter a number greater than zero.")
        except ValueError:
            print("Error: Invalid input, please enter a number.")
def get_positive_integer(prompt: str) -> int:
    """
    Get a positive integer input until the user enters a valid one.
    """
    while True:
        try:
            value = int(input(prompt))
            if value > 0:
                return value
            else:
                print("Error: Please enter an integer greater than zero.")
        except ValueError:
            print("Error: Invalid input, please enter an integer.")
def calculate_storage_capacity():
    """
    Main function for calculating and displaying storage capacity requirements.
    """
    print("=" * 50)
    print("Welcome to AI Training Cluster Checkpoint Storage Calculator")
    print("=" * 50)
    print("This tool will help you estimate storage requirements based on industry best practices.")
    print("-" * 50)
    # --- Step 1: Get the average size of a single Checkpoint ---
    print("\n[Step 1: Get the average size of a single Checkpoint]")
    print("You can directly input the known size, or use guided mode to estimate based on model parameters.")
    mode_ckpt = ""
    while mode_ckpt not in ['1', '2']:
        mode_ckpt = input("Please select mode (1: Direct input, 2: Guided estimation): ")
    s_ckpt_gb = 0.0
    if mode_ckpt == '1':
        print("\n--- Direct Input Mode ---")
        s_ckpt_size = get_positive_float("Please enter the average size of a single Checkpoint (e.g., 112): ")
        s_ckpt_unit = ""
        while s_ckpt_unit not in ['mb', 'gb', 'tb']:
            s_ckpt_unit = input("Please enter the unit (MB, GB, or TB): ").lower()
            if s_ckpt_unit not in ['mb', 'gb', 'tb']:
                print("Error: Invalid unit, please enter MB, GB, or TB.")
        if s_ckpt_unit == 'mb':
            s_ckpt_gb = s_ckpt_size / 1024
        elif s_ckpt_unit == 'gb':
            s_ckpt_gb = s_ckpt_size
        elif s_ckpt_unit == 'tb':
            s_ckpt_gb = s_ckpt_size * 1024
    else:
        print("\n--- Guided Estimation Mode ---")
        print("To accurately plan storage capacity, we will estimate the size of the [Training State] Checkpoint,")
        print("as it represents the maximum storage usage during the training process.")
        print("\nNote: In typical mixed-precision training, each parameter requires about 16 bytes to store its complete training state.")
        print("These 16 bytes typically consist of:")
        print("  - Model parameters (half precision):   2 bytes")
        print("  - Gradients (half precision):          2 bytes")
        print("  - Optimizer state (AdamW, full precision):")
        print("    - First moment (m):    4 bytes")
        print("    - Second moment (v):   4 bytes")
        print("    - Parameter copy:      4 bytes")
        print("-" * 20)
        multiplier = 16
        use_default = ""
        while use_default not in ['y', 'n']:
            use_default = input("Use the default 16 bytes/parameter for calculation? (y/n): ").lower()
        if use_default == 'n':
            multiplier = get_positive_float("Please enter the number of bytes required per parameter (e.g., SGD optimizer may require less): ")
        model_params_b = get_positive_float("Please enter the model parameter count (B, in billions, e.g.: 70 for 70B): ")
        s_ckpt_gb = model_params_b * multiplier
        print(f"\n>>> Based on calculations, the average size of a single [Training State] Checkpoint is approximately: {s_ckpt_gb:.2f} GB")
    print("-" * 50)
    # --- Step 2: Get the number of concurrent training tasks ---
    print("\n[Step 2: Enter the number of concurrent training tasks]")
    j_concurrent = get_positive_integer("Please enter the expected number of concurrent training tasks during peak periods: ")
    print(f"Okay, the number of concurrent tasks is {j_concurrent}.")
    print("-" * 50)
    # --- Step 3: Get the average number of Checkpoints retained per task ---
    print("\n[Step 3: Enter the average number of Checkpoints retained per task]")
    print("You can choose two modes for estimation:")
    print("  1. Simple mode: Directly enter an average value.")
    print("  2. Advanced mode: Calculate weighted average based on the proportion of R&D and production tasks.")
    mode_n = ""
    while mode_n not in ['1', '2']:
        mode_n = input("Please select mode (1 or 2): ")
    n_ckpt_per_job = 0.0
    if mode_n == '1':
        n_ckpt_per_job = get_positive_float("Please enter the average number of Checkpoints retained per task: ")
    else:
        print("\n--- Advanced Mode: Weighted Average Calculation ---")
        rd_percentage = get_positive_float("Please enter the percentage of R&D/experimental tasks (e.g., 80): ") / 100
        print("\nBased on industry practices, recommendations:")
        print("- R&D tasks (fast iteration) retain about 3-5 Checkpoints.")
        print("- Production tasks (high requirements) retain about 5-7 Checkpoints.")
        rd_ckpts = get_positive_float("Please enter the number of Checkpoints retained per [R&D task]: ")
        prod_ckpts = get_positive_float("Please enter the number of Checkpoints retained per [Production task]: ")
        n_ckpt_per_job = (rd_ckpts * rd_percentage) + (prod_ckpts * (1.0 - rd_percentage))
        print(f"\nBased on your input, the weighted average of Checkpoints retained per task will be {n_ckpt_per_job:.2f}.")
    print("-" * 50)
    # --- Step 4: Calculate and display results ---
    print("\n[Final Calculation Results]")
    # Core formula
    total_storage_gb = s_ckpt_gb * j_concurrent * n_ckpt_per_job
    total_storage_tb = total_storage_gb / 1024
    print(f"\nCore storage requirement estimation:")
    print(f"  - Single Checkpoint size: {s_ckpt_gb:.2f} GB")
    print(f"  - Number of concurrent training tasks: {j_concurrent}")
    print(f"  - Average retention per task: {n_ckpt_per_job:.2f}")
    print("\nCalculation formula: Single Checkpoint size × Concurrent tasks × Average retention per task")
    print(f"          {s_ckpt_gb:.2f} GB × {j_concurrent} × {n_ckpt_per_job:.2f}")
    print("-" * 20)
    print(f"  >>> Theoretical total storage requirement: {total_storage_gb:.2f} GB ({total_storage_tb:.2f} TB)")
    # Add safety buffer
    safety_buffer = 0.25 # Recommended 20%-30% buffer
    recommended_storage_gb = total_storage_gb * (1 + safety_buffer)
    recommended_storage_tb = recommended_storage_gb / 1024
    print("\nPlanning recommendations:")
    print(f"Considering future business growth and burst demands, it is recommended to add a {safety_buffer:.0%} safety buffer.")
    print("=" * 50)
    print(f"  >>> [Final Recommended Planning Capacity]: {recommended_storage_gb:.2f} GB ({recommended_storage_tb:.2f} TB)")
    print("=" * 50)
    print("\nNote: This capacity is mainly for hot storage requiring high-performance read/write. For long-term archived Checkpoints, lower-cost object storage is recommended.")
if __name__ == "__main__":
    calculate_storage_capacity()
