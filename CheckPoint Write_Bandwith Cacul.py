# -*- coding: utf-8 -*-

def get_positive_float(prompt: str) -> float:
    """
    Get a positive float input until user enters a valid value.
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
    Get a positive integer input until user enters a valid value.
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

def calculate_write_bandwidth():
    """
    Main function to calculate and display Checkpoint write bandwidth requirements.
    """
    print("=" * 60)
    print("AI Training Checkpoint Write Bandwidth Calculator")
    print("=" * 60)
    print("This tool helps you plan storage systems to avoid GPU idle time caused by slow checkpoint writes.")
    print("-" * 60)

    # --- Step 1: Get Checkpoint Size ---
    print("\n[Step 1: Enter Single Checkpoint Size]")
    print("You can directly input known size, or estimate through guided mode based on model parameters.")
    mode_ckpt = ""
    while mode_ckpt not in ['1', '2']:
        mode_ckpt = input("Please select mode (1: Direct Input, 2: Guided Estimation): ")

    checkpoint_size_gb = 0.0
    if mode_ckpt == '1':
        checkpoint_size_gb = get_positive_float("Please enter single Checkpoint size (GB): ")
    else:
        print("\n--- Guided Estimation Mode (Calculate Complete Training State) ---")
        
        model_params_b = get_positive_float("First, please enter model parameter count (B, in billions, e.g.: 70 for 70B): ")

        print("\nNext, we'll calculate total bytes needed per parameter.")
        print("In typical mixed precision (FP16/BF16) training, model parameters take 2 bytes.")
        param_bytes = 2.0
        
        print("\nAdditionally, we need to add size for optimizer states and gradients.")
        print("Note: This typically ranges between 12-18 bytes, for AdamW optimizer common value is 12-14 bytes.")
        optimizer_bytes = get_positive_float("Please enter bytes needed for optimizer, gradients and other states (recommended: 14): ")

        multiplier = param_bytes + optimizer_bytes
        print(f"\nOK, each parameter needs {multiplier:.1f} bytes to store its complete training state.")
        
        checkpoint_size_gb = model_params_b * multiplier
        print(f"\n>>> Based on calculation, single training state Checkpoint size is approximately: {checkpoint_size_gb:.2f} GB")
    
    print("-" * 60)

    # --- Step 2: Get Checkpoint Frequency ---
    print("\n[Step 2: Enter Checkpoint Save Frequency]")
    checkpoint_freq_min = get_positive_float("Please enter average time between Checkpoint saves (minutes): ")
    checkpoint_freq_s = checkpoint_freq_min * 60
    print(f"OK, saving every {checkpoint_freq_s:.0f} seconds.")
    print("-" * 60)

    # --- Step 3: Get Acceptable Overhead Percentage ---
    print("\n[Step 3: Enter Acceptable Write Time Overhead Percentage]")
    print("This is how much training time you're willing to spend waiting for Checkpoint saves.")
    print("Note: Industry typically recommends keeping this overhead between 1% to 5%.")
    print("      Lower values mean better user experience but require higher storage bandwidth and cost.")
    overhead_percentage = get_positive_float("Please enter write time overhead percentage (%), e.g. enter 5 for 5%: ")
    overhead_ratio = overhead_percentage / 100.0
    print("-" * 60)

    # --- Step 4: Calculation and Display ---
    print("\n[Step 4: Result Analysis]")

    # Calculate max acceptable stall time
    stall_time_s = checkpoint_freq_s * overhead_ratio
    
    # Calculate required write bandwidth
    if stall_time_s > 0:
        write_bw_gbs = checkpoint_size_gb / stall_time_s
    else:
        write_bw_gbs = float('inf') # Avoid division by zero

    print("\nInput Parameter Summary:")
    print(f"  - Checkpoint Size: {checkpoint_size_gb:.2f} GB")
    print(f"  - Checkpoint Frequency: {checkpoint_freq_min:.1f} minutes ({checkpoint_freq_s:.0f} seconds)")
    print(f"  - Write Time Overhead Percentage: {overhead_percentage:.2f} %")

    print("\nCalculation Process:")
    print("  1. Calculate Acceptable Stall Time:")
    print(f"     Formula: Checkpoint Frequency (s) × Write Time Ratio")
    print(f"     Calculation: {checkpoint_freq_s:.0f} s × {overhead_ratio:.4f} = {stall_time_s:.2f} seconds")

    print("\n  2. Calculate Required Write Bandwidth:")
    print(f"     Formula: Checkpoint Size (GB) ÷ Acceptable Stall Time (s)")
    print(f"     Calculation: {checkpoint_size_gb:.2f} GB ÷ {stall_time_s:.2f} s")
    
    print("=" * 60)
    print(f"  >>>[Required Sustained Write Bandwidth for Storage System]: {write_bw_gbs:.2f} GB/s")
    print("=" * 60)

    print("\nArchitect Recommendations:")
    print("1.  This is a demanding requirement for storage systems as it requires [sustained] bandwidth over specified time.")
    print("2.  When selecting storage solutions, focus on [large file sustained write] performance metrics, not peak or random write performance.")
    print("3.  For large model training, high-performance parallel file systems (like Lustre, GPFS) or all-flash NVMe storage solutions are typically needed.")

if __name__ == "__main__":
    calculate_write_bandwidth()
