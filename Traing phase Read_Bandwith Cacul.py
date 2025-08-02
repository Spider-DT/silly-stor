# -*- coding: utf-8 -*-
def get_positive_float(prompt: str) -> float:
    """Helper function to get a positive float from user input."""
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
    """Helper function to get a positive integer from user input."""
    while True:
        try:
            value = int(input(prompt))
            if value > 0:
                return value
            else:
                print("Error: Please enter an integer greater than zero.")
        except ValueError:
            print("Error: Invalid input, please enter an integer.")
def calculate_read_bandwidth():
    """
    Main function to calculate the required read bandwidth based on target GPU utilization.
    """
    print("=" * 60)
    print("AI Training Cluster Read Bandwidth Analysis Model")
    print("=" * 60)
    print("This tool will derive the storage system throughput requirements based on your target GPU utilization.")
    print("-" * 60)
    # --- Step 1: Gather hardware and training parameters ---
    print("\n[Step 1: Input hardware and training parameters]")
    num_gpus = get_positive_integer("Enter the total number of GPUs participating in data parallelism: ")
    # --- New section for Batch Size calculation ---
    print("\n--- Parameter: Batch Size per GPU ---")
    print("You can directly input a known value, or use guided mode to estimate based on memory and model size.")
    mode = ""
    while mode not in ['1', '2']:
        mode = input("Please select mode (1: Direct input, 2: Guided estimation): ")
    batch_size_per_gpu = 0
    if mode == '1':
        batch_size_per_gpu = get_positive_integer("Enter the Batch Size per GPU: ")
    else:
        print("\n--- Guided Estimation Mode ---")
        print("This mode will estimate the physical Batch Size limit based on memory constraints.")
        print("\n Common AI training GPU memory reference:")
        print("  - NVIDIA H100/H800: 80 GB")
        print("  - NVIDIA A100/A800: 80 GB / 40 GB")
        print("  - NVIDIA RTX 4090:  24 GB")
        gpu_vram_gb = get_positive_float("Enter the GPU memory size (GB): ")
        model_params_b = get_positive_float("Enter the model parameter count (B, billions, e.g.: 70 for 70B): ")
        print("\nNext, please select the training configuration to determine 'bytes per parameter':")
        print("  1. Mixed Precision Training (Mixed Precision with AdamW): Most common, about 16 bytes/parameter.")
        print("     (Composition: 2B parameter + 2B gradient + 8B optimizer state + 4B parameter copy)")
        print("  2. FP32 Training (Full FP32 with AdamW): Higher precision but higher memory usage, about 20 bytes/parameter.")
        print("     (Composition: 4B parameter + 4B gradient + 8B optimizer state + 4B parameter copy)")
        print("  3. Custom")
        config_choice = ""
        multiplier = 16.0
        while config_choice not in ['1', '2', '3']:
            config_choice = input("Select configuration (1, 2, or 3): ")
        if config_choice == '1':
            multiplier = 16.0
        elif config_choice == '2':
            multiplier = 20.0
        elif config_choice == '3':
            multiplier = get_positive_float("Enter custom bytes per parameter: ")
        # Calculate model state memory
        model_memory_gb = model_params_b * multiplier
        print("\nCalculation formula: Model state memory(GB) = Model parameters(B) × Bytes per parameter")
        print(f"          {model_memory_gb:.2f} GB = {model_params_b:.2f} B × {multiplier}")
        # Check if sharding is necessary
        if model_memory_gb > gpu_vram_gb:
            print("\nNote: Model state is larger than single GPU memory, must use ZeRO/FSDP or other sharding techniques.")
            print("The following calculation will be based on the model state being evenly sharded across all GPUs.")
            model_memory_gb = model_memory_gb / num_gpus
            print(f"After sharding across {num_gpus} GPUs, each GPU uses approximately {model_memory_gb:.2f} GB.")
        if model_memory_gb >= gpu_vram_gb:
            print(f"\nError: Even after sharding, the model state ({model_memory_gb:.2f} GB) is still greater than or equal to single GPU memory ({gpu_vram_gb:.2f} GB).")
            print("Please increase the number of GPUs or use more aggressive memory optimization techniques. Cannot continue calculating Batch Size.")
            return 
        remaining_vram_gb = gpu_vram_gb - model_memory_gb
        print(f"Remaining memory approximately {remaining_vram_gb:.2f} GB, available for activations, etc.")
        print("\nNext step, need to estimate the activation size for a single sample.")
        print("--- Estimation Guide: Activation Size per Sample ---")
        print("This is the size of intermediate data generated in GPU memory when the model processes a single sample, not equal to the sample size on disk.")
        print("Reference values:")
        print("  - Large Language Models (LLM, sequence length 4096):")
        print("    -   7B model: ~1000-2000 MB (1-2 GB)")
        print("    -  13B model: ~2000-4000 MB (2-4 GB)")
        print("    -  70B model: ~8000-12000 MB (8-12 GB)")
        print("  - Computer Vision (CV):")
        print("    - ResNet50 (224x224): ~50-100 MB")
        print("    - ViT-L (high resolution): ~200-500 MB")
        print("Tip: The most accurate method is to use a Profiler to measure with Batch Size 1.")
        activation_size_mb = get_positive_float("Enter the estimated activation size per sample (MB): ")
        # Calculate theoretical max batch size
        if activation_size_mb > 0:
            max_batch_size = (remaining_vram_gb * 1024) / activation_size_mb
            print(f"\nTheoretically, the maximum possible Batch Size is approximately: {max_batch_size:.1f}")
            print("It's recommended to choose a value slightly smaller than this, and preferably a power of 2 or multiple of 8, for stability and hardware performance.")
            batch_size_per_gpu = get_positive_integer("Enter your final decided Batch Size per GPU: ")
    print("-" * 60)
    print("\n[Continue entering remaining parameters]")
    print("\n--- Estimation Guide: Average Sample Size ---")
    print("This is the average size of data samples on disk, which determines the I/O pressure to the server.")
    print("Reference values:")
    print("  - Images (JPEG, high quality):")
    print("    - 224x224: ~0.02-0.05 MB (20-50 KB)")
    print("    - 1024x1024: ~0.2-0.5 MB (200-500 KB)")
    print("  - Text (JSONL, UTF-8):")
    print("    - 2048 Tokens: ~0.004-0.008 MB (4-8 KB)")
    print("Tip: Strongly recommended to calculate the exact value directly from your dataset.")
    print("      (Method: Total dataset size / Total number of samples)")
    sample_size_mb = get_positive_float("Enter the average size per data sample (MB): ")
    print("\nKey parameter: Pure computation time per Step (ms)")
    print("Tip: This is the most critical input. Can be obtained by running a profiler (like NVIDIA nsys) on a single machine.")
    time_compute_ms = get_positive_float("Enter the pure computation time per Step (milliseconds, ms): ")
    time_compute_s = time_compute_ms / 1000.0  # Convert to seconds
    # --- Step 2: Get target GPU utilization ---
    print("\n[Step 2: Enter desired GPU utilization]")
    target_utilization = 0.0
    while not (0 < target_utilization <= 100):
        target_utilization = get_positive_float("Enter the desired GPU utilization (e.g.: 80, 90): ")
        if not (0 < target_utilization <= 100):
            print("Error: Utilization must be between 0 and 100.")
    target_utilization_ratio = target_utilization / 100.0
    print("-" * 60)
    # --- Step 3: Calculation ---
    print("\n[Step 3: Result Analysis]")
    # Calculate the total allowed time per step to achieve the target utilization
    if target_utilization_ratio == 1.0:
        total_time_per_step_s = time_compute_s
    else:
        total_time_per_step_s = time_compute_s / target_utilization_ratio
    # Calculate the required bandwidth per GPU
    data_per_step_mb = batch_size_per_gpu * sample_size_mb
    required_bw_per_gpu_mbs = data_per_step_mb / total_time_per_step_s
    # Calculate total required bandwidth for the cluster
    total_required_bw_mbs = required_bw_per_gpu_mbs * num_gpus
    total_required_bw_gbs = total_required_bw_mbs / 1024 # Convert to GB/s
    print(f"To achieve {target_utilization}% GPU utilization, analysis is as follows:")
    print(f"  - Pure computation time per Step: {time_compute_ms:.2f} ms")
    print(f"  - Total allowed Step duration: {total_time_per_step_s * 1000:.2f} ms")
    print(f"    (Of which, maximum allowed I/O wait time is {(total_time_per_step_s - time_compute_s) * 1000:.2f} ms)")
    print("\n--- Bandwidth Requirements ---")
    print(f"  - Minimum read bandwidth required per GPU: {required_bw_per_gpu_mbs:.2f} MB/s")
    print("=" * 60)
    print(f"  >>>【Total read bandwidth required for the storage system】: {total_required_bw_gbs:.2f} GB/s")
    print("=" * 60)
    print("\nCost-benefit analysis suggestions:")
    print("1. Use this calculation result as a baseline for storage selection.")
    print("2. Consider the buffering effect of data preprocessing (CPU bottleneck) and caching layers (like local NVMe) on actual bandwidth requirements.")
    print("3. Try inputting 90% or 95% utilization to observe the bandwidth requirement growth curve, to evaluate whether paying for the last few percentage points of utilization is worthwhile.")
if __name__ == "__main__":
    calculate_read_bandwidth()
