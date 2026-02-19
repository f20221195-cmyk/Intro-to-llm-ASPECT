import os
import random
import re
import math
import json
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_MODELS_DIR = "base_models"     # Folder containing 10 original .prm files
OUTPUT_DATASET_DIR = "dataset"      # Output folder
VARIATIONS_PER_MODEL = 50           # 10 models × 50 = 500 samples


# ==========================================================
# VARIATION RULES
# Only parameters that already exist in the .prm will be modified
# ==========================================================

VARIATION_RULES = {
    "End time": {
        "type": "log_uniform",
        "min": 1e6,
        "max": 1e8
    },
    "CFL number": {
        "type": "uniform",
        "min": 0.2,
        "max": 0.8
    },
    "Initial global refinement": {
        "type": "int",
        "min": 3,
        "max": 7
    },
    "Viscosity": {
        "type": "log_uniform",
        "min": 1e19,
        "max": 1e23
    },
    "Reference density": {
        "type": "uniform",
        "min": 2500,
        "max": 3500
    },
    "Thermal expansion coefficient": {
        "type": "log_uniform",
        "min": 1e-5,
        "max": 1e-4
    },
    # NOTE: Gravity magnitude in ASPECT is usually "set Magnitude"
    "Magnitude": {
        "type": "uniform",
        "min": 8.0,
        "max": 12.0
    }
}


# ==========================================================
# SAMPLING FUNCTIONS
# ==========================================================

def sample_value(rule):
    if rule["type"] == "uniform":
        return round(random.uniform(rule["min"], rule["max"]), 6)

    elif rule["type"] == "log_uniform":
        value = 10 ** random.uniform(
            math.log10(rule["min"]),
            math.log10(rule["max"])
        )
        return "{:.6e}".format(value)

    elif rule["type"] == "int":
        return random.randint(rule["min"], rule["max"])


# ==========================================================
# MODIFY PRM FILE
# ==========================================================

def modify_prm(prm_text):
    lines = prm_text.split("\n")
    modified_params = {}
    new_lines = []

    for line in lines:
        updated_line = line

        for param, rule in VARIATION_RULES.items():

            # Match lines like: set End time = ...
            pattern = rf"\bset\s+{re.escape(param)}\s*="

            if re.search(pattern, line):

                new_value = sample_value(rule)

                updated_line = re.sub(
                    r"=\s*.*",
                    f"= {new_value}",
                    line
                )

                modified_params[param] = new_value

        new_lines.append(updated_line)

    return "\n".join(new_lines), modified_params


# ==========================================================
# MAIN GENERATION LOOP
# ==========================================================

def generate_dataset():

    Path(OUTPUT_DATASET_DIR).mkdir(exist_ok=True)

    sample_counter = 1

    base_models = [f for f in os.listdir(BASE_MODELS_DIR) if f.endswith(".prm")]

    if not base_models:
        print("❌ No .prm files found in base_models directory.")
        return

    for base_model in base_models:

        base_path = os.path.join(BASE_MODELS_DIR, base_model)

        print(f"Processing base model: {base_model}")

        with open(base_path, "r", encoding="utf-8") as f:
            original_prm = f.read()

        for i in range(VARIATIONS_PER_MODEL):

            modified_prm, modified_params = modify_prm(original_prm)

            sample_folder = os.path.join(
                OUTPUT_DATASET_DIR,
                f"sample_{sample_counter:03d}"
            )

            Path(sample_folder).mkdir(exist_ok=True)

            # Save modified PRM
            with open(os.path.join(sample_folder, "ground_truth.prm"),
                      "w",
                      encoding="utf-8") as f:
                f.write(modified_prm)

            # Save parameter metadata
            with open(os.path.join(sample_folder, "modified_parameters.json"),
                      "w",
                      encoding="utf-8") as f:
                json.dump(modified_params, f, indent=2)

            sample_counter += 1

    print("\n✅ Dataset generation complete.")
    print(f"Total samples created: {sample_counter - 1}")


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    generate_dataset()
