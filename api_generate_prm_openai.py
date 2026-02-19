import os
import json
from openai import OpenAI

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_DIR = "dataset"
MODEL_NAME = "gpt-4o-mini"
MAX_SAMPLES = 5   # Only process first 5 samples for testing

client = OpenAI()


# ==========================================================
# PROMPT BUILDER (Pure Generation Mode)
# ==========================================================

def build_prompt(modified_params):
    """
    Build a natural language prompt WITHOUT giving the original .prm.
    This properly evaluates LLM generation ability.
    """

    prompt = """
You are an expert in ASPECT geodynamics modeling.

Generate a complete and valid ASPECT .prm file.

The model should incorporate the following parameter values:
"""

    for param, value in modified_params.items():
        prompt += f"- {param} = {value}\n"

    prompt += """

Rules:
- Produce a fully valid ASPECT .prm file.
- Maintain correct subsection structure.
- Do not include explanations.
- Output only the .prm file content.
"""

    return prompt


# ==========================================================
# MAIN LOOP
# ==========================================================

def generate_for_5_samples():

    samples = sorted(os.listdir(DATASET_DIR))

    processed = 0

    for sample in samples:

        if processed >= MAX_SAMPLES:
            break

        sample_path = os.path.join(DATASET_DIR, sample)

        if not os.path.isdir(sample_path):
            continue

        print(f"Processing {sample}")

        # Load modified parameters
        with open(os.path.join(sample_path, "modified_parameters.json"),
                  "r",
                  encoding="utf-8") as f:
            modified_params = json.load(f)

        prompt = build_prompt(modified_params)

        # Save prompt
        with open(os.path.join(sample_path, "prompt.txt"),
                  "w",
                  encoding="utf-8") as f:
            f.write(prompt)

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": "You generate strictly valid ASPECT .prm files."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2,
                max_tokens=4000
            )

            generated_prm = response.choices[0].message.content

            # Save generated PRM
            with open(os.path.join(sample_path, "generated_by_llm.prm"),
                      "w",
                      encoding="utf-8") as f:
                f.write(generated_prm)

            print(f"✅ Generated PRM saved for {sample}")

        except Exception as e:
            print(f"❌ Error processing {sample}: {e}")

        processed += 1

    print("\n🚀 Finished generating PRMs for 5 samples.")


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    generate_for_5_samples()
