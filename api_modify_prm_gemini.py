import os
import json
import google.generativeai as genai

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_DIR = "dataset"
MODEL_NAME = "models/gemini-2.5-flash"
MAX_SAMPLES = 5

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel(MODEL_NAME)


# ==========================================================
# CLEAN RESPONSE
# ==========================================================

def clean_response(text):
    if text is None:
        return ""

    text = text.strip()

    # Remove markdown fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    return text


# ==========================================================
# PROMPT BUILDER (TEMPLATE MODIFICATION)
# ==========================================================

def build_prompt(original_prm, modified_params):

    param_text = ""
    for k, v in modified_params.items():
        param_text += f"- {k} = {v}\n"

    prompt = f"""
You are an expert in ASPECT geodynamics modeling.

Below is a FULLY VALID and WORKING ASPECT .prm file.

Your task:
Modify ONLY the parameter values listed below.
Do NOT change structure.
Do NOT rename subsections.
Do NOT remove or add sections.
Do NOT change indentation.
Do NOT modify any other parameter.

PARAMETERS TO MODIFY:
{param_text}

Here is the original valid .prm file:

--------------------- START FILE ---------------------
{original_prm}
---------------------- END FILE ----------------------

Return ONLY the full modified .prm file.
Do not include explanations.
"""

    return prompt


# ==========================================================
# MAIN LOOP
# ==========================================================

def modify_5_samples():

    samples = sorted(os.listdir(DATASET_DIR))
    processed = 0

    for sample in samples:

        if processed >= MAX_SAMPLES:
            break

        sample_path = os.path.join(DATASET_DIR, sample)

        if not os.path.isdir(sample_path):
            continue

        print(f"\nProcessing {sample}")

        # Load original PRM
        with open(os.path.join(sample_path, "ground_truth.prm"),
                  "r",
                  encoding="utf-8") as f:
            original_prm = f.read()

        # Load modified parameters
        with open(os.path.join(sample_path, "modified_parameters.json"),
                  "r",
                  encoding="utf-8") as f:
            modified_params = json.load(f)

        prompt = build_prompt(original_prm, modified_params)

        try:
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.0,   # deterministic
                    "max_output_tokens": 8000
                }
            )

            modified_prm = clean_response(response.text)

            # Save with UNIX line endings
            with open(os.path.join(sample_path, "generated_by_llm.prm"),
                      "w",
                      encoding="utf-8",
                      newline="\n") as f:
                f.write(modified_prm.replace("\r\n", "\n"))

            print(f"✅ Modified PRM generated for {sample}")

        except Exception as e:
            print(f"❌ Error processing {sample}: {e}")

        processed += 1

    print("\n🚀 Finished modifying 5 samples using Gemini.")


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    modify_5_samples()