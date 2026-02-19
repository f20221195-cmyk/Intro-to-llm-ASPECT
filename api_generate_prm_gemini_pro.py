import os
import json
import google.generativeai as genai

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_DIR = "dataset"
MODEL_NAME = "models/gemini-2.5-flash"
MAX_SAMPLES = 5

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel(MODEL_NAME)


# ==========================================================
# CLEAN RESPONSE (Remove Markdown Wrapping)
# ==========================================================

def clean_response(text):
    """
    Remove markdown code fences if Gemini adds them.
    """
    if text is None:
        return ""

    text = text.strip()

    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]  # remove first ```
        if lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    return text


# ==========================================================
# PROMPT BUILDER (PURE GENERATION MODE)
# ==========================================================

def build_prompt(modified_params):

    prompt = """
You are an expert in ASPECT geodynamics modeling.

Generate a complete, fully valid ASPECT .prm file.

The model must include and correctly apply the following parameters:
"""

    for param, value in modified_params.items():
        prompt += f"- {param} = {value}\n"

    prompt += """

Requirements:
- Output ONLY the full .prm file.
- Do NOT include explanations.
- Maintain proper ASPECT subsection syntax.
- Ensure the file is runnable by ASPECT.
- Include necessary geometry, material model, solver, and postprocess sections.
"""

    return prompt


# ==========================================================
# MAIN GENERATION LOOP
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

        print(f"\nProcessing {sample}")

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
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.2,
                    "max_output_tokens": 6000
                }
            )

            generated_prm = clean_response(response.text)

            # Save generated PRM
            with open(os.path.join(sample_path, "generated_by_llm.prm"),
                      "w",
                      encoding="utf-8") as f:
                f.write(generated_prm)

            print(f"✅ PRM generated successfully for {sample}")

        except Exception as e:
            print(f"❌ Error processing {sample}: {e}")

        processed += 1

    print("\n🚀 Finished generating PRMs for 5 samples using Gemini Pro.")


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    generate_for_5_samples()
