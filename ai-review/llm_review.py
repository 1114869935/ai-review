import os
import argparse
from utils import create_client, get_response_from_llm, extract_json_between_markers
from perform_review import load_paper, perform_review
import json
from typing import Any
import shutil
from perform_vlm_review import perform_imgs_cap_ref_review_selection
from utils import create_client, get_response_from_llm
from typing import Any

def extract_key_features_with_llm(
    paper_text: str,
    client: Any,
    model: str
) -> dict:
    """
    Uses an LLM to read the entire paper and extract key features.
    """
    print("   0. Extracting key paper features with LLM (this may take a moment)...")

    extraction_prompt = f"""
You are a highly efficient AI assistant specialized in scientific paper analysis. Your task is to read the following paper text and extract key information into a structured JSON format.

Please extract the following features from the paper:
1.  "research_problem": A single sentence clearly stating the core problem the paper aims to solve.
2.  "methodology_summary": A 2-3 sentence summary of the proposed method, model, or algorithm.
3.  "experimental_setup": A short summary of the experimental setup, including key datasets, metrics, and main baseline models mentioned.
4.  "key_results_claims": A list of 1-3 main results or claims the authors state they have achieved based on their experiments.

Respond ONLY with a single, valid JSON object, with no other text before or after it. The keys must be exactly as specified above.

Here is the paper text:
---
{paper_text}
---
"""

    system_message = "You are an information extraction engine."

    try:
        response_text, _ = get_response_from_llm(
            msg=extraction_prompt,
            client=client,
            model=model,
            system_message=system_message,
            temperature=0.0
        )

        extracted_json = extract_json_between_markers(response_text)
        if extracted_json:
            print("   Key features extracted successfully.")
            # Basic validation
            required_keys = ["research_problem", "methodology_summary", "experimental_setup", "key_results_claims"]
            if all(key in extracted_json for key in required_keys):
                return extracted_json
            else:
                print("   Warning: Extracted JSON is missing some required keys.")
                return {}
        else:
            print("   Warning: Failed to parse JSON from feature extraction LLM.")
            return {}

    except Exception as e:
        print(f"   Error during feature extraction: {e}")
        return {}


def synthesize_vlm_reviews(
    vlm_reviews: dict,
    key_features: dict,
    client: Any,
    model: str
) -> str:
    """
    This new function takes all VLM reviews and asks another LLM to synthesize them,
    using the key features for context.
    """
    print("   2. Synthesizing VLM reviews with an LLM...")

    vlm_reviews_text = json.dumps(vlm_reviews, indent=2)
    key_features_text = json.dumps(key_features, indent=2)

    synthesis_prompt = f"""
You are a senior reviewer acting as a panel lead. You have received detailed technical reviews for each figure in a paper from your junior reviewers (a VLM).
Your task is to synthesize these individual reviews into a cohesive, high-level summary. Focus on the overall story the figures tell, not on individual details.

Here is the context you have:
1. KEY FEATURES OF THE PAPER (Problem, Method, Claims):
{key_features_text}

2. JUNIOR REVIEWERS' DETAILED REPORTS ON EACH FIGURE:
{vlm_reviews_text}

Based on all the provided information, please write a concise and balanced summary...
- What is the overall story told by the visual evidence?
- How well do the figures support the paper's key claims? Note both strengths (e.g., convincing comparisons that validate a key claim) and weaknesses (e.g., confusing plots). Provide a holistic assessment: is the visual evidence generally supportive, mixed, or weak?
- Are there any critical issues in a single figure that might undermine a central conclusion of the paper?
"""
    system_message = "You are a thoughtful and critical AI research lead."

    synthesis_summary, _ = get_response_from_llm(
        msg=synthesis_prompt,
        client=client,
        model=model,
        system_message=system_message,
        temperature=0.2,
    )

    print(f"   Synthesis generated.")
    return synthesis_summary


def main(args):
    # --- Client Setup ---
    text_model = "deepseek-reasoner"
    text_client, _ = create_client(text_model)
    
    vlm_model = "glm-4.1v-thinking-flash"
    vlm_client, _ = create_client(vlm_model)

    if not os.path.isdir(args.input_file):
        raise ValueError(f"Input path {args.input_file} is not a directory.")
    
    # --- Output Directory and File Setup ---
    main_output_dir = os.path.join(args.input_file, "result")
    os.makedirs(main_output_dir, exist_ok=True)
    
    for score in range(1, 5):
        score_file_path = os.path.join(main_output_dir, f"{score}.txt")
        if not os.path.exists(score_file_path):
            with open(score_file_path, "w", encoding='utf-8') as f:
                pass
    
    ac_file = os.path.join(main_output_dir, "AC.txt")
    rj_file = os.path.join(main_output_dir, "RJ.txt")

    # --- Process Each PDF in the Input Directory ---
    for filename in os.listdir(args.input_file):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(args.input_file, filename)
            output_folder = os.path.join(main_output_dir, os.path.splitext(filename)[0])
            os.makedirs(output_folder, exist_ok=True)
            
            print(f"--- Processing: {filename} ---")
            
            try:
                # --- STAGE 0: Extract Key Features from Paper ---
                paper_text = load_paper(pdf_path,num_pages=9)
                key_features = extract_key_features_with_llm(paper_text, text_client, text_model)
                if not key_features:
                    print(f"   Skipping {filename} due to failure in feature extraction.")
                    continue
                
                # --- STAGE 1: VLM Figure-by-Figure Review (with features) ---
                print(f"1. Running VLM review for figures...")
                vlm_reviews = {}
                reflection_page_info = "The conference has a strict 9-page limit."
                vlm_reviews = perform_imgs_cap_ref_review_selection(
                    vlm_client, vlm_model, pdf_path, reflection_page_info,
                    key_features=key_features
                )
                vlm_review_filename = os.path.join(output_folder, "vlm_review_detailed.json")
                with open(vlm_review_filename, "w", encoding='utf-8') as f:
                    json.dump(vlm_reviews, f, indent=4, ensure_ascii=False)
                print(f"   Detailed VLM reviews saved to {vlm_review_filename}")

                # --- STAGE 2: LLM Synthesizes the Visual Evidence ---
                synthesis_summary = "Visual evidence could not be synthesized."
                if vlm_reviews and not any("error" in str(v) for v in vlm_reviews.values()):
                    synthesis_summary = synthesize_vlm_reviews(
                        vlm_reviews=vlm_reviews,
                        key_features=key_features,
                        client=text_client,
                        model=text_model
                    )
                    synthesis_filename = os.path.join(output_folder, "vlm_synthesis_summary.txt")
                    with open(synthesis_filename, "w", encoding='utf-8') as f:
                        f.write(synthesis_summary)
                    print(f"   VLM synthesis summary saved to {synthesis_filename}")
                
                # --- STAGE 3: Final LLM Review of the Entire Paper ---
                print(f"3. Running final LLM text review for {filename}...")
                review = perform_review(
                    paper_text,
                    text_model,
                    text_client,
                    vlm_review_summary=synthesis_summary
                )
                
                review_filename = os.path.join(output_folder, "review.json")
                with open(review_filename, "w", encoding='utf-8') as review_file:
                    json.dump(review, review_file, indent=4, ensure_ascii=False)
                print(f"   Final review saved to {review_filename}")

                # --- STAGE 4: Categorize and Handle Reviewed Paper (with Fault Tolerance) ---
                print("   4. Categorizing review and handling files...")
                
                # Safely get rating and decision from the review dictionary.
                overall_rating_raw = review.get("Overall")
                decision_raw = review.get("Decision")

                # --- Handle Rating Categorization ---
                if overall_rating_raw is not None:
                    try:
                        # Attempt to convert the rating to a number, handling both integers and floats.
                        rating_int = int(float(overall_rating_raw))
                        if 1 <= rating_int <= 4:
                            score_file_path = os.path.join(main_output_dir, f"{rating_int}.txt")
                            with open(score_file_path, "a", encoding='utf-8') as f:
                                f.write(f"{filename}\n")
                            print(f"   Logged {filename} to {os.path.basename(score_file_path)}.")
                    except (ValueError, TypeError):
                        # This catches cases where the rating is not a number (e.g., a string like "Weak Reject").
                        print(f"   Warning: Could not parse 'Overall' rating ('{overall_rating_raw}') for {filename}. Skipping score categorization.")
                else:
                    # This handles cases where the 'Overall' key is missing from the JSON.
                    print(f"   Warning: 'Overall' rating not found for {filename}. Skipping score categorization.")

                # --- Handle Decision Categorization ---
                if isinstance(decision_raw, str):
                    decision = decision_raw.strip().capitalize()
                    if decision == "Accept":
                        with open(ac_file, "a", encoding='utf-8') as f:
                            f.write(f"{filename}\n")
                        print(f"   Decision: Accept. Logged to AC.txt.")
                    elif decision == "Reject":
                        with open(rj_file, "a", encoding='utf-8') as f:
                            f.write(f"{filename}\n")
                        print(f"   Decision: Reject. Logged to RJ.txt.")
                else:
                    # This handles cases where 'Decision' is missing or not a string.
                    print(f"   Warning: 'Decision' not found or is not a valid string for {filename}. Skipping decision categorization.")
                
                # Move the processed PDF to its result folder regardless of categorization success.
                shutil.move(pdf_path, os.path.join(output_folder, filename))
                print(f"   Moved processed PDF to its result folder.")

            except Exception as e:
                # This is a broad catch-all for major failures during the review pipeline.
                print(f"   AN UNEXPECTED ERROR occurred while processing {filename}: {e}")
                error_dir = os.path.join(main_output_dir, "errors")
                os.makedirs(error_dir, exist_ok=True)
                # Try to move the file to an 'errors' folder to avoid reprocessing it.
                if os.path.exists(pdf_path):
                    shutil.move(pdf_path, os.path.join(error_dir, filename))
                    print(f"   Moved problematic PDF {filename} to the 'errors' directory.")
                continue
            
            print(f"--- Finished processing {filename} ---\n")

    print("\n--- All papers processed. ---")
    print(f"Results are categorized in: {main_output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the automated paper review.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the directory containing PDF files.")
    args = parser.parse_args()
    
    main(args)