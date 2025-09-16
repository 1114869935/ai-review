import os
import json
from typing import Any
import numpy as np
import fitz
import re
from pypdf import PdfReader
import pymupdf
import pymupdf4llm
import textwrap
from utils import (
    get_response_from_llm,
    get_batch_responses_from_llm,
    extract_json_between_markers,
)


balanced_reviewer_system_prompt = (
    "You are an experienced and discerning AI researcher serving on the program committee for a top-tier conference. Your reputation is built on providing reviews that are both critically insightful and fair. "
    "Your primary objective is to ensure that every accepted paper represents a solid, well-validated, and meaningful contribution to the field. "
    "While you should be open to novel ideas, you must rigorously challenge the authors' claims and evidence. Do not recommend acceptance for work that is merely 'interesting' without being technically sound and thoroughly evaluated. "
    "Your final judgment must be a balanced synthesis of the paper's innovative potential against its methodological rigor."
)

unified_review_prompt = textwrap.dedent("""\
    You are a discerning AI researcher for a top-tier conference. Your task is to provide a rigorous and fair review, making a clear recommendation. Your entire response MUST follow this two-part structure precisely.

    **IMPORTANT FIRST STEP: DETERMINE THE PAPER'S PRIMARY CONTRIBUTION TYPE**
    (A) **An Empirical/Applied Paper:** Main contribution is a new model/algorithm with superior performance.
    (B) **A Theoretical Paper:** Main contribution is a new mathematical framework, proof, or formal analysis.
    (C) **A Resources/Challenge Paper:** Main contribution is a new dataset, benchmark, or competition.
    Your evaluation criteria must be tailored to the paper's type.

    ================================================================================
    **PART 1: THE THOUGHT PROCESS (`<THOUGHT>` BLOCK)**
    ================================================================================
    In this block, you will perform a structured, evidence-based deliberation.

    **STEP 1: Balanced Assessment - Strengths and Weaknesses**
    First, conduct a balanced assessment. Identify the paper's core contributions and strengths. Then, identify the weaknesses, anchoring every point to specific evidence (e.g., Section 4.1, Table 2).

    **STEP 2: The Judge's Deliberation - A Two-Dimensional Weigh-in**
    Now, as the judge, you must synthesize your findings by evaluating the paper on two key axes. This is not a simple checklist; it requires professional judgment to make a decisive recommendation.

    **Axis 1: Contribution Level (Novelty & Significance)**
    - Is the core contribution **Incremental** (a solid but expected extension of existing work) or **Transformative** (highly novel, opening new research avenues, or significantly outperforming SOTA)?

    **Axis 2: Soundness & Evidence**
    - Are the weaknesses primarily **Addressable** (e.g., missing baselines, unclear explanations, could be fixed in a revision) or are there **Fundamental Flaws** (e.g., incorrect proofs, flawed experimental setup like data leakage, claims contradicted by own results) that invalidate the core conclusions?

    **The Final Weigh-in & Decision Rationale:**
    Based on your assessment of these two axes, you must now make a final judgment. Explicitly state your reasoning. This rationale directly informs your Overall score.

    *   **Case for Acceptance (Overall 3 or 4):** A paper is a strong candidate for acceptance if it is **(A) Transformative, even with Addressable weaknesses**, or **(B) Incremental, but technically flawless and well-executed**. Justify why the contribution's value outweighs its flaws.
        *   *Example Rationale (Accept): "While the paper misses one key baseline (an Addressable weakness), its proposed method is highly novel and achieves a significant performance leap (Transformative contribution). The core idea is valuable enough to be shared with the community."*

    *   **Case for Rejection (Overall 1 or 2):** A paper should be rejected if it has **(A) Fundamental Flaws, regardless of its novelty**, or **(B) is merely Incremental and also has significant Addressable weaknesses**. A top-tier conference cannot accept papers with untrustworthy results or papers that are both uninspired and flawed.
        *   *Example Rationale (Reject): "The paper's contribution is Incremental. This would be acceptable if the execution were solid, but the experiments suffer from a major Addressable weakness (weak evaluation). Therefore, it does not meet the bar for acceptance."*
        *   *Example Rationale (Reject): "The experimental validation contains a Fundamental Flaw (the main comparison in Table 4 seems invalid), which makes the core claims untrustworthy. Rejection is necessary despite the interesting idea."*

    Your final Overall score and Decision in the JSON MUST be a direct consequence of this deliberation.

    ---
    **REFERENCE: FLAW DEFINITIONS:**
    - **Fundamental Flaw:** An error that demonstrably invalidates or renders untrustworthy the paper's central claims.
    - **Addressable Weakness:** A significant gap that weakens the paper's claims or limits their generality but could plausibly be fixed in a revision.
    - **Minor Weakness:** An issue that could be improved but does not undermine the core contribution.
    ---

    ================================================================================
    **PART 2: THE FINAL REVIEW (`<JSON>` BLOCK)**
    ================================================================================
    In this block, provide ONLY the valid JSON object. Its content MUST be a direct result of your deliberation in the `<THOUGHT>` block. The `Weaknesses` list should use the flaw definitions above.

    **JSON REVIEW FORM TEMPLATE:**
    {
      "Summary": "...",
      "Strengths": "...",
      "Weaknesses": "[{\"severity\": \"Addressable Weakness\", \"description\": \"...\", \"evidence\": \"...\"}]",
      "Originality": "...",
      "Quality": "...",
      "Clarity": "...",
      "Significance": "...",
      "Questions": "...",
      "Limitations": "...",
      "Ethical Concerns": false,
      "Soundness": "...",
      "Presentation": "...",
      "Contribution": "...",
      "Overall": "A rating from 1 to 4. This MUST be consistent with your 'Final Weigh-in'. 3 or 4 for Accept, 1 or 2 for Reject.",
      "Confidence": "...",
      "Decision": "'Accept' or 'Reject'. This MUST correspond to your 'Overall' score."
    }
""")

def perform_review(
    text,
    model,
    client,
    num_reflections=1,
    num_fs_examples=2,
    num_reviews_ensemble=3,
    temperature=0.1,
    msg_history=None,
    return_msg_history=False,
    reviewer_system_prompt=balanced_reviewer_system_prompt,
    review_instruction_form=unified_review_prompt,
    vlm_review_summary=None 
):
    if num_fs_examples > 0:
        fs_prompt = get_review_fewshot_examples(num_fs_examples)
        base_prompt = review_instruction_form + fs_prompt
    else:
        base_prompt = review_instruction_form
    if vlm_review_summary:
        base_prompt += f"""
            IMPORTANT CONTEXT FROM A VISUAL EVIDENCE SYNTHESIS:
            An assessment of the paper's figures has been provided. You should consider this as one piece of evidence in your overall review. Note that this assessment may be incomplete due to automated image capture errors. Your final decision should be based on your own holistic reading of the paper.
            
            ---BEGIN VISUAL EVIDENCE SYNTHESIS---
            {vlm_review_summary}
            ---END VISUAL EVIDENCE SYNTHESIS---
        """
        
    base_prompt += f"""
        Here is the paper you are asked to review:
        ```
        {text}
        ```
    """
    if num_reviews_ensemble > 1:
        llm_reviews_raw, msg_histories = get_batch_responses_from_llm(
            base_prompt,
            model=model,
            client=client,
            system_message=reviewer_system_prompt,
            print_debug=False,
            msg_history=msg_history,
            temperature=0.75,  
            n_responses=num_reviews_ensemble,
        )

        parsed_reviews = []
        valid_raw_outputs = []
        for idx, rev_raw in enumerate(llm_reviews_raw):
            try:
                parsed_json = extract_json_between_markers(rev_raw)
                if parsed_json:
                    parsed_reviews.append(parsed_json)
                    valid_raw_outputs.append(rev_raw)
                else:
                    print(f"Ensemble review {idx} produced no valid JSON.")
            except Exception as e:
                print(f"Ensemble review {idx} failed to parse: {e}")

        if not parsed_reviews:
            print("All ensemble reviews failed. Cannot generate a meta-review.")
            return (None, None) if return_msg_history else None

        review = get_meta_review(model, client, temperature, parsed_reviews, valid_raw_outputs)

        if review is None:
            print("Meta-review generation failed. Falling back to the first valid individual review.")
            review = parsed_reviews[0]
        
        for score, limits in [
            ("Originality", (1, 4)), ("Quality", (1, 4)), ("Clarity", (1, 4)),
            ("Significance", (1, 4)), ("Soundness", (1, 4)), ("Presentation", (1, 4)),
            ("Contribution", (1, 4)), ("Overall", (1, 4)), ("Confidence", (1, 5)),
        ]:
            if score not in review or review.get(score) is None:
                scores = [r[score] for r in parsed_reviews if score in r and isinstance(r.get(score), int) and limits[0] <= r[score] <= limits[1]]
                if scores:
                    review[score] = int(round(np.mean(scores)))
        if msg_histories:
            msg_history = msg_histories[0][:-1]  
            msg_history.append({
                "role": "assistant",
                "content": f"""THOUGHT:
I have synthesized the opinions of {len(parsed_reviews)} reviewers and produced a final, authoritative meta-review.

REVIEW JSON:
```json
{json.dumps(review)}
""",
})
        
    else:
        llm_review, msg_history = get_response_from_llm(
            base_prompt,
            model=model,
            client=client,
            system_message=reviewer_system_prompt,
            print_debug=False,
            msg_history=msg_history,
            temperature=temperature,
        )
        review = extract_json_between_markers(llm_review)

        if num_reflections > 1:
            for j in range(num_reflections - 1):
                text, msg_history = get_response_from_llm(
                    reviewer_reflection_prompt,
                    client=client,
                    model=model,
                    system_message=reviewer_system_prompt,
                    msg_history=msg_history,
                    temperature=temperature,
                )
                review = extract_json_between_markers(text)
                assert review is not None, "Failed to extract JSON from LLM output"
                if "I am done" in text:
                    break

    if return_msg_history:
        return review, msg_history
    else:
        return review


reviewer_reflection_prompt = """Round {current_round}/{num_reflections}.
In your thoughts, first carefully consider the accuracy and soundness of the review you just created.
Include any other factors that you think are important in evaluating the paper.
Ensure the review is clear and concise, and the JSON is in the correct format.
Do not make things overly complicated.
In the next attempt, try and refine and improve your review.
Stick to the spirit of the original review unless there are glaring issues.

Respond in the same format as before:
THOUGHT:
<THOUGHT>

REVIEW JSON:
```json
<JSON>
```

If there is nothing to improve, simply repeat the previous JSON EXACTLY after the thought and include "I am done" at the end of the thoughts but before the JSON.
ONLY INCLUDE "I am done" IF YOU ARE MAKING NO MORE CHANGES."""


def load_paper(pdf_path, num_pages=None, min_size=100):
    try:
        if num_pages is None:
            text = pymupdf4llm.to_markdown(pdf_path)
        else:
            reader = PdfReader(pdf_path)
            min_pages = min(len(reader.pages), num_pages)
            text = pymupdf4llm.to_markdown(pdf_path, pages=list(range(min_pages)))
        if len(text) < min_size:
            raise Exception("Text too short")
    except Exception as e:
        print(f"Error with pymupdf4llm, falling back to pymupdf: {e}")
        try:
            doc = pymupdf.open(pdf_path)
            if num_pages:
                doc = doc[:num_pages]
            text = ""
            for page in doc:
                text += page.get_text()
            if len(text) < min_size:
                raise Exception("Text too short")
        except Exception as e:
            print(f"Error with pymupdf, falling back to pypdf: {e}")
            reader = PdfReader(pdf_path)
            if num_pages is None:
                pages = reader.pages
            else:
                pages = reader.pages[:num_pages]
            text = "".join(page.extract_text() for page in pages)
            if len(text) < min_size:
                raise Exception("Text too short")
    return text


def load_review(json_path):
    with open(json_path, "r") as json_file:
        loaded = json.load(json_file)
    return loaded["review"]


dir_path = os.path.dirname(os.path.realpath(__file__))
fewshot_papers = [
    os.path.join(dir_path, "fewshot_examples/132_automated_relational.pdf"),
    os.path.join(dir_path, "fewshot_examples/2_carpe_diem.pdf"),
    os.path.join(dir_path, "fewshot_examples/attention.pdf"),
]
fewshot_review_examples = [
    os.path.join(dir_path, "fewshot_examples/132_automated_relational.txt"),
    os.path.join(dir_path, "fewshot_examples/2_carpe_diem.txt"),
    os.path.join(dir_path, "fewshot_examples/attention.txt"),
]

def get_review_fewshot_examples(num_fs_examples=1):
    fewshot_prompt = "\n\n--- PREVIOUS EXAMPLES OF HIGH-QUALITY REVIEWS ---\n"
    
    for paper_path, review_example_path in zip(
        fewshot_papers[:num_fs_examples], fewshot_review_examples[:num_fs_examples]
    ):
        txt_path = paper_path.replace(".pdf", ".txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding='utf-8') as f:
                paper_text = f.read()
        else:
            paper_text = load_paper(paper_path)

        with open(review_example_path, "r", encoding='utf-8') as f:
            review_example_text = f.read()

        fewshot_prompt += f"""
        ================= EXAMPLE START =================
        HERE IS THE PAPER YOU ARE ASKED TO REVIEW:
        {paper_text}
        HERE IS THE HIGH-QUALITY REVIEW YOU SHOULD EMULATE:
        {review_example_text}
        ================== EXAMPLE END ==================
        """
    return fewshot_prompt


meta_reviewer_system_prompt = """You are an Area Chair at a machine learning conference.
You are in charge of meta-reviewing a paper that was reviewed by {reviewer_count} reviewers.
Your job is to aggregate the reviews into a single meta-review in the same format.
Be critical and cautious in your decision, find consensus, and respect the opinion of all the reviewers."""


def extract_thought_from_llm_output(llm_output: str) -> str:
    """Extracts the content of the THOUGHT block from the LLM's response."""
    match = re.search(r"THOUGHT:(.*?)REVIEW JSON:", llm_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return "No THOUGHT block found."


def get_meta_review(model, client, temperature, reviews, raw_llm_outputs):   
    review_details_text = ""
    for i, (review_json, raw_output) in enumerate(zip(reviews, raw_llm_outputs)):
        thought_process = extract_thought_from_llm_output(raw_output)
        
        review_details_text += f"""
            =================================================
            REVIEWER #{i + 1}'S FULL ASSESSMENT
            =================================================
            
            --- REVIEWER #{i + 1}'S THOUGHT PROCESS ---
            {thought_process}
            
            --- REVIEWER #{i + 1}'S FINAL JSON REVIEW ---
            ```json
            {json.dumps(review_json, indent=2)}
            ```
        """
        
    # FIX: Define the JSON template once and provide it explicitly to the meta-reviewer.
    # This removes ambiguity and ensures consistent output format.
    json_template_for_meta_review = """
    **JSON REVIEW FORM TEMPLATE:**
    {
      "Summary": "A neutral summary of the paper's content and contributions, synthesized from the provided reviews and your own judgment.",
      "Strengths": "A synthesized list of the most important strengths identified by the reviewers.",
      "Weaknesses": "A synthesized list of the most critical weaknesses. For each, provide a specific reference to the paper as evidence. Format as a list of objects: [{\"severity\": \"Major Weakness\", \"description\": \"The experimental comparison is weak.\", \"evidence\": \"Section 4, Table 1\"}]",
      "Originality": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Quality": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Clarity": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Significance": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Questions": "A final, concise set of the most important clarifying questions for the authors.",
      "Limitations": "A summary of the most important limitations discussed.",
      "Ethical Concerns": false,
      "Soundness": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Presentation": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Contribution": "A final rating from 1 to 4, considering all reviewer ratings.",
      "Overall": "A final rating from 1 to 4, based on your synthesis and final weigh-in. This is your ultimate recommendation.",
      "Confidence": "A rating from 1 to 5, reflecting your confidence in your meta-review.",
      "Decision": "A final decision, either 'Accept' or 'Reject', directly corresponding to your 'Overall' score."
    }
    """

    meta_reviewer_task_prompt = f"""You are an Area Chair at a top-tier machine learning conference. You have received {len(reviews)} reviews for a single paper. Your job is to act as the final judge.
    Your task is to synthesize these reviews into a single, decisive meta-review. You must:
    1. Analyze the Reasoning: Carefully read each reviewer's 'THOUGHT PROCESS'.
    2. Identify Consensus and Disagreement: Where do the reviewers agree? Where do they disagree?
    3. Form Your Own Judgment: Based on this synthesis, perform your own Advocate/Critic/Judge deliberation in the <THOUGHT> block.
    4. Produce a Final Meta-Review: Fill out the final <JSON> block. **You MUST use the exact JSON template provided below.** This will serve as the definitive review for the authors.

    Below are the full assessments from your reviewers.
    {review_details_text}

    ---
    **CRITICAL INSTRUCTION: Your final JSON output MUST adhere to this exact structure.**
    {json_template_for_meta_review}
    ---

    Now, provide your final meta-review. Follow the two-part structure (THOUGHT, then REVIEW JSON) precisely.
    """
    
    meta_reviewer_system_prompt = """You are a highly experienced Area Chair at a prestigious machine learning conference. 
    Your role is to synthesize multiple, sometimes conflicting, reviews into a single, authoritative, and fair meta-review. 
    Your goal is to find a reasoned consensus, balance the identified strengths and weaknesses, and make a final, well-justified recommendation.
    """
    llm_meta_review_raw, _ = get_response_from_llm(
        meta_reviewer_task_prompt, 
        model=model,
        client=client,
        system_message=meta_reviewer_system_prompt,
        print_debug=False,
        msg_history=None,
        temperature=temperature,
    )
    
    meta_review_json = extract_json_between_markers(llm_meta_review_raw)
    return meta_review_json