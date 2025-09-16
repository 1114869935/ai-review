from typing import Any
import os
import hashlib
import pymupdf
import re
from utils import (
    get_response_from_vlm,
    extract_json_between_markers,
)
from perform_review import load_paper
from PIL import Image
import io

# ==============================================================================
# UTILITY FUNCTIONS (Robust data extraction and cleaning)
# ==============================================================================

def sanitize_prompt(text: str) -> str:
    """A simple sanitizer to remove problematic characters."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def resize_and_compress_image(image_path, max_dimension=768, quality=85):
    """Resizes and compresses an image, returns the new path."""
    try:
        output_path = os.path.splitext(image_path)[0] + ".jpeg"
        with Image.open(image_path) as img:
            if img.width > max_dimension or img.height > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            img.save(output_path, "JPEG", quality=quality, optimize=True)
        if image_path != output_path and os.path.exists(image_path):
            os.remove(image_path)
        return output_path
    except Exception as e:
        print(f"Could not process image {image_path}: {e}")
        return image_path 

def extract_figure_screenshots(pdf_path, img_folder_path):
    """A more robust version to extract figures and their context."""
    os.makedirs(img_folder_path, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    
    all_text_blocks = []
    for page_num, page in enumerate(doc):
        try:
            blocks = page.get_text("blocks")
            for b in blocks:
                if b[6] == 0:
                    all_text_blocks.append({'page': page_num, 'bbox': pymupdf.Rect(b[:4]), 'text': b[4]})
        except Exception as e:
            print(f"Error extracting text from page {page_num}: {e}")

    result_pairs = []
    figure_caption_pattern = re.compile(r"^\s*(fig(?:ure)?)\s*(\d+)", re.IGNORECASE)

    for page_num, page in enumerate(doc):
        images_on_page = page.get_images(full=True)
        if not images_on_page:
            continue
            
        page_text_blocks = sorted([b for b in all_text_blocks if b['page'] == page_num], key=lambda b: b['bbox'].y0)

        for img_index, img in enumerate(images_on_page):
            try:
                xref = img[0]
                img_bbox = page.get_image_bbox(img)
                
                caption = f"Image {img_index+1} on page {page_num+1} (caption not found)."
                for block in page_text_blocks:
                    if block['bbox'].y0 > img_bbox.y1 and block['bbox'].y0 - img_bbox.y1 < 50:
                        if figure_caption_pattern.match(block['text']):
                            caption = block['text']
                            break
                
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                img_hash = hashlib.md5(image_bytes).hexdigest()[:8]
                img_name = f"figure_p{page_num+1}_i{img_index+1}_{img_hash}"
                temp_img_path = os.path.join(img_folder_path, f"{img_name}.{base_image['ext']}")
                
                with open(temp_img_path, "wb") as f: f.write(image_bytes)
                
                final_jpeg_filepath = resize_and_compress_image(temp_img_path)

                if os.path.getsize(final_jpeg_filepath) > 4 * 1024 * 1024:
                    print(f"Skipping {img_name} as it's too large.")
                    if os.path.exists(final_jpeg_filepath):
                        os.remove(final_jpeg_filepath)
                    continue
                
                references = []
                fig_num_match = re.search(r'\d+', caption)
                if fig_num_match:
                    fig_num = fig_num_match.group(0)
                    ref_pattern = re.compile(rf"fig(?:ure)?\s*{fig_num}", re.IGNORECASE)
                    for block in all_text_blocks:
                        if ref_pattern.search(block['text']):
                            references.append(block['text'])
                
                result_pairs.append({
                    "img_name": img_name,
                    "caption": caption,
                    "images": [final_jpeg_filepath],
                    "main_text_figrefs": references,
                })
            except Exception as e:
                print(f"Error processing image {img_index} on page {page_num+1}: {e}")

    return result_pairs

def extract_abstract(text: str) -> str:
    """A robust function to extract the abstract."""
    match = re.search(r"^\s*#*\s*abstract\s*\n", text, re.IGNORECASE | re.MULTILINE)
    if not match:
        paragraphs = text.strip().split('\n\n')
        if paragraphs:
            first_para = paragraphs[0]
            if len(first_para.split()) > 20:
                 return re.sub(r'\s+', ' ', first_para).strip()
        return "Could not automatically extract abstract."
    
    start_index = match.end()
    end_match = re.search(r"^\s*#*\s*1\s*\.?\s*(introduction|related work)", text[start_index:], re.IGNORECASE | re.MULTILINE)
    
    if end_match:
        abstract_text = text[start_index : start_index + end_match.start()]
    else:
        abstract_text = text[start_index : start_index + 2500].split("\n\n")[0]

    return re.sub(r'\s+', ' ', abstract_text).strip()

vlm_review_prompt_template = """
**You are an expert AI researcher. Your task is to review a figure from a scientific paper in a two-step process.**

**STEP 1: IMAGE VALIDATION (Self-Correction Step)**
First, critically examine the image provided. Is this a complete, clear, and understandable scientific figure (e.g., a plot, diagram, or table)? Or does it look like a corrupted, incomplete, or incorrectly captured image (e.g., cut-off, blurry, clearly not a figure)?

**STEP 2: FIGURE REVIEW (Conditional on Validation)**
- **IF THE IMAGE IS INVALID OR CORRUPTED:** Do not attempt a review. Your entire response MUST be ONLY the following JSON object:
  ```json
  {{
    "is_valid": false,
    "error": "The provided image is invalid or corrupted (e.g., incomplete, blurry, or not a scientific figure). A detailed review is not possible."
  }}
  IF THE IMAGE IS VALID: Proceed with a full review based on the context below. Your response MUST be a single JSON object with the key "is_valid" set to true, and a nested "review" object containing your detailed assessment.
CONTEXT FOR REVIEW:
    1. PAPER ABSTRACT: {abstract}
    2. KEY PAPER FEATURES:
        Research Problem: {research_problem}
        Methodology: {methodology_summary}
        Key Results/Claims: {key_results_claims}
    3. FIGURE CAPTION: {caption}
    4. TEXT REFERENCES: {main_text_figrefs}
REVIEW JSON TEMPLATE (only for valid images):
{{
  "is_valid": true,
  "review": {{
    "summary": "A concise, scientific description of what the figure shows and its purpose.",
    "strengths": ["List of what the figure does well, e.g., 'Clearly labeled axes', 'Effective comparison against baseline X'"],
    "weaknesses": ["List of issues, e.g., 'Missing error bars which makes comparison unreliable', 'Confusing color scheme hinders interpretation'"],
    "claim_support": "A critical rating (e.g., Strong, Moderate, Weak, Misleading) of how well this figure supports the paper's 'Key Results/Claims', with a brief justification."
  }}
}}
"""

def generate_vlm_review_with_validation(
    img_data: dict, 
    abstract: str, 
    client: Any, model: str, 
    key_features: dict
):
    """Generates a VLM review using the new two-step validation prompt."""
    clean_abstract = sanitize_prompt(abstract)
    clean_caption = sanitize_prompt(img_data.get("caption", "No caption found."))
    clean_figrefs = " ".join([sanitize_prompt(ref) for ref in img_data.get("main_text_figrefs", [])])
    
    research_problem = key_features.get('research_problem', 'N/A')
    methodology_summary = key_features.get('methodology_summary', 'N/A')
    key_results_claims = "\n - ".join(key_features.get('key_results_claims', ['N/A']))
    
    final_prompt = vlm_review_prompt_template.format(
        abstract=clean_abstract,
        research_problem=research_problem,
        methodology_summary=methodology_summary,
        key_results_claims=key_results_claims,
        caption=clean_caption,
        main_text_figrefs=clean_figrefs,
    )
    
    system_message = "You are a helpful and precise AI assistant, acting as a scientific reviewer. You must follow all instructions and format requirements exactly."
    # We assume get_response_from_vlm can handle API errors and might return a JSON string for failure.
    content, _ = get_response_from_vlm(
        msg=final_prompt,
        image_paths=img_data["images"],
        client=client,
        model=model,
        system_message=system_message,
        print_debug=False
    )
    parsed_json = extract_json_between_markers(content)
    if parsed_json and isinstance(parsed_json, dict) and "is_valid" in parsed_json:
        # The VLM followed instructions, return the structured JSON
        print(f"   Successfully parsed VLM response for {img_data['img_name']}. Valid: {parsed_json['is_valid']}.")
        return parsed_json
    else:
        # The VLM failed to follow instructions or an API error occurred.
        error_message = f"Failed to get a valid structured JSON response from VLM for {img_data['img_name']}. Raw response: {content}"
        print(f"   Warning: {error_message}")
        # Return a standardized error structure
        return {"is_valid": False, "error": error_message}

def perform_imgs_cap_ref_review_selection(
    client: Any, 
    client_model: str, 
    pdf_path: str, 
    reflection_page_info: str, 
    key_features: dict
):
    """
    Performs VLM review on all figures using the new validation-first approach.
    """
    print("--- Running VLM review with self-correction and enhanced features ---")
    paper_txt = load_paper(pdf_path)
    abstract = extract_abstract(paper_txt)
    
    img_folder_path = os.path.join(
        os.path.dirname(pdf_path),
        f"{os.path.splitext(os.path.basename(pdf_path))[0]}_imgs",
    )
    img_pairs = extract_figure_screenshots(pdf_path, img_folder_path)
    
    if not img_pairs:
        print("   No images found or extracted from the PDF.")
        return {}
        
    img_reviews = {}
    
    for img_data in img_pairs:
        print(f"-> Performing review for {img_data['img_name']}...")
        
        review = generate_vlm_review_with_validation(
            img_data, abstract, client, client_model, key_features
        )
        img_reviews[img_data["img_name"]] = review
    
    return img_reviews


