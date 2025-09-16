# --- START OF THE COMPLETE AND FINAL utils.py ---

import os
import json
import re
import time
import anthropic
import backoff
import openai
import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from PIL import Image
import base64
import io
import requests
from typing import Any
from zhipuai import ZhipuAI

MAX_NUM_TOKENS = 4096

# ==============================================================================
# VLM (Visual Language Model) Functions
# ==============================================================================

def encode_image_to_base64_for_vlm(image_path: str) -> str:
    """
    Encode an image to a base64 string, optimized for VLM.
    """
    with Image.open(image_path) as img:
        if img.mode == "RGBA":
            img = img.convert("RGB")
        
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        image_bytes = buffer.getvalue()

    return base64.b64encode(image_bytes).decode("utf-8")


def get_response_from_vlm(
    msg: str,
    image_paths: str | list[str],
    client: Any,
    model: str,
    system_message: str,
    print_debug: bool = False,
    msg_history: list[dict[str, Any]] | None = None,
    temperature: float = 0.7,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Final version: Splits the complex prompt into multiple 'text' parts,
    which is a more robust way to structure multi-modal messages.
    """
    if msg_history is None:
        msg_history = []
    if not image_paths:
        raise ValueError("Image paths are required for a vision call.")
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    if "glm" in model and "v" in model:
        api_key = client
        
        try:
            zhipu_client = ZhipuAI(api_key=api_key)

            # --- CORE FIX: ALWAYS concatenate into a SINGLE text part ---
            full_user_prompt = f"{system_message}\n\n{msg}"
            
            content_parts = [
                {"type": "text", "text": full_user_prompt}
            ]
            
            # Part 3: The image(s)
            for image_path in image_paths:
                base64_image = encode_image_to_base64_for_vlm(image_path)
                content_parts.append({
                    "type": "image_url",
                    "image_url": { "url": base64_image }
                })
            
            messages_for_api = msg_history + [{"role": "user", "content": content_parts}]
            
            if print_debug:
                debug_payload = json.loads(json.dumps({"model": model, "messages": messages_for_api}))
                if len(debug_payload['messages'][-1]['content']) > 1:
                    image_content_part = debug_payload['messages'][-1]['content'][-1] # Assuming image is last
                    if image_content_part.get('type') == 'image_url':
                        image_content_part['image_url']['url'] = image_content_part['image_url']['url'][:100] + "...(truncated)"
                print("\n" + "="*30 + " DEBUG: FINAL PAYLOAD (SINGLE TEXT PART) " + "="*30)
                print(json.dumps(debug_payload, indent=2, ensure_ascii=False))
                print("="*80 + "\n")

            response = zhipu_client.chat.completions.create(
                model=model, # Use the model name passed in, e.g., "glm-4.1v-thinking-flashx"
                messages=messages_for_api,
                max_tokens=8192,
                temperature=temperature,
            )
            
            response_content = response.choices[0].message.content
            new_full_history = messages_for_api + [{"role": "assistant", "content": response_content}]
            return response_content, new_full_history

        except Exception as e:
            print("="*30 + " ZHIPU SDK CALL FAILED " + "="*30)
            print(f"An exception of type {type(e).__name__} occurred: {e}")
            print("="*80)
            return f"API Error via SDK: {e}", msg_history

    # --- Fallback logic for other models ---
    else:
        # This is the original logic for other VLM models like GPT-4o
        content = [{"type": "text", "text": msg}]
        for image_path in image_paths:
            base64_image = encode_image_to_base64_for_vlm(image_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"} 
            })
        
        messages_for_api = msg_history + [{"role": "user", "content": content}]
        
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_message},
                    *messages_for_api,
                ],
                temperature=temperature,
                max_tokens=MAX_NUM_TOKENS,
            )
            response_content = response.choices[0].message.content
            new_full_history = messages_for_api + [{"role": "assistant", "content": response_content}]
            return response_content, new_full_history
        except Exception as e:
            print(f"API call to {model} failed: {e}")
            return f"API Error: {e}", msg_history


# ==============================================================================
# LLM (Text-only Model) Functions - Your Original Code
# ==============================================================================

@backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APITimeoutError))
def get_batch_responses_from_llm(
        msg,
        client,
        model,
        system_message,
        print_debug=False,
        msg_history=None,
        temperature=0.75,
        n_responses=1,
):
    if msg_history is None:
        msg_history = []

    if model in [
        "gpt-4o-2024-05-13",
        "gpt-4o-mini-2024-07-18",
        "gpt-4o-2024-08-06",
    ]:
        
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        start_time = time.time()
        print(f"Starting to get response at {start_time}")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
            seed=0,
        )
        end_time = time.time()
        print(f"Got response at {end_time}, took {end_time - start_time} seconds")
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
        print("outing utils.py--get_batch_responses_from_llm")
    elif model == "llama-3-1-405b-instruct":
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model="meta-llama/llama-3.1-405b-instruct",
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
        )
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
    else:
        content, new_msg_history = [], []
        for _ in range(n_responses):
            time.sleep(1)
            c, hist = get_response_from_llm(
                msg,
                client,
                model,
                system_message,
                print_debug=False,
                msg_history=None,
                temperature=temperature,
            )
            content.append(c)
            new_msg_history.append(hist)

    if print_debug:
        print()
        print("*" * 20 + " LLM START " + "*" * 20)
        for j, msg in enumerate(new_msg_history[0]):
            print(f'{j}, {msg["role"]}: {msg["content"]}')
        print(content)
        print("*" * 21 + " LLM END " + "*" * 21)
        print()

    return content, new_msg_history


@backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APITimeoutError))
def get_response_from_llm(
        msg,
        client,
        model,
        system_message,
        print_debug=False,
        msg_history=None,
        temperature=0.75,
):
    if msg_history is None:
        msg_history = []

    if "claude" in model:
        new_msg_history = msg_history + [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": msg,
                    }
                ],
            }
        ]
        response = client.messages.create(
            model=model,
            max_tokens=MAX_NUM_TOKENS,
            temperature=temperature,
            system=system_message,
            messages=new_msg_history,
        )
        content = response.content[0].text
        new_msg_history = new_msg_history + [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": content,
                    }
                ],
            }
        ]
    elif model in [
        "gpt-4o-2024-05-13",
        "gpt-4o-mini-2024-07-18",
        "gpt-4o-2024-08-06",
    ]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
            seed=0,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model in ["o1-preview-2024-09-12", "o1-mini-2024-09-12", "o3-mini"]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": system_message},
                *new_msg_history,
            ],
            temperature=1,
            max_completion_tokens=MAX_NUM_TOKENS,
            n=1,
            seed=0,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model in ["meta-llama/llama-3.1-405b-instruct", "llama-3-1-405b-instruct"]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model="meta-llama/llama-3.1-405b-instruct",
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model in ["deepseek-chat", "deepseek-coder"]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model in ["deepseek-reasoner"]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif "gemini" in model:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        gemini_contents = [{"role": "system", "parts": system_message}]
        for m in new_msg_history:
            gemini_contents.append({"role": m["role"], "parts": m["content"]})
        response = client.generate_content(
            contents=gemini_contents,
            generation_config=GenerationConfig(
                temperature=temperature,
                max_output_tokens=MAX_NUM_TOKENS,
                candidate_count=1,
            ),
        )
        content = response.text
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    else:
        raise ValueError(f"Model {model} not supported.")

    if print_debug:
        print()
        print("*" * 20 + " LLM START " + "*" * 20)
        for j, msg in enumerate(new_msg_history):
            print(f'{j}, {msg["role"]}: {msg["content"]}')
        print(content)
        print("*" * 21 + " LLM END " + "*" * 21)
        print()

    return content, new_msg_history


def extract_json_between_markers(llm_output):
    if not llm_output: return None
    json_pattern = r"```json(.*?)```"
    matches = re.findall(json_pattern, llm_output, re.DOTALL)
    if not matches:
        matches = re.findall(r"\{[\s\S]*\}", llm_output)

    for json_string in matches:
        json_string = json_string.strip()
        try:
            return json.loads(json_string)
        except json.JSONDecodeError:
            continue
    return None


# ==============================================================================
# Unified Client Creation Function
# ==============================================================================

def create_client(model):
    """
    Creates a client for both text and vision models.
    """
    # --- CORE FIX: Use 'in' to check for glm vision models ---
    if "glm" in model and "v" in model:
        print(f"Creating client for Zhipu AI VLM: {model}.")
        api_key = os.getenv("ZHIPU_API_KEY")
        if not api_key:
            raise ValueError("ZHIPU_API_KEY environment variable not set.")
        # For Zhipu, we return the API Key string itself as the "client".
        return api_key, model
        
    # --- Your original logic for text models ---
    elif model.startswith("claude-"):
        print(f"Using Anthropic API with model {model}.")
        return anthropic.Anthropic(), model
    elif model.startswith("bedrock") and "claude" in model:
        client_model = model.split("/")[-1]
        print(f"Using Amazon Bedrock with model {client_model}.")
        return anthropic.AnthropicBedrock(), client_model
    elif model.startswith("vertex_ai") and "claude" in model:
        client_model = model.split("/")[-1]
        print(f"Using Vertex AI with model {client_model}.")
        return anthropic.AnthropicVertex(), client_model
    elif 'gpt' in model or model in ["o1-preview-2024-09-12", "o1-mini-2024-09-12", "o3-mini"]:
        print(f"Using OpenAI API with model {model}.")
        return openai.OpenAI(), model
    elif "deepseek" in model:
        print(f"Using OpenAI API with {model}.")
        return openai.OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com"
        ), model
    elif model == "llama3.1-405b":
        print(f"Using OpenAI API with {model}.")
        return openai.OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1"
        ), "meta-llama/llama-3.1-405b-instruct"
    elif "gemini" in model:
        print(f"Using Google Generative AI with model {model}.")
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        client = genai.GenerativeModel(model)
        return client, model
    else:
        raise ValueError(f"Model {model} not supported in create_client.")

# --- END OF THE COMPLETE AND FINAL utils.py ---