https://github.com/drhmqasm80/lora-api-server/new/main

FastAPI application to serve a fine-tuned language model with LoRA adapters.

This script assumes you have:
1. A base language model available on Hugging Face (e.g., Mistral-7B-Instruct).
2. A LoRA adapter saved from fine-tuning (see train_lora_tutorial.py).

It exposes a single endpoint `/generate` that accepts a JSON payload with
a `prompt` and optional generation parameters, and returns the generated text.

Before running this script, make sure to install dependencies:

    pip install fastapi uvicorn transformers peft bitsandbytes

Run the API using:

    uvicorn serve_lora_api:app --host 0.0.0.0 --port 8000

You can then send requests to http://localhost:8000/generate
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import os


class GenerationRequest(BaseModel):
    prompt: str
        max_tokens: int = 128
            temperature: float = 0.7
                top_p: float = 0.9
                    top_k: int = 50


                    class GenerationResponse(BaseModel):
                        generated_text: str


                        def load_model(base_model_name: str, adapter_path: str):
                            """
    Load the base model and apply the LoRA adapter.

          Args:
        base_model_name (str): The Hugging Face model id for the base model.
        adapter_path (str): Directory containing the LoRA adapter (PEFT weights).

    Returns:
        model (transformers.PreTrainedModel): Model with the LoRA adapter applied.
        tokenizer (transformers.PreTrainedTokenizer): Corresponding tokenizer.
    """
        base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                        load_in_8bit=True,
                                device_map="auto",
                                    )
                                        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
                                            # Apply the adapter
                                                model = PeftModel.from_pretrained(base_model, adapter_path)
                                                    return model, tokenizer


                                                    app = FastAPI(title="LoRA Model API")

                                                    BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.3")
                                                    ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "lora_model/final_adapter")

                                                    try:
                                                        model, tokenizer = load_model(BASE_MODEL_NAME, ADAPTER_DIR)
                                                        except Exception as e:
                                                            raise RuntimeError(
                                                                    f"Error loading model: {e}\nEnsure that BASE_MODEL_NAME and ADAPTER_DIR environment variables are correctly set."
    )


    @app.post("/generate", response_model=GenerationResponse)
    async def generate_text(request: GenerationRequest):
        prompt = request.prompt.strip()
            if not prompt:
                    raise HTTPException(status_code=400, detail="Prompt cannot be empty")

                        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
                            # Generate tokens
                                with torch.no_grad():
                                        output_ids = model.generate(
                                                    input_ids,
                                                                max_new_tokens=request.max_tokens,
                                                                            temperature=request.temperature,
                                                                                        top_p=request.top_p,
                                                                                                    top_k=request.top_k,
                                                                                                            )
                                                                                                            
                                                                                                                generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                                                                                                                    # Only return the new text portion after the prompt
                                                                                                                        generated_text = generated[len(prompt) :].lstrip()
                                                                                                                            return GenerationResponse(generated_text=generated_text)
                                                                                                                            
