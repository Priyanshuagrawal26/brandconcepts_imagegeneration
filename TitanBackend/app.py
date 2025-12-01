from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os
import json
import re
from main import generate_full_mockup, enhance_prompt, bedrock_client, MODEL_ID_TEXT
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===========================
#   CONTEXT STORE
# ===========================

IMAGE_CONTEXT = {}   # { session_id: {...} }

class Prompt(BaseModel):
    prompt: str
    session_id: str = "default"  # allow multiple users


# -----------------------------------------
#  FOLLOW-UP PROMPT ENHANCER
# -----------------------------------------
def encode_image_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
    
# -----------------------------------------
def enhance_followup_prompt(last_prompt: str, user_edit: str, image_path: str) -> str:
    """
    Enhance follow-up prompt using previous image + previous prompt (Bedrock compatible).
    """

    user_edit = " ".join(user_edit.split()).strip()
    image_b64 = encode_image_base64(image_path)

    template = f"""
You are an expert fashion product prompt engineer.
User wants to modify THIS EXACT SAME PRODUCT shown in the image.

Previous Prompt:
"{last_prompt}"

Edit Instruction:
"{user_edit}"

Rules:
- Keep the same product, same structure, same viewpoint.
- Only apply the user's requested changes.
- One sentence under 300 characters.
- Full scene visible, nothing cropped.
- No people unless explicitly asked.
Respond in JSON only:
{{
  "enhanced": "<final one-line prompt>"
}}
"""

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 300,
        "temperature": 0.2,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": template
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_b64
                        }
                    }
                ]
            }
        ]
    })

    try:
        response = bedrock_client.invoke_model(
            modelId=MODEL_ID_TEXT,
            body=body
        )

        response_body = json.loads(response["body"].read())
        raw = response_body["content"][0]["text"]

        # Try direct JSON parse
        try:
            return json.loads(raw)["enhanced"]
        except:
            pass

        # Try extracting embedded JSON
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))["enhanced"]

    except Exception as e:
        print("❌ Follow-up enhancement error:", e)

    # Fallback if LLM parsing fails
    return f"{last_prompt} and also {user_edit}"


#  APPLY FOLLOW-UP EDITS
# -----------------------------------------

def generate_edit_mockup(session_id: str, user_edit: str):
    if session_id not in IMAGE_CONTEXT:
        raise ValueError("No context found. Generate an image first.")

    ctx = IMAGE_CONTEXT[session_id]
    last_prompt = ctx["final_prompt"]
    last_image_file = ctx["last_image_file"]   # <-- now using stored image

    # Produce a new enhanced prompt using the previous image
    new_prompt = enhance_followup_prompt(
        last_prompt,
        user_edit,
        last_image_file
    )

    print("UPDATED PROMPT:", new_prompt)

    # Generate edited image
    img = generate_full_mockup(new_prompt, out_prefix="frontend_output")

    out_path = "frontend_output_final.png"
    if not os.path.exists(out_path):
        out_path = "frontend_output_padded.png"

    ctx["final_prompt"] = new_prompt
    ctx["last_image_file"] = out_path
    ctx["history"].append({"prompt": new_prompt, "image": out_path})

    IMAGE_CONTEXT[session_id] = ctx
    return out_path




# ===========================
#   API ROUTES
# ===========================

# -----------------------------------------
#  FIRST IMAGE GENERATION
# -----------------------------------------
@app.post("/generate")
def generate(prompt: Prompt):
    try:
        session_id = prompt.session_id

        final_prompt = enhance_prompt(prompt.prompt)
        img = generate_full_mockup(final_prompt, out_prefix="frontend_output")

        out_path = "frontend_output_final.png"
        if not os.path.exists(out_path):
            out_path = "frontend_output_padded.png"

        # Save context
        IMAGE_CONTEXT[session_id] = {
            "original_prompt": prompt.prompt,
            "final_prompt": final_prompt,
            "last_image_file": out_path,
            "history": [
                {
                    "prompt": final_prompt,
                    "image": out_path
                }
            ]
        }

        return FileResponse(out_path, media_type="image/png")

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})



# -----------------------------------------
#  FOLLOW-UP EDIT API
# -----------------------------------------
@app.post("/edit")
def edit(prompt: Prompt):
    try:
        path = generate_edit_mockup(prompt.session_id, prompt.prompt)
        return FileResponse(path, media_type="image/png")

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})



# ==========================================
# Run using:
#   uvicorn app:app --reload
# ==========================================
