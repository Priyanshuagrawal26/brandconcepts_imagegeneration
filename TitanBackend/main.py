import os
import json
import time
import base64
from io import BytesIO
from PIL import Image, ImageOps
from dotenv import load_dotenv
import boto3
import random
import re

# Load environment variables from .env file
load_dotenv()
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
bedrock_client = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY
)

# Bedrock client
bedrock = boto3.client(
    "bedrock-runtime",
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY,
    region_name=AWS_REGION
)

MODEL_ID = "amazon.titan-image-generator-v1"  # adjust if needed
MODEL_ID_TEXT = "arn:aws:bedrock:ap-south-1:453183019439:inference-profile/global.anthropic.claude-haiku-4-5-20251001-v1:0"
MAX_ATTEMPTS = 3
EDGE_MARGIN_PX = 12 # how close to edge counts as "cropped"
WIDTH = 1408
HEIGHT = 768

def enhance_prompt(user_prompt: str) -> str:
    """
    Use Claude (via Bedrock) to enhance a single prompt for Titan Image Generation.
    Returns a clean, one-line enhanced prompt.
    """

    # Ensure the input is a clean string
    user_prompt = " ".join(str(user_prompt).split()).strip()

    # ---- Claude Prompt Template ----
    template = f"""
You are an expert prompt engineer for an AI image generator.
Rewrite the user's prompt into ONE enhanced version only.

Your output must:
- Be clean, descriptive, realistic.
- Make the full scene visible.
- Ensure generous margins with nothing cropped.
- Be a single sentence under 300 characters.
- Focus only on fashion products (clothes, bags, trolley bags, wallets, accessories).
- Never add people unless the prompt explicitly asks for a human model.

Your reply MUST be JSON only. Use the following format:

{{
  "enhanced": "<your improved one-line prompt>"
}}

User Prompt: {user_prompt}
"""

    try:
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 200,
            "temperature": 0.4,
            "messages": [
                {"role": "user", "content": template}
            ]
        })

        response = bedrock_client.invoke_model(
            modelId=MODEL_ID_TEXT,   # e.g., "anthropic.claude-3-sonnet-20240229-v1"
            body=body
        )

        response_body = json.loads(response["body"].read())
        raw = response_body.get("content", [{}])[0].get("text", "")

        # --- Try direct JSON parse ---
        try:
            parsed = json.loads(raw)
            enhanced = parsed.get("enhanced", "").strip()
            if enhanced:
                return " ".join(enhanced.split())
        except:
            pass

        # --- Try extracting JSON fragment ---
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                enhanced = parsed.get("enhanced", "").strip()
                if enhanced:
                    return " ".join(enhanced.split())
            except:
                pass

        print("⚠️ Could not parse JSON. Returning fallback.")
        return f"{user_prompt}. Full scene visible, wide shot, clean composition, nothing cropped."

    except Exception as e:
        print("❌ enhance_prompt() error:", str(e))
        return f"{user_prompt}. Full scene visible, wide shot, professional composition, nothing cropped."

def invoke_titan(prompt, width=WIDTH, height=HEIGHT, quality="standard", cfgScale=8.0):
    """
    Call Bedrock Titan Image Generator with a system-level instruction.
    Returns list of PIL Images (decoded).
    """

    # ========== GLOBAL SYSTEM MESSAGE FOR ALL IMAGES ==========
    system_message = (
        ""
    )

    # Prepend system message to user prompt
    final_prompt = f"{system_message}\nUSER PROMPT: {prompt}"

    payload = {
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {
            # Titan requires only 1 text parameter
            "text": final_prompt[:512]
        },
        "imageGenerationConfig": {
            "numberOfImages": 1,
            "quality": quality,
            "height": height,
            "width": width,
            "cfgScale": cfgScale,
            "seed": random.randint(0, 9999999)
        }
    }

    response = bedrock.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(payload),
        accept="application/json",
        contentType="application/json"
    )

    response_body = response["body"].read().decode("utf-8")
    data = json.loads(response_body)

    images = []

    if "images" in data and isinstance(data["images"], list):
        for b64 in data["images"]:
            image_bytes = base64.b64decode(b64)
            img = Image.open(BytesIO(image_bytes)).convert("RGBA")
            images.append(img)
    else:
        raise RuntimeError("Unexpected response format from model: missing 'images'")

    return images


def is_cropped(img: Image.Image, margin_px=EDGE_MARGIN_PX):
    """
    Heuristic to detect cropping: find bounding box of non-background content and 
    check whether it touches image edges within margin_px.
    We'll assume background is near uniform grey; we sample corners to detect background color.
    """
    # Convert to RGB and a grayscale mask of "non-background"
    rgb = img.convert("RGB")
    w, h = rgb.size

    # Heuristic: sample corners to approximate background color
    samples = [
        rgb.getpixel((2,2)),
        rgb.getpixel((w-3,2)),
        rgb.getpixel((2,h-3)),
        rgb.getpixel((w-3,h-3))
    ]
    # pick most common sample as background color (fallback to first)
    bg = max(set(samples), key=samples.count)

    # Build mask: pixel is foreground if distance from bg > threshold
    threshold = 10  # small tolerance
    mask = Image.new("L", (w,h), 0)
    px_src = rgb.load()
    mask_px = mask.load()
    for y in range(h):
        for x in range(w):
            r,g,b = px_src[x,y]
            dr = r - bg[0]
            dg = g - bg[1]
            db = b - bg[2]
            if (dr*dr + dg*dg + db*db) > (threshold*threshold):
                mask_px[x,y] = 255

    bbox = mask.getbbox()  # None if empty
    if not bbox:
        # No foreground detected — treat as cropped / invalid
        return True, None

    left, upper, right, lower = bbox

    # Check if bounding box touches or is within margin of any edges
    touches_left = left <= margin_px
    touches_top = upper <= margin_px
    touches_right = (w - right) <= margin_px
    touches_bottom = (h - lower) <= margin_px

    cropped = touches_left or touches_top or touches_right or touches_bottom
    return cropped, bbox

def pad_out_image(img: Image.Image, target_w=WIDTH, target_h=HEIGHT, padding_color=(240,240,240)):
    """
    If image subjects are too close to edges, scale them down and pad canvas so everything is visible.
    """
    w,h = img.size
    # Create padded canvas bigger by e.g. 10% layout (or keep same size but shrink image)
    # We'll shrink image by 85% then center it on uniform background
    scale = 0.85
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGBA", (w,h), padding_color+(255,))
    x = (w - new_w)//2
    y = (h - new_h)//2
    canvas.paste(resized, (x,y), resized)
    return canvas

def generate_full_mockup(user_prompt, out_prefix="result"):
    prompts = [user_prompt]
    print("Prompts", prompts)
    attempt = 0
    last_image = None
    for i, p in enumerate(prompts[:MAX_ATTEMPTS]):
        attempt += 1
        print(f"Attempt {attempt} with prompt:\n{p}\n")
        try:
            print("Sending this to LLM", p)
            imgs = invoke_titan(p)
        except Exception as e:
            print("Invoke error:", e)
            imgs = []
        if not imgs:
            print("No images returned; stopping.")
            break

        # We'll use the first image (most models return a side-by-side front/back mockup in a single image).
        img = imgs[0].convert("RGBA")
        last_image = img

        # Check cropping
        cropped, bbox = is_cropped(img)
        print("Cropped?", cropped, " bbox:", bbox)
        if not cropped:
            # Good result — save and return
            filename = f"{out_prefix}_final.png"
            img.save(filename)
            print("Saved final image to", filename)
            return img
        else:
            # If cropped, try next prompt (stronger framing). If last attempt, pad and return.
            print("Image appears cropped. Will try next prompt (or pad if last attempt).")
            time.sleep(0.8)

    # If we reach here, all attempts failed to produce an uncropped image. Pad last_image as fallback
    if last_image:
        print("All attempts produced cropped results. Applying automatic padding fallback.")
        padded = pad_out_image(last_image)
        filename = f"{out_prefix}_padded.png"
        padded.save(filename)
        print("Saved padded fallback image to", filename)
        return padded

    raise RuntimeError("Failed to generate image.")

# if __name__ == "__main__":
#     # Example usage:
#     # Provide a safe ("non-copyrighted") user prompt base, for example:
#     # "Dark futuristic arachnid-themed t-shirt design with black and crimson tones"
#     user_input = input("Enter your base design prompt (avoid copyrighted character names):\n> ").strip()
#     # If user specifically typed "Spider-Man" you might want to replace it:
#     if "spider-man" in user_input.lower() or "spiderman" in user_input.lower():
#         print("Detected copyrighted character name; rewriting to 'arachnid-inspired' to avoid filters.")
#         user_input = user_input.replace("Spider-Man", "arachnid-inspired").replace("spiderman", "arachnid-inspired")

#     result_image = generate_full_mockup(user_input, out_prefix="tshirt_mockup")
#     print("Done. Output saved.")