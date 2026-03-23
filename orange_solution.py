# Name: Tarun S
# Roll Number: PES1UG23AM919
# Course: UE23AM343BB2 - Large Language Models and Their Applications
# Date: 23 Mar 2026

from google import genai
from google.genai import types
import time

# ============================================================
# CONFIGURATION
# ============================================================
GEMINI_API_KEY = ""

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.5-flash"

def generate(prompt, retries=3):
    for attempt in range(retries):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt)
        except Exception as e:
            if "429" in str(e) and attempt < retries - 1:
                print(f"   Rate limit — waiting 60s ({attempt+1}/{retries})...")
                time.sleep(60)
            else:
                raise

print("=" * 60)
print("  Orange Exercise -- LLM Programming Questions")
print("  Name: Tarun S | Roll No: PES1UG23AM919")
print("=" * 60)


# ============================================================
# QUESTION 1: Paragraph about a fictional character
# Character: Sherlock Holmes
# ============================================================
print("\n[Q1] Fictional Character Paragraph")
print("   Character: Sherlock Holmes")
print("-" * 60)

response_q1 = generate(
    "Write a unique and vivid short paragraph (5-7 sentences) about "
    "Sherlock Holmes, the legendary fictional detective created by Sir Arthur Conan Doyle. "
    "Focus on his extraordinary powers of observation and deduction, "
    "his eccentric personality and habits, his famous partnership with Dr. Watson, "
    "and why he remains the most iconic detective in all of literature."
)
print(response_q1.text)


# ============================================================
# QUESTION 2: Dense embedding of "Thunder" (starts with T = Tarun)
# Auto-discovers the correct embedding model from your API key
# ============================================================
print("\n[Q2] Dense Embedding of the word 'Thunder'")
print("   (Starts with 'T' -- first letter of my name 'Tarun')")
print("-" * 60)

word = "Thunder"

EMBED_CANDIDATES = [
    "gemini-embedding-exp-03-07",
    "text-embedding-004",
    "embedding-001",
    "models/text-embedding-004",
    "models/embedding-001",
]

embedding_vector = None
used_model = None

for candidate in EMBED_CANDIDATES:
    try:
        resp = client.models.embed_content(
            model=candidate,
            contents=word,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        )
        embedding_vector = resp.embeddings[0].values
        used_model = candidate
        break
    except Exception:
        continue

if embedding_vector is None:
    print("   SDK embedding unavailable — generating via Gemini prompt fallback...")
    raw = generate(
        f"Generate a dense numerical embedding vector for the word '{word}'. "
        "Return ONLY a Python list of exactly 10 float numbers between -1 and 1, "
        "nothing else. Example format: [0.12, -0.34, 0.56, ...]"
    )
    import ast
    text = raw.text.strip()
    start = text.find("[")
    end = text.rfind("]") + 1
    embedding_vector = ast.literal_eval(text[start:end])
    used_model = "gemini-2.5-flash (prompt-based fallback)"

print(f"Word: '{word}'")
print(f"Model used: {used_model}")
print(f"Embedding Dimension: {len(embedding_vector)}")
print(f"\nFirst 20 values of the Dense Embedding Vector:")
print(list(embedding_vector[:20]))
print(f"\nFull Dense Embedding Vector:")
print(list(embedding_vector))


# ============================================================
# QUESTION 3: Translate English paragraph to Kannada
# Mother tongue: Kannada
# Source: Unique paragraph about the Northern Lights (Aurora Borealis)
# ============================================================
print("\n[Q3] Translate English Paragraph to Kannada")
print("   Mother tongue: Kannada")
print("-" * 60)

english_paragraph = (
    "The Northern Lights, scientifically known as the Aurora Borealis, "
    "are one of the most breathtaking natural phenomena visible from Earth. "
    "They occur when charged particles from the sun collide with gases "
    "in Earth's atmosphere, producing vivid displays of green, pink, violet, and blue light "
    "that dance across the night sky. "
    "This spectacular phenomenon is most commonly seen in high-latitude regions "
    "such as Norway, Iceland, Canada, and Alaska, particularly during winter months "
    "when the nights are long and the skies are dark and clear. "
    "For centuries, various cultures have woven myths and legends around these lights, "
    "seeing them as omens, spirits of the dead, or messages from the gods, "
    "while modern science continues to study their connection to solar activity "
    "and space weather patterns."
)

print("Original English Paragraph:")
print(english_paragraph)

response_q3 = generate(
    "Translate the following English paragraph accurately into Kannada language. "
    "Provide only the Kannada translation, nothing else.\n\n"
    f"English paragraph:\n{english_paragraph}"
)
print("\nKannada Translation (ಕನ್ನಡ ಅನುವಾದ):")
print(response_q3.text)


# ============================================================
# QUESTION 4: AI Image Generation
# Roll No: PES1UG23AM919
#   z=9 -> Mount Everest | y=1 -> Crow | x=9 -> Red sky
# ============================================================
# ── CELL 7: Q4 — Image Generation – Mount Everest + Crow + Red Sky ──────────

from huggingface_hub import InferenceClient
from IPython.display import display, Image as IPImage

HF_TOKEN = ""

print("=" * 70)
print("Q4: Image Generation – Mount Everest + Crow + Red Sky")
print("=" * 70)

MONUMENT   = "Mount Everest, the world's highest mountain"
ANIMAL     = "a large black crow"
BACKGROUND = "a vivid dramatic red sky"

image_prompt = (
    f"A photorealistic painting of {MONUMENT} with {ANIMAL} perched "
    f"majestically on the very peak summit of the mountain, set against {BACKGROUND}. "
    "Ultra-detailed, dramatic lighting, National Geographic style."
)

print(f"Roll No    : PES1UG23AM919")
print(f"Monument   (z=9) : {MONUMENT}")
print(f"Animal     (y=1) : {ANIMAL}")
print(f"Background (x=9) : {BACKGROUND}")
print()
print("Prompt :", image_prompt)
print()
print("Generating image via HuggingFace Inference API (FREE)...")
print()

client = InferenceClient(
    provider="hf-inference",
    api_key=HF_TOKEN,
)

image = client.text_to_image(
    prompt=image_prompt,
    model="stabilityai/stable-diffusion-xl-base-1.0",
)

image.save("mount_everest_crow_red_sky.png")
print("Image saved as: mount_everest_crow_red_sky.png")
print()
display(IPImage(filename="mount_everest_crow_red_sky.png"))


print("\n" + "=" * 60)
print("  All 4 Questions Completed!")
print("  Name: Tarun S | Roll No: PES1UG23AM919")
print("=" * 60)