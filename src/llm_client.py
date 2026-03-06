import os
from openai import OpenAI
from dotenv import load_dotenv

# Load env vars from your file
ENV_PATH = r"C:\Users\Ranadheer.Bejugam\OneDrive - 365 Retail Markets\Documents\mlops-mini\info.env"
load_dotenv(ENV_PATH)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DEFAULT_MODEL = "gpt-4.1-mini"

def generate_explanation_json(prompt: str, model: str | None = None) -> str:
    resp = client.responses.create(
        model=model or DEFAULT_MODEL,
        input=prompt,
        max_output_tokens=250,
    )
    return resp.output_text