# Aqui correra el servicio de ai, no se usa el sdk de vercel ya que no es compatible con api keys de proveedores como opencode
import asyncio
from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
import os

# aqui no hay que definir el enlace del proveedor como en ts

app = FastAPI()

load_dotenv() # para que lea el .env

with open("system_prompt.md", 'r', encoding='utf-8') as f: 
    system_prompt = f.read()

client = OpenAI(
    api_key = os.environ["OPENCODE_API_KEY"],
    base_url="https://opencode.ai/inference/go/openai/v1",
    default_headers={
        "User-Agent": "rag-python/1.0",
        "x-opencode-session": "default"
        },
)

class ChatRequest(BaseModel):# Validacion con pydantic para que los mensajes sean si o si string
    message: str

@app.post("/chat")
async def chat(request: ChatRequest): 
    response = client.chat.completions.create(
        model= 'deepseek-v4.1-flash',
        messages = [
            {
                "role": "system",
                "content": system_prompt
             },
            {
                "role": "user",
                "content": request.message
            }
        ]
    )

    return {
        "reply" : response.choices[0].message.content
    }

