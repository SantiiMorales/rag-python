# Aqui correra el servicio de ai, no se usa el sdk de vercel ya que no es compatible con api keys de proveedores como opencode
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from bson import ObjectId
from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
import os

from db.db import sessions, client

from rag.vector_db import search, collection, index_documents

# aqui no hay que definir el enlace del proveedor como en ts

@asynccontextmanager
async def lifespan(app: FastAPI):
    await sessions.create_index("updated_at")
    if collection.count() == 0:
        index_documents()  # Indexa los documentos al iniciar la aplicación
    yield
    await client.close() # guardar la session

app = FastAPI(lifespan=lifespan)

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



def now():
    return datetime.now(timezone.utc)


def to_oid(session_id: str) -> ObjectId:
    if not ObjectId.is_valid(session_id):
        raise HTTPException(400, "ID de sesión inválido")
    return ObjectId(session_id) # obtiene el session id


def serialize(doc):
    doc["id"] = str(doc.pop("_id"))
    return doc # retorna el doc (registro)

class ChatRequest(BaseModel):# Validacion con pydantic para que los mensajes sean si o si string
    message: str

@app.post("/sessions")
async def create_session():
    doc = {"title": "Nueva conversación", "created_at": now(),
           "updated_at": now(), "messages": []}
    result = await sessions.insert_one(doc)
    return {"id": str(result.inserted_id)}


@app.get("/sessions")
async def list_sessions():
    cursor = sessions.find({}, {"messages": 0}).sort("updated_at", -1)
    return [serialize(d) async for d in cursor]


# Ver una sesión con todos sus mensajes
@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    doc = await sessions.find_one({"_id": to_oid(session_id)})
    if not doc:
        raise HTTPException(404, "Sesión no encontrada")
    return serialize(doc)

@app.post("/sessions/{session_id}/chat")
async def chat(session_id: str, request: ChatRequest): 
    oid = to_oid(session_id)
    doc = await sessions.find_one({"_id": oid})
    if not doc:
        raise HTTPException(404, "Sesión no encontrada")

    history = [{"role": m["role"], "content": m["content"]} for m in doc["messages"]]
    history.append({"role": "user", "content": request.message})

    results = search(request.message)
    context = "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in results)

    results = search(request.message)
    print("Chunks en la colección:", collection.count())
    print("Resultados encontrados:", len(results))

    response = client.chat.completions.create(
        model= 'deepseek-v4.1-flash',
        messages = [
            {
                "role": "system",
                "content": f"{system_prompt}\n\nContexto de los documentos:\n{context}"
             },
             *history,
            {
                "role": "user",
                "content": request.message
            }
        ]
    )

    reply = response.choices[0].message.content

    update = {
        "$push": {"messages": {"$each": [
            {"role": "user", "content": request.message, "created_at": now()},
            {"role": "assistant", "content": reply, "created_at": now()},
        ]}},
        "$set": {"updated_at": now()},
    }
    # La primera vez, usa el mensaje como título de la sesión
    if not doc["messages"]:
        update["$set"]["title"] = request.message[:50]

    await sessions.update_one({"_id": oid}, update)

    return {
        "reply" : response.choices[0].message.content
    }

