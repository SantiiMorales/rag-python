from pymongo import AsyncMongoClient
import os 
from dotenv import load_dotenv

load_dotenv() # para que lea el .env

client = AsyncMongoClient(os.getenv("MONGO_URL", "mongodb://localhost:27017"))
db = client["chatbot"]  # Reemplaza "mydatabase" con el nombre de tu base de datos

sessions = db["sessions"]