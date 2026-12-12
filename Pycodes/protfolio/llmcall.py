
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Fetch available models
models = client.models.list()

# Print model IDs
print("Available Groq Models:\n")

for model in models.data:
    print(model.id)
