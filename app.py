from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification
import os
import uvicorn

app = FastAPI()

# Model loading logic
model_dir = "./xlm-roberta-hinglish"
model_name = "xlm-roberta-base" # Fallback if local model is not available

try:
    if os.path.exists(model_dir):
        print(f"Loading local model from {model_dir}")
        try:
            tokenizer = XLMRobertaTokenizer.from_pretrained(model_dir)
        except Exception as e:
            print(f"Notice: Local tokenizer files not found ({e}). Loading base tokenizer instead...")
            tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)
        
        model = XLMRobertaForSequenceClassification.from_pretrained(model_dir)
    else:
        print(f"Local model not found. Proceeding with pretrained base model for demonstration.")
        tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)
        model = XLMRobertaForSequenceClassification.from_pretrained(model_name, num_labels=3)
except Exception as e:
    print(f"Error loading model: {e}")
    tokenizer = None
    model = None

# Set model to evaluation mode
if model:
    model.eval()

# Move model to appropriate device
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
if model:
    model.to(device)

class TextRequest(BaseModel):
    text: str

label_mapping = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

@app.post("/predict")
async def predict_sentiment(request: TextRequest):
    if not model or not tokenizer:
        raise HTTPException(status_code=500, detail="Model not loaded correctly.")
        
    text = request.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
        
    # Tokenize and predict
    inputs = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=128,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=1)
        
        # Get the predicted class and confidence
        predicted_class_id = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class_id].item()
        
    sentiment = label_mapping.get(predicted_class_id, "Unknown")
    
    # We add a warning if model is untrained
    is_untrained = not os.path.exists(model_dir)
        
    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 2),
        "warning": "The model has not been fine-tuned yet. Predictions are random." if is_untrained else None
    }

# Ensure static directory exists
os.makedirs("static", exist_ok=True)

# Mount static files to serve the frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
