from fastapi import FastAPI, Request
from pydantic import BaseModel  # Use Pydantic's BaseModel for request validation
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates  # Use Jinja2Templates for rendering HTML templates
from fastapi.responses import HTMLResponse  # Use HTMLResponse for returning HTML content
from fastapi.staticfiles import StaticFiles  # Use StaticFiles for serving static files 


# Initialize the FastAPI app
app = FastAPI(title="Text Summarization API", description="Text summarization using T5 model")


# Load the T5 model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

# Device
if torch.backends.mps.is_available():
  device = torch.device('mps')
elif torch.cuda.is_available():
  device = torch.device('cuda')
else:
  device = torch.device('cpu')

print("device:", device)
model.to(device)

# templates = Jinja2Templates(directory="templates")  # Specify the directory for HTML templates
templates = Jinja2Templates(directory=".")

# Input schema for dialogue => string
class DialogueInput(BaseModel):
    dialogue: str

# Clean the input text
def clean_data(text):
  text = re.sub(r"\r\n", " ", text)  # removing next line chars
  text = re.sub(r"\s+", " ", text)  # removing extra spaces
  text = re.sub(r"<.*?>", " ", text)  # removing html tags (<p>, <h>)
  text = text.strip().lower()  # removing start ad ending wali extra spaces
  return text

# Summarization function
def summarize_dialogue(dialogue : str) -> str:
  dialogue = clean_data(dialogue)  # clean

  # Tokenize
  inputs = tokenizer(
      dialogue,
      padding="max_length",
      max_length=512,
      truncation=True,
      return_tensors="pt"
  ).to(device)

  # Generate the summary => token ids
  model.to(device)
  targets = model.generate(
      input_ids=inputs["input_ids"],
      attention_mask=inputs["attention_mask"],
      max_length=150,
      num_beams=4,  # it will generate 4 diff outputs and then return the best one 
      early_stopping=True
  )

  # token ids convert to summary => decoding our outputs
  summary = tokenizer.decode(targets[0], skip_special_tokens=True) # EOS, SEP => special tokens
  return summary


# API endpoint for summarization
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")