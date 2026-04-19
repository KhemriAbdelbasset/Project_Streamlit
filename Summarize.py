import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import streamlit as st
import torch
from transformers import BartForConditionalGeneration, BartTokenizer

# -------------------
# Device setup
# -------------------
device = torch.device("cpu")

# -------------------
# Load model + tokenizer
# -------------------
model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")

model.to(device)
model.eval()

# -------------------
# Summarization function
# -------------------
def summarize(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    # ensure same device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_length=60,
            min_length=20,
            num_beams=4
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -------------------
# Streamlit UI
# -------------------
st.title("AI Text Summarizer")

user_input = st.text_area("Enter text:")

if st.button("Summarize"):
    if user_input.strip():
        summary = summarize(user_input)
        st.write(summary)
    else:
        st.warning("Please enter some text.")