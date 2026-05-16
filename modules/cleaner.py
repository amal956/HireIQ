import re

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\S+', ' ', text)       
    text = re.sub(r'\S+@\S+', ' ', text)                
    text = re.sub(r'[^\w\s]', ' ', text)                
    text = re.sub(r'\d{7,}', ' ', text)                 
    text = re.sub(r'\s+', ' ', text).strip()            
    return text.lower()