
import re
def clean_text(text):
    text=re.sub(r'http\S+','',str(text))
    return text.lower().strip()
