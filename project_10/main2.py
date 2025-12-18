"""
Vision Encoder Decoder

https://huggingface.co/models?pipeline_tag=image-to-text

ViT: Vision Transformer

"""

# import libraries
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer # model, gorsel processer ve tokenizer
from PIL import Image # gorseli acmak ve islemek icin
import requests # internetten gorsel indirmek
import torch # pytorch modelin calismasi icin

# model, processer ve tokenizer yukle
model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning") # encoder: vision transformer (vit) - decoder: gpt2 

# ViT Processor
processor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning") # gorseli normalize etmek, yeniden boyutlandirmak ve tensore cevirmek

# Auto tokenizer
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning") # gpt2 decoder tarafindan olusturulan tokenlari metne cevirmek icin kullanilir

# Gorsel url and request
img_url = "https://images.pexels.com/photos/15043406/pexels-photo-15043406.jpeg?_gl=1*auo5mc*_ga*MTAzNTc2NTQxOS4xNzUwODU3MDE5*_ga_8JE65Q40S6*czE3NTA4ODkyNzckbzIkZzAkdDE3NTA4ODkyNzckajYwJGwwJGgw"
img_url = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg"
image = Image.open(requests.get(img_url, stream = True).raw).convert("RGB")

# gorseli modele uygun hale getir.
pixel_values = processor(images = image, return_tensors = "pt").pixel_values

# modeli uygun cihaza gonder
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
pixel_values = pixel_values.to(device)

# modeli calistiralim
output_ids = model.generate(pixel_values, max_length = 32)

# sonuclari ekrana yazdir
caption = tokenizer.decode(output_ids[0], skip_special_tokens = True)
print("ViT-GPT2 aciklamasi: ",caption)