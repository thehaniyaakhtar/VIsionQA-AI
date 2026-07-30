from transformers import (
    BlipProcessor, 
    BlipForConditionalGeneration,
    BlipForQuestionAnswering
)
import torch

# When the model opens for the first time, Blip ins installed, weights are loaded into memory

# Load the processor (prepare image for the model)
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Load the pretrained BLIP model
caption_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

vqa_model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

# Put the model in evaluation mode since only predictions are made
caption_model.eval()
vqa_model.eval()

def generate_caption(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        output = caption_model.generate(**inputs)

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption

# passing 2 pieces of information
def answer_question(image, question):
    
    inputs = processor(
        images = image,
        text = question,
        return_tensors = "pt"
    )
    
    with torch.no_grad():
        output = vqa_model.generate(**inputs)
        
    return processor.decode(
        output[0],
        skip_special_tokens = True
    )