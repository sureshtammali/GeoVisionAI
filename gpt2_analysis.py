from transformers import GPT2LMHeadModel, GPT2Tokenizer

def generate_analysis_with_gpt2(segmentation_stats):
    """Use GPT-2 to generate detailed analysis text from segmentation statistics"""
    try:
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        model = GPT2LMHeadModel.from_pretrained('gpt2')
        
        # Create prompt from segmentation data
        prompt = f"Satellite image analysis shows {segmentation_stats['dominant_class']} covering {segmentation_stats['percentage']}% of the area. Environmental impact:"
        
        inputs = tokenizer.encode(prompt, return_tensors='pt')
        outputs = model.generate(inputs, max_length=100, num_return_sequences=1, temperature=0.7)
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    except:
        return "GPT-2 analysis unavailable"