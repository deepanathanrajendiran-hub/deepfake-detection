import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path
import random
from tqdm import tqdm

def main():
    # Output directory
    output_dir = Path("/workspace/deepfake-detection/data/sd_faces")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Stable Diffusion
    print("Loading Stable Diffusion model...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None
    ).to("cuda")
    
    # Enable memory optimization
    pipe.enable_attention_slicing()
    
    # Diverse prompts for face generation
    prompts = [
        "professional headshot photo of a person, high quality, detailed face",
        "portrait photograph of a young woman, studio lighting, sharp focus",
        "portrait photograph of a young man, natural lighting, detailed",
        "professional corporate headshot, business attire, neutral background",
        "casual portrait photo of a person smiling, natural light",
        "portrait of a middle-aged woman, professional photo, sharp",
        "portrait of a middle-aged man, high resolution, detailed face",
        "photo portrait of an elderly person, dignified, high quality",
        "LinkedIn profile photo, professional, clean background",
        "passport style photo of a person, front facing, neutral expression",
    ]
    
    negative_prompt = "cartoon, anime, drawing, painting, illustration, bad quality, blurry, deformed, ugly, bad anatomy"
    
    # Generate images
    num_images = 500
    print(f"Generating {num_images} SD faces...")
    
    for i in tqdm(range(num_images)):
        prompt = random.choice(prompts)
        seed = random.randint(0, 999999)
        generator = torch.Generator("cuda").manual_seed(seed)
        
        try:
            image = pipe(
                prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=30,
                guidance_scale=7.5,
                generator=generator
            ).images[0]
            
            # Save image
            image.save(output_dir / f"sd_face_{i:04d}.png")
            
        except Exception as e:
            print(f"Error generating image {i}: {e}")
            continue
    
    print(f"\nDone! Generated images saved to {output_dir}")
    print(f"Total images: {len(list(output_dir.glob('*.png')))}")


if __name__ == "__main__":
    main()
