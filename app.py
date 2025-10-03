# =======================
# Required Libraries
# =======================
from flask import Flask, render_template, request
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from PIL import Image
import torch
import io
import base64

# =======================
# Flask App Setup
# =======================
app = Flask(__name__)

# =======================
# Load Models
# =======================

# Load text-to-image model
text2img_pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16
).to("cuda")

# Load image-to-image model
img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Memory optimizations
text2img_pipe.enable_attention_slicing()
text2img_pipe.enable_vae_slicing()
img2img_pipe.enable_attention_slicing()
img2img_pipe.enable_vae_slicing()

# Optional: Enable offloading (only if needed)
# text2img_pipe.enable_model_cpu_offload()
# img2img_pipe.enable_model_cpu_offload()

# =======================
# Base64 Encoding for HTML
# =======================
@app.template_filter("b64encode")
def b64encode_filter(data):
    return base64.b64encode(data).decode('utf-8')

# =======================
# Routes
# =======================
@app.route("/", methods=["GET", "POST"])
def generate():
    if request.method == "POST":
        prompt = request.form["prompt"]
        uploaded_image = request.files["image"]

        try:
            # Clear VRAM
            torch.cuda.empty_cache()

            if uploaded_image and uploaded_image.filename:
                # Resize image to 256x256 to reduce memory usage
                image = Image.open(uploaded_image).convert("RGB").resize((256, 256))

                result = img2img_pipe(
                    prompt=prompt,
                    image=image,
                    strength=0.6,
                    guidance_scale=5.0,
                    num_inference_steps=12
                )
            else:
                # Text-to-Image generation
                result = text2img_pipe(
                    prompt=prompt,
                    height=256,
                    width=256,
                    num_inference_steps=12,
                    guidance_scale=5.0
                )

            # Convert output to base64
            output_img = result.images[0]
            img_io = io.BytesIO()
            output_img.save(img_io, "PNG")
            img_io.seek(0)

            return render_template("index.html", image_data=img_io.read())

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return render_template("index.html", image_data=None,
                                   error="⚠️ CUDA out of memory. Try lowering prompt complexity or restarting the app.")

        except Exception as e:
            return render_template("index.html", image_data=None,
                                   error=f"⚠️ Unexpected error: {str(e)}")

    return render_template("index.html", image_data=None)

# =======================
# Main Entry Point
# =======================
if __name__ == "__main__":
    app.run(debug=True)
