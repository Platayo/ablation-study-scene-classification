"""Gradio web demo: upload a photo, get the five most likely scene categories."""
try:                      # Hugging Face ZeroGPU: import spaces before torch; a GPU is attached while classify() runs
    import spaces
    gpu, ZERO = spaces.GPU, True
except ImportError:
    gpu, ZERO = (lambda f: f), False
import time
import torch
import gradio as gr
DEVICE = "cuda" if (ZERO or torch.cuda.is_available()) else "cpu"

from scene_model import SceneEnsemble
ENS = SceneEnsemble(DEVICE)


@gpu
def classify(img):
    if img is None:
        return {}, ""
    t0 = time.perf_counter()
    res = ENS.top5(img)
    ms = (time.perf_counter() - t0) * 1000
    return dict(res), f"Ensemble of {len(ENS.models)} networks × 2 views (image + mirror) · {ms:.0f} ms"


with gr.Blocks(title="Scene classifier") as demo:
    gr.Markdown("# Scene classifier\nUpload a photo of a place. Six residual networks, trained from scratch on 90,000 "
                "images of 100 scene categories (128 × 128 pixels), vote on the five most likely scenes.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Photo")
        with gr.Column():
            out = gr.Label(num_top_classes=5, label="Top-5 scenes")
            info = gr.Markdown()
    gr.Button("Classify", variant="primary").click(classify, inp, [out, info])
    inp.upload(classify, inp, [out, info])
    gr.Markdown("Stat 766 final project, Kansas State University. Rutendo Mhangami and Gideon Oke.")

if __name__ == "__main__":
    demo.launch()
