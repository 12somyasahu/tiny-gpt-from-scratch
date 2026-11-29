"""Gradio web demo for TinyGPT with temperature and top-k controls."""

from __future__ import annotations

import argparse
from pathlib import Path
import gradio as gr
import torch

from tiny_gpt.config import load_config
from tiny_gpt.model import TinyGPT
from tiny_gpt.tokenizer import BPETokenizer
from tiny_gpt.train import load_checkpoint


def build_demo(config_path: str = "configs/default.yaml", checkpoint_path: str = "checkpoints/best.pt") -> gr.Blocks:
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BPETokenizer.load(cfg.tokenizer.save_path)
    model = TinyGPT(cfg.model).to(device)
    load_checkpoint(Path(checkpoint_path), model, device=device)
    model.eval()

    def generate_text(prompt: str, max_new_tokens: int, temperature: float, top_k: int) -> str:
        if not prompt.strip():
            return "Please enter a prompt."
        ids = tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            x,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k) if int(top_k) > 0 else None,
            eos_id=tokenizer.eos_id,
        )[0].tolist()
        return tokenizer.decode(out_ids, skip_special_tokens=True)

    with gr.Blocks(title="TinyGPT from Scratch") as demo:
        gr.Markdown("# TinyGPT from Scratch (12.3M params)")
        gr.Markdown("Trained from random weights on a TinyStories subset using a custom BPE tokenizer.")
        with gr.Row():
            with gr.Column():
                prompt_in = gr.Textbox(
                    label="Prompt",
                    value="Once upon a time, a little girl named Lily",
                    lines=3,
                )
                temp_in = gr.Slider(0.0, 2.0, value=0.8, step=0.05, label="Temperature (0 = greedy)")
                topk_in = gr.Slider(0, 200, value=40, step=5, label="Top-K (0 = disabled)")
                tokens_in = gr.Slider(10, 220, value=120, step=10, label="Max New Tokens")
                btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                output_box = gr.Textbox(label="Generated Story", lines=12)

        btn.click(generate_text, inputs=[prompt_in, tokens_in, temp_in, topk_in], outputs=output_box)
        gr.Examples(
            examples=[
                ["Once upon a time, a little girl named Lily", 120, 0.8, 40],
                ["One day, a small dog found a shiny", 120, 0.7, 30],
                ["The cat sat on the mat and", 100, 0.0, 0],
            ],
            inputs=[prompt_in, tokens_in, temp_in, topk_in],
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Gradio demo for TinyGPT.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo = build_demo(args.config, args.checkpoint)
    demo.launch(share=args.share)
