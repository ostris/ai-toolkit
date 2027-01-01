import torch
from diffusers import ZImagePipeline


def main():
    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
    )
    pipe.to("cuda")

    # Optional: enable Flash Attention when supported by your GPU and Diffusers install.
    # pipe.transformer.set_attention_backend("flash")

    # Optional: compile the transformer to speed up later inference runs.
    # pipe.transformer.compile()

    # Optional: use CPU offloading on memory-constrained GPUs instead of pipe.to("cuda").
    # pipe.enable_model_cpu_offload()

    prompt = (
        "Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, "
        "red floral forehead pattern. Elaborate high bun, golden phoenix headdress, "
        "red flowers, beads. Holds round folding fan with lady, trees, bird. "
        "Neon lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. "
        "Soft-lit outdoor night background, silhouetted tiered pagoda (西安大雁塔), "
        "blurred colorful distant lights."
    )

    image = pipe(
        prompt=prompt,
        height=1024,
        width=1024,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=torch.Generator("cuda").manual_seed(42),
    ).images[0]
    image.save("example.png")


if __name__ == "__main__":
    main()
