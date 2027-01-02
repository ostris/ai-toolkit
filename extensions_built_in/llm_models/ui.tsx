// UI entries (training form + Generate page) for the models this package
// registers in AI_TOOLKIT_MODELS. Loaded at runtime by the UI, not bundled:
// see ui/src/extensions/README.md for the convention and the allowed imports.
import type { ModelArch } from "@/app/jobs/new/options";
import {
  defaultSampleConfig,
  defaultQwen25OmniSampleConfig,
} from "@/helpers/defaultSamples";

const defaultNameOrPath = "";

export const AI_TOOLKIT_UI_MODELS: ModelArch[] = [
  {
    name: "qwen25_omni",
    label: "Qwen2.5-Omni",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "ai-toolkit/Qwen2.5-Omni-7B/qwen2_5_omni_7b_convrot8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the single-file thinker ships convrot8 layers; requesting convrot8 keeps them as-is
      "config.process[0].model.qtype": ["convrot8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional and large (~54 MB per 300 s of audio)
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[512], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen2.5-Omni 7B thinker as a text-generating model: audio, image or
          video in, text out. Each dataset item is a media file (mp3, wav, flac,
          ogg, jpg, png, webp, mp4, ...) with a caption file next to it; the
          caption is the text the model learns to produce for that media. One
          dataset can mix all three kinds. Video files are used when Num Frames
          is above 1 and are seen as frames only (no audio track).
        </p>
        <p>
          The instruction in <code>model_kwargs.instruction</code> is the user
          turn for every training item; use the same wording when captioning
          with the trained LoRA. Samples take a media file per prompt and write
          the generated text as a .txt file.
        </p>
        <p>
          Media is encoded by the frozen audio and vision towers on the GPU each
          step, so Cache Latents to Disk can stay off (the cache is about 54 MB
          per 300 seconds of audio). Batch size is 1. The LoRA trains the text
          stack only. Watch <code>loss/ce</code>: next-token cross-entropy on
          the caption.
        </p>
      </div>
    ),
  },
  {
    name: "qwen35",
    label: "Qwen3.5",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "Comfy-Org/Qwen3.5/text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the int8 / W4A8 ComfyUI files keep their layers as-is; the bf16 files are quantized to this on load
      "config.process[0].model.qtype": ["convrot8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen3.5 (2B, 4B or 9B) as a text-generating vision-language model:
          image or video in, text out. Same architecture and training path as
          Qwen3.8. Each dataset item is a media file (jpg, png, webp, mp4, ...)
          with a caption file next to it; the caption is the text the model
          learns to produce for that media. Video files are used when Num
          Frames is above 1 and are seen as frames only (no audio).
        </p>
        <p>
          Name or Path takes any file from Comfy-Org/Qwen3.5/text_encoders:{" "}
          <code>qwen3.5_9b_int8_convrot</code> (default, about 10 GB),{" "}
          <code>qwen3.5_9b_w4a8_gptq</code> (about 7 GB) or{" "}
          <code>qwen3.5_2b_bf16</code> / <code>qwen3.5_4b_bf16</code> /{" "}
          <code>qwen3.5_9b_bf16</code>. The quantized files run in their own
          format; the bf16 files are quantized to the selected type on load
          (turn Quantize off to keep them in bf16). Generation uses the MTP draft
          head for speculative decoding (<code>model_kwargs.mtp_depth</code>,
          default 3) and CUDA-graph decode steps.
        </p>
        <p>
          The instruction in <code>model_kwargs.instruction</code> is the user
          turn for every training item; use the same wording when captioning
          with the trained LoRA. Thinking mode is off by default
          (<code>model_kwargs.enable_thinking</code>). Batch size is 1; the LoRA
          trains the text stack only. Watch <code>loss/ce</code>: next-token
          cross-entropy on the caption.
        </p>
      </div>
    ),
  },
  {
    name: "qwen38",
    label: "Qwen3.8 27B",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "Comfy-Org/Qwen3.8-27B/text_encoders/qwen3.8_27b_w4a8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the ComfyUI file ships W4A8 (int4 codebook weights, int8 activations); requesting it keeps the layers as-is
      "config.process[0].model.qtype": ["convrotw4a8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen3.8 27B as a text-generating vision-language model: image or video
          in, text out. Each dataset item is a media file (jpg, png, webp, mp4,
          ...) with a caption file next to it; the caption is the text the model
          learns to produce for that media. Video files are used when Num Frames
          is above 1 and are seen as frames only (no audio).
        </p>
        <p>
          The default weights are the ComfyUI W4A8 file (4-bit codebook weights,
          8-bit activations, about 17 GB) and are run in that format: a fused
          int4 decode kernel for generation, int8 tensor-core GEMMs for training.
          Generation uses the model&apos;s MTP draft head for speculative decoding
          (<code>model_kwargs.mtp_depth</code>, default 3) and CUDA-graph decode
          steps.
        </p>
        <p>
          The instruction in <code>model_kwargs.instruction</code> is the user
          turn for every training item; use the same wording when captioning
          with the trained LoRA. Thinking mode is off by default
          (<code>model_kwargs.enable_thinking</code>). Batch size is 1; the LoRA
          trains the text stack only. Watch <code>loss/ce</code>: next-token
          cross-entropy on the caption.
        </p>
      </div>
    ),
  },
  {
    name: "qwen4",
    label: "Qwen4 35B-A3B",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "ai-toolkit/Qwen4-35B-A3B/text_encoders/qwen4_35b_a3b_w4a8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the file is already W4A8 (int4 codebook weights and expert banks, int8 activations)
      "config.process[0].model.qtype": ["convrotw4a8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen4 35B-A3B (a mixture-of-experts model: 35B parameters, about 3B
          active per token) as a text-generating vision-language model: image or
          video in, text out. Each dataset item is a media file (jpg, png, webp,
          mp4, ...) with a caption file next to it; the caption is the text the
          model learns to produce for that media. Video files are used when Num
          Frames is above 1 and are seen as frames only (no audio).
        </p>
        <p>
          The default checkpoint is our own W4A8 repack in the ComfyUI layout
          (4-bit codebook weights and expert banks, 8-bit activations), about
          43 GB, downloaded into the text_encoders folder as{" "}
          <code>qwen4_35b_a3b_w4a8.safetensors</code> on first use. Generation
          uses the model&apos;s
          MTP draft head for speculative decoding
          (<code>model_kwargs.mtp_depth</code>, default 2) and CUDA-graph decode
          steps.
        </p>
        <p>
          The instruction in <code>model_kwargs.instruction</code> is the user
          turn for every training item; use the same wording when captioning
          with the trained LoRA. Thinking mode is off by default
          (<code>model_kwargs.enable_thinking</code>). Batch size is 1; the LoRA
          trains the text stack&apos;s projections (the routed expert banks stay
          frozen). Watch <code>loss/ce</code>: next-token cross-entropy on the
          caption.
        </p>
      </div>
    ),
  },
  {
    name: "muse_glimmer",
    label: "Muse Glimmer 1.5 30B",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "ai-toolkit/Muse-Glimmer-1.5-30B/text_encoders/muse_glimmer_1.5_30b_w4a8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the default file is W4A8 (int4 codebook weights, int8 activations); requesting it keeps the layers as-is
      "config.process[0].model.qtype": ["convrotw4a8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Muse Glimmer 1.5 30B as a text-generating vision-language model: image
          or video in, text out. Each dataset item is a media file (jpg, png,
          webp, mp4, ...) with a caption file next to it; the caption is the text
          the model learns to produce for that media. Video files are used when
          Num Frames is above 1 and are seen as frames only (no audio), two per
          second.
        </p>
        <p>
          The default weights are a single W4A8 file (4-bit codebook weights,
          8-bit activations, about 20 GB) that ComfyUI loads too. It includes the
          DFlash drafter, used for speculative decoding of samples
          (<code>model_kwargs.mtp_depth</code>, tokens drafted per step, default
          7), with CUDA-graph decode steps.
        </p>
        <p>
          The instruction in <code>model_kwargs.instruction</code> is the user
          turn for every training item; use the same wording when captioning
          with the trained LoRA. Reasoning is off by default
          (<code>model_kwargs.enable_thinking</code>). Batch size is 1; the LoRA
          trains the text stack only. Watch <code>loss/ce</code>: next-token
          cross-entropy on the caption.
        </p>
      </div>
    ),
  },
];
