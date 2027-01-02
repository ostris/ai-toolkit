import React from 'react';
import { ConfigDoc } from '@/types';
import { IoFlaskSharp } from 'react-icons/io5';

const docs: { [key: string]: ConfigDoc } = {
  'config.process[0].model.assistant_lora_strength': {
    title: 'MOSS Training Adapter Strength',
    description: (
      <>
        Signed strength of the fixed MOSS training adapter. Defaults to 1. Use -1 to subtract an adapter
        already merged at strength 1 into your checkpoint. Samples reverse this adjustment, using the
        checkpoint as loaded plus your newly trained network. Use 0 to disable the adapter.
        The exact adapter and original merge strength must match; quantized merges are approximate.
      </>
    ),
  },
  'config.name': {
    title: 'Training Name',
    description: (
      <>
        The name of the training job. This name will be used to identify the job in the system and will the the filename
        of the final model. It must be unique and can only contain alphanumeric characters, underscores, and dashes. No
        spaces or special characters are allowed.
      </>
    ),
  },
  gpuids: {
    title: 'GPU ID',
    description: (
      <>
        This is the GPU that will be used for training. Only one GPU can be used per job at a time via the UI currently.
        However, you can start multiple jobs in parallel, each using a different GPU.
      </>
    ),
  },
  'config.process[0].trigger_word': {
    title: 'Trigger Word',
    description: (
      <>
        Optional: This will be the word or token used to trigger your concept or character.
        <br />
        <br />
        When using a trigger word, If your captions do not contain the trigger word, it will be added automatically the
        beginning of the caption. If you do not have captions, the caption will become just the trigger word. If you
        want to have variable trigger words in your captions to put it in different spots, you can use the{' '}
        <code>{'[trigger]'}</code> placeholder in your captions. This will be automatically replaced with your trigger
        word.
        <br />
        <br />
        Each dataset can also have its own trigger word, which overrides this one for that dataset. This trigger word is
        never added to the captions of regularization datasets, it only replaces <code>{'[trigger]'}</code> placeholders
        in them. To add a trigger word to a regularization dataset, set it on the dataset itself.
        <br />
        <br />
        Trigger words will not automatically be added to your test prompts, so you will need to either add your trigger
        word manually or use the
        <code>{'[trigger]'}</code> placeholder in your test prompts as well.
      </>
    ),
  },
  'config.process[0].model.name_or_path': {
    title: 'Name or Path',
    description: (
      <>
        The name of a diffusers repo on Huggingface or the local path to the base model you want to train from. The
        folder needs to be in diffusers format for most models. For some models, such as SDXL and SD1, you can put the
        path to an all in one safetensors checkpoint here.
      </>
    ),
  },
  'datasets.trigger_word': {
    title: 'Dataset Trigger Word',
    description: (
      <>
        Optional: A trigger word for this dataset only. When set, it overrides the main trigger word for this dataset,
        and the main trigger word will not be added to its captions. Leave it empty to use the main trigger word, which
        is shown as the placeholder.
        <br />
        <br />
        It works the same way as the main trigger word. If a caption does not contain it, it is added to the beginning
        of the caption, and any <code>{'[trigger]'}</code> placeholder in the captions is replaced with it. This is
        useful for training multiple concepts or characters at once, with a dataset and trigger word for each.
        <br />
        <br />
        For regularization datasets, a trigger word set here is still added to the captions. The main trigger word is
        never added to them, it only replaces <code>{'[trigger]'}</code> placeholders.
        <br />
        <br />
        In your sample prompts, <code>{'[trigger]'}</code> only works for the main trigger word. To use this one in a
        sample prompt, type the actual word.
      </>
    ),
  },
  'datasets.control_path': {
    title: 'Control Dataset',
    description: (
      <>
        The control dataset needs to have files that match the filenames of your training dataset. They should be
        matching file pairs. These images are fed as control/input images during training. The control images will be
        resized to match the training images.
      </>
    ),
  },
  'datasets.multi_control_paths': {
    title: 'Multi Control Dataset',
    description: (
      <>
        The control dataset needs to have files that match the filenames of your training dataset. They should be
        matching file pairs. These images are fed as control/input images during training.
        <br />
        <br />
        For multi control datasets, the controls will all be applied in the order they are listed. If the model does not
        require the images to be the same aspect ratios, such as with Qwen/Qwen-Image-Edit-2509, then the control images
        do not need to match the aspect size or aspect ratio of the target image and they will be automatically resized
        to the ideal resolutions for the model / target images.
      </>
    ),
  },
  'datasets.num_frames': {
    title: 'Number of Frames',
    description: (
      <>
        This sets the number of frames to shrink videos to for a video dataset. If this dataset is images, set this to 1
        for one frame. If your dataset is only videos, frames will be extracted evenly spaced from the videos in the
        dataset.
        <br />
        <br />
        It is best to trim your videos to the proper length before training. Wan is 16 frames a second. Doing 81 frames
        will result in a 5 second video. So you would want all of your videos trimmed to around 5 seconds for best
        results.
        <br />
        <br />
        Example: Setting this to 81 and having 2 videos in your dataset, one is 2 seconds and one is 90 seconds long,
        will result in 81 evenly spaced frames for each video making the 2 second video appear slow and the 90second
        video appear very fast.
      </>
    ),
  },
  'datasets.do_i2v': {
    title: 'Do I2V',
    description: (
      <>
        For video models that can handle both I2V (Image to Video) and T2V (Text to Video), this option sets this
        dataset to be trained as an I2V dataset. This means that the first frame will be extracted from the video and
        used as the start image for the video. If this option is not set, the dataset will be treated as a T2V dataset.
      </>
    ),
  },
  'datasets.do_audio': {
    title: 'Do Audio',
    description: (
      <>
        For models that support audio with video, this option will load the audio from the video and resize it to match
        the video sequence. Since the video is automatically resized, the audio may drop or raise in pitch to match the
        new speed of the video. It is important to prep your dataset to have the proper length before training.
      </>
    ),
  },
  'datasets.audio_normalize': {
    title: 'Audio Normalize',
    description: (
      <>
        When loading audio, this will normalize the audio volume to the max peaks. Useful if your dataset has varying
        audio volumes. Warning, do not use if you have clips with full silence you want to keep, as it will raise the
        volume of those clips.
      </>
    ),
  },
  'datasets.audio_preserve_pitch': {
    title: 'Audio Preserve Pitch',
    description: (
      <>
        When loading audio to match the number of frames requested, this option will preserve the pitch of the audio if
        the length does not match training target. It is recommended to have a dataset that matches your target length,
        as this option can add sound distortions.
      </>
    ),
  },
  'datasets.flip': {
    title: 'Flip X and Flip Y',
    description: (
      <>
        You can augment your dataset on the fly by flipping the x (horizontal) and/or y (vertical) axis. Flipping a
        single axis will effectively double your dataset. It will result it training on normal images, and the flipped
        versions of the images. This can be very helpful, but keep in mind it can also be destructive. There is no
        reason to train people upside down, and flipping a face can confuse the model as a person's right side does not
        look identical to their left side. For text, obviously flipping text is not a good idea.
        <br />
        <br />
        Control images for a dataset will also be flipped to match the images, so they will always match on the pixel
        level.
      </>
    ),
  },
  'train.unload_text_encoder': {
    title: 'Unload Text Encoder',
    description: (
      <>
        Unloading text encoder will cache the trigger word and the sample prompts and unload the text encoder from the
        GPU. Captions in for the dataset will be ignored
      </>
    ),
  },
  'train.cache_text_embeddings': {
    title: 'Cache Text Embeddings',
    description: (
      <>
        <small>(experimental)</small>
        <br />
        Caching text embeddings will process and cache all the text embeddings from the text encoder to the disk. The
        text encoder will be unloaded from the GPU. This does not work with things that dynamically change the prompt
        such as trigger words, caption dropout, etc.
      </>
    ),
  },
  'model.multistage': {
    title: 'Stages to Train',
    description: (
      <>
        Some models have multi stage networks that are trained and used separately in the denoising process. Most
        common, is to have 2 stages. One for high noise and one for low noise. You can choose to train both stages at
        once or train them separately. If trained at the same time, The trainer will alternate between training each
        model every so many steps and will output 2 different LoRAs. If you choose to train only one stage, the trainer
        will only train that stage and output a single LoRA.
      </>
    ),
  },
  'train.switch_boundary_every': {
    title: 'Switch Boundary Every',
    description: (
      <>
        When training a model with multiple stages, this setting controls how often the trainer will switch between
        training each stage.
        <br />
        <br />
        For low vram settings, the model not being trained will be unloaded from the gpu to save memory. This takes some
        time to do, so it is recommended to alternate less often when using low vram. A setting like 10 or 20 is
        recommended for low vram settings.
        <br />
        <br />
        The swap happens at the batch level, meaning it will swap between a gradient accumulation steps. To train both
        stages in a single step, set them to switch every 1 step and set gradient accumulation to 2.
      </>
    ),
  },
  'train.force_first_sample': {
    title: 'Force First Sample',
    description: (
      <>
        This option will force the trainer to generate samples when it starts. The trainer will normally only generate a
        first sample when nothing has been trained yet, but will not do a first sample when resuming from an existing
        checkpoint. This option forces a first sample every time the trainer is started. This can be useful if you have
        changed sample prompts and want to see the new prompts right away.
      </>
    ),
  },
  'model.layer_offloading': {
    title: (
      <>
        Layer Offloading{' '}
        <span className="text-yellow-500">
          ( <IoFlaskSharp className="inline text-yellow-500" name="Experimental" /> Experimental)
        </span>
      </>
    ),
    description: (
      <>
        This is an experimental feature based on{' '}
        <a className="text-blue-500" href="https://github.com/lodestone-rock/RamTorch" target="_blank">
          RamTorch
        </a>
        . This feature is early and will have many updates and changes, so be aware it may not work consistently from
        one update to the next. It will also only work with certain models.
        <br />
        <br />
        Layer Offloading uses the CPU RAM instead of the GPU ram to hold most of the model weights. This allows training
        a much larger model on a smaller GPU, assuming you have enough CPU RAM. This is slower than training on pure GPU
        RAM, but CPU RAM is cheaper and upgradeable. You will still need GPU RAM to hold the optimizer states and LoRA
        weights, so a larger card is usually still needed.
        <br />
        <br />
        You can also select the percentage of the layers to offload. It is generally best to offload as few as possible
        (close to 0%) for best performance, but you can offload more if you need the memory.
      </>
    ),
  },
  'model.qie.match_target_res': {
    title: 'Match Target Res',
    description: (
      <>
        This setting will make the control images match the resolution of the target image. The official inference
        example for Qwen-Image-Edit-2509 feeds the control image is at 1MP resolution, no matter what size you are
        generating. Doing this makes training at lower res difficult because 1MP control images are fed in despite how
        large your target image is. Match Target Res will match the resolution of your target to feed in the control
        images allowing you to use less VRAM when training with smaller resolutions. You can still use different aspect
        ratios, the image will just be resizes to match the amount of pixels in the target image.
      </>
    ),
  },
  'train.diff_output_preservation': {
    title: 'Differential Output Preservation',
    description: (
      <>
        Differential Output Preservation (DOP) is a technique to help preserve class of the trained concept during
        training. For this, you must have a trigger word set to differentiate your concept from its class. For instance,
        You may be training a woman named Alice. Your trigger word may be "Alice". The class is "woman", since Alice is
        a woman. We want to teach the model to remember what it knows about the class "woman" while teaching it what is
        different about Alice. During training, the trainer will make a prediction with your LoRA bypassed and your
        trigger word in the prompt replaced with the class word. Making "photo of Alice" become "photo of woman". This
        prediction is called the prior prediction. Each step, we will do the normal training step, but also do another
        step with this prior prediction and the class prompt in order to teach our LoRA to preserve the knowledge of the
        class. This should not only improve the performance of your trained concept, but also allow you to do things
        like "Alice standing next to a woman" and not make both of the people look like Alice.
      </>
    ),
  },
  'train.blank_prompt_preservation': {
    title: 'Blank Prompt Preservation',
    description: (
      <>
        Blank Prompt Preservation (BPP) is a technique to help preserve the current models knowledge when unprompted.
        This will not only help the model become more flexible, but will also help the quality of your concept during
        inference, especially when a model uses CFG (Classifier Free Guidance) on inference. At each step during
        training, a prior prediction is made with a blank prompt and with the LoRA disabled. This prediction is then
        used as a target on an additional training step with a blank prompt, to preserve the model's knowledge when no
        prompt is given. This helps the model to not overfit to the prompt and retain its generalization capabilities.
      </>
    ),
  },
  'train.pool_datasets': {
    title: 'Pool Datasets',
    description: (
      <>
        Off by default. Only useful when you have numerous datasets.
        <br />
        <br />
        Normally every dataset is loaded as its own unit with its own buckets, so each batch is built from a single
        dataset and each dataset keeps its own loader threads. With many datasets this means batches never mix images
        from different folders and the number of loader threads grows with the dataset count.
        <br />
        <br />
        Pooling merges all of your datasets into one shared set of buckets. Images from different folders that land in
        the same bucket are mixed together in the same batch, and only one set of loader threads is used for the whole
        pool. Regularization datasets are pooled separately from your training datasets, never together.
        <br />
        <br />
        Each dataset keeps its own settings (captions, control images, repeats, flips, scale, resolution). Datasets whose
        settings would not collate into one batch (for example a different number of control images, video vs image,
        or different caching) are automatically kept in separate buckets within the pool. Datasets with different
        batch sizes are pooled separately, one pool per batch size.
      </>
    ),
  },
  'train.do_differential_guidance': {
    title: 'Differential Guidance',
    description: (
      <>
        Differential Guidance will amplify the difference of the model prediction and the target during training to make
        a new target. Differential Guidance Scale will be the multiplier for the difference. This is still experimental,
        but in my tests, it makes the model train faster, and learns details better in every scenario I have tried with
        it.
        <br />
        <br />
        The idea is that normal training inches closer to the target but never actually gets there, because it is
        limited by the learning rate. With differential guidance, we amplify the difference for a new target beyond the
        actual target, this would make the model learn to hit or overshoot the target instead of falling short.
        <br />
        <br />
        <img src="/imgs/diff_guidance.png" alt="Differential Guidance Diagram" className="max-w-full mx-auto" />
      </>
    ),
  },
  'train.do_signal_correction_noise': {
    title: 'Signal Correction Noise',
    description: (
      <>
        Signal Correction Noise mixes a scaled, inverted copy of the target latent into the training noise before
        adding it to the image. The goal is to force the model to produce a stronger, more decisive signal in its
        predictions.
        <br />
        <br />
        During normal training, the noisy input already contains part of the clean image, which lets the model lean on
        that existing signal rather than pushing hard toward the target. By subtracting a portion of the latent from
        the noise, the model has to work harder to recover the image and counter the inverted signal, resulting in
        stronger signal output at inference.
        <br />
        <br />
        The strength is automatically tapered by timestep so that it drops to zero at pure noise and never inverts the
        noisy input itself. Signal Correction Noise Scale controls how strong the effect is (default 0.1). Higher
        values push the model harder, but setting it too high can cause oversaturation or instability.
      </>
    ),
  },
  'train.gradient_checkpointing': {
    title: 'Gradient Checkpointing',
    description: (
      <>
        Enabled by default. Gradient Checkpointing dramatically reduces VRAM usage during training by discarding
        intermediate activations during the forward pass and recomputing them during the backward pass instead of
        keeping them all in GPU memory.
        <br />
        <br />
        The tradeoff is extra compute on every step, which makes training slower. If you have plenty of spare VRAM,
        turning this off can noticeably speed up training with identical results. If you run out of memory (OOM), leave
        it enabled.
      </>
    ),
  },
  'dataset.num_repeats': {
    title: 'Num Repeats',
    description: (
      <>
        Number of Repeats will allow you to repeate the items in a dataset multiple times. This is useful when you are
        using multiple datasets and want to balance the number of samples from each dataset. For instance, if you have a
        small dataset of 10 images and a large dataset of 100 images, you can set the small dataset to have 10 repeats
        to effectively make it 100 images, making the two datasets occour equally during training.
      </>
    ),
  },
  'train.audio_loss_multiplier': {
    title: 'Audio Loss Multiplier',
    description: (
      <>
        When training audio and video, sometimes the video loss is so great that it outweights the audio loss, causing
        the audio to become distorted. If you are noticing this happen, you can increase the audio loss multiplier to
        give more weight to the audio loss. You could try something like 2.0, 10.0 etc. Warning, setting this too high
        could overfit and damage the model.
      </>
    ),
  },
  'datasets.auto_frame_count': {
    title: 'Auto Frame Count',
    description: (
      <>
        This will automatically determine the number of frames to use for each video in your dataset instead of relying
        on a fixed num_frames. This allows you to include videos of different lengths in the dataset, and each video
        will be processed without speeding up or slowing down. Be careful about adding long videos into your dataset, as
        they use up more VRAM. This currently will not work with a batch size greater than 1.
      </>
    ),
  },
  'model.model_kwargs.instruction': {
    title: 'LLM Prompt',
    description: (
      <>
        The instruction the model is asked for every training item, as the user turn of the chat. The item's caption
        file is the answer it learns to give. Use the same wording when running the trained LoRA, and it is also what
        samples use when their own prompt is left blank.
      </>
    ),
  },
  'model.model_kwargs.kv_cache': {
    title: 'KV Cache',
    description: (
      <>
        This will enable KV Cache for control images in a model that supports it. LoRAs trained with this on need to
        also be inferenced with it, and vice versa. This does not speed up or slow down training, but on inference, the
        control images only need to be processed once for the entire generation, vs being processed for every step.
        Which leads to a significant speedup on inference.
      </>
    ),
  },
  'train.guidance_loss_target': {
    title: 'Guidance Loss Target',
    description: <>For contrastive guidance loss, this is the target CGF to amplify predictions to.</>,
  },
  'datasets.caption_dropout_rate': {
    title: 'Caption Dropout Rate',
    description: (
      <>
        Caption dropout rate is the probability that the caption for an image will be dropped (replaced with a blank
        caption) for any given training step. For example, a value of 0.05 will drop the caption around 5% of the time.
        Dropping captions helps the model learn the concept being trained without relying entirely on the caption, and
        helps preserve the model&apos;s ability to generate without a prompt. If a trigger word is set, the trigger word
        is still used when the caption is dropped, so the model still associates the dropped samples with your trigger
        word. Images without a trigger word, and regularization images without one set on their own dataset, drop to a
        fully blank caption.
        <br />
        <br />
        Caption dropout also works when caching text embeddings. An additional embedding for the dropout caption (blank,
        or the trigger word alone) is cached to disk alongside the normal one, and it is randomly swapped in at train
        time at this rate.
      </>
    ),
  },
  'config.process[0].caption.caption_prompt': {
    title: 'Caption Prompt',
    description: (
      <>
        The instruction sent to the captioning model for every file. It can contain special tokens that are replaced
        per file before the prompt is sent:
        <br />
        <br />
        <code>&lt;caption.ext&gt;</code> — inserts the text of the file next to the media file that has the same name
        and the given extension. For <code>/data/subfolder/img01.webp</code>, <code>&lt;caption.json&gt;</code> inserts
        the contents of <code>/data/subfolder/img01.json</code> and <code>&lt;caption.txt&gt;</code> inserts{' '}
        <code>img01.txt</code>. The file is inserted as plain text exactly as it is on disk (json included). If the file
        does not exist, the token is replaced with nothing.
        <br />
        <br />
        Example: <code>Rewrite this caption as a single sentence: &lt;caption.txt&gt;</code>
      </>
    ),
  },
  'config.process[0].caption.caption_grounding': {
    title: 'Caption Grounding',
    description: (
      <>
        Also records where the things named in the caption are in the image. After the caption is written, the model
        is asked a second time about the same image, with the caption&apos;s words numbered, and answers with a word
        range and a bounding box for each object or person the caption names.
        <br />
        <br />
        The caption file stays the plain caption. The boxes go in a second file next to it, named after the caption
        file: <code>img01.txt</code> gets <code>img01.boxes.txt</code>, <code>img01.caption</code> gets{' '}
        <code>img01.boxes.caption</code>. It has one line per located part of the caption:
        <br />
        <br />
        <code>[1, 2], [410, 80, 620, 260]</code>
        <br />
        <code>[5, 6], [50, 600, 480, 980], [520, 610, 940, 990]</code>
        <br />
        <br />
        Each line starts with a word range <code>[first, last]</code>: positions of the caption&apos;s words, split on
        spaces, counted from 0, both included (<code>[1, 2]</code> is &quot;blue bird&quot;). The lists after it are
        boxes <code>[x1, y1, x2, y2]</code> on a 0 to 1000 scale from the top left of the image. A range that names
        several things, like &quot;two people&quot;, has one box per thing. Scenery and anything that cannot be
        located is left out. A list of six or more numbers is a polygon{' '}
        <code>[x1, y1, x2, y2, x3, y3, ...]</code>: the captioner writes boxes only, polygons are drawn by hand in the
        dataset viewer.
        <br />
        <br />
        Images only: a video gets no boxes file. The second pass roughly doubles the time per image. Caption LoRAs and Thinking stay active during it; the system prompt is not used for it.
      </>
    ),
  },
  'config.process[0].caption.use_existing_caption': {
    title: 'Use Existing Caption',
    description: (
      <>
        Grounds the caption a file already has instead of writing a new one. For <code>/data/img01.webp</code> and
        Caption Extension <code>txt</code>, the text of <code>/data/img01.txt</code> is used as the caption, the
        caption prompt is skipped, and only the grounding pass runs. The caption file is left as it is and the boxes
        are saved next to it as <code>/data/img01.boxes.txt</code>.
        <br />
        <br />
        Without Recaption, an image that already has a boxes file is skipped, so a run only grounds the ones that are
        not grounded yet. With Recaption, every image is grounded again from its existing caption. A file with no
        caption, or an empty one, gets a new caption written and grounded as usual.
      </>
    ),
  },
  'config.process[0].caption.ground_again': {
    title: 'Ground Again',
    description: (
      <>
        Off: an image that already has a boxes file is skipped, so a run only grounds the ones that are not grounded
        yet. On: every image with a caption is grounded again and its boxes file is replaced.
        <br />
        <br />
        This captioner never writes captions. For <code>/data/img01.webp</code> and Caption Extension{' '}
        <code>txt</code> it reads the caption in <code>/data/img01.txt</code> and writes{' '}
        <code>/data/img01.boxes.txt</code> next to it. An image with no caption, or an empty one, is left out.
        <br />
        <br />
        The model is Ostris Caption Grounding 2B, downloaded to the models folder on first use. It is shown the image
        at up to 1024 x 1024 pixels and the caption with each word&apos;s position written before it (
        <code>0:A 1:blue 2:bird</code>), and answers in numbers only. A custom path can be another Qwen3.5 or
        Qwen3.8 27B model trained the same way; a stock model will not answer in the format this reads.
      </>
    ),
  },
};

export const getDoc = (key: string | null | undefined): ConfigDoc | null => {
  if (key && key in docs) {
    return docs[key];
  }
  return null;
};

export default docs;
