import React from 'react';
import { ConfigDoc } from '@/types';
import { IoFlaskSharp } from 'react-icons/io5';

const docs: { [key: string]: ConfigDoc } = {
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
  'insights.layer_history': {
    title: 'Layer Weight History',
    description: (
      <>
        Records the norm, mean and abs-max of every trainable tensor every &quot;Layer Norms Every&quot; steps, for the
        Layer Weight History panel on the Insights tab. The trajectory measures the weights as one object; this is the
        per-layer view that shows which tensor ran away when a run goes burnt. Costs three reductions over the
        trainable weights every N steps: negligible for a LoRA, a read of every trainable byte for a full finetune, so
        keep it coarser than Measure Every there. A job that predates this can be filled in from its checkpoints with
        the button on the panel.
      </>
    ),
  },
  'insights.capacity': {
    title: 'Capacity Probe',
    description: (
      <>
        Answers &quot;is my LoRA/LoKr too small, or is it the data?&quot;. Every 100 steps it measures how much of its
        rank each adapter module actually uses (SVD saturation), and every Gradient Probe steps it records, for a few
        layers, the full weight gradient the loss asks for and how much of it the adapter can follow, plus how much a
        2-16x bigger adapter could. Uses the normal training steps (hooks only), no extra passes.
      </>
    ),
  },
  'insights.caption_probe': {
    title: 'Caption Probe',
    description: (
      <>
        Every N training steps, predicts the batch being trained at that moment again (no gradients) with a blank
        caption, another image&apos;s caption and,
        when the text encoder is loaded, without the trigger word. Shows whether the model uses the captions, whether
        each caption fits its own image better than another one, and whether the trigger word is bound. Costs one to
        three extra forward passes per probe. Which images get probed depends on the dataset size: a given image is
        only checked when it happens to be in the batch on a probe step.
      </>
    ),
  },
  'insights.on_warning': {
    title: 'On Warning',
    description: (
      <>
        What to do on a clear warning sign: NaN/Inf gradients, a gradient spike, runaway update size, collapsing sample
        variety or samples copying training images. &quot;Save a checkpoint&quot; keeps a known-good point from just
        before things go wrong (at most once per 500 steps; it counts toward Max Step Saves to Keep like any save).
      </>
    ),
  },
  'insights.concept_prompt': {
    title: 'Concept Prompt',
    description: (
      <>
        Optional. A short description of what you are training, e.g. &quot;translucent slime skin&quot;. At every sample
        step a CLIP model (~600 MB, downloaded on first use, runs on CPU) scores the samples against it, so the Insights
        tab can show whether the model learns the concept or just copies the look of the dataset. Also add a sample
        prompt without the trigger word: it is used to measure concept bleed.
      </>
    ),
  },
  'insights.notify_url': {
    title: 'Notify URL',
    description: (
      <>
        Optional. On a warning, a short text message is POSTed here, e.g. an ntfy.sh topic URL to get a phone
        notification. Leave empty to send nothing.
      </>
    ),
  },
  'weighting.easy': {
    title: 'Turn Down Easy',
    description: (
      <>
        Images whose average noise-adjusted loss sits below the Easy Below threshold are considered learned and get
        their loss scaled toward Min Weight, so they stop being overtrained while the rest of the dataset catches up.
      </>
    ),
  },
  'weighting.boost': {
    title: 'Boost Hard',
    description: (
      <>
        Images above the Hard Above threshold whose difficulty is still dropping get their loss multiplied by up to Max
        Boost (proportional to how hard they are), so the model spends relatively more effort on what it has not
        learned yet but is making progress on.
      </>
    ),
  },
  'weighting.stuck': {
    title: 'Throttle Stuck',
    description: (
      <>
        Images above the Hard Above threshold that show no improvement for Stuck Windows evaluation windows in a row
        are usually mislabelled or broken. Their weight is cut by Stuck Weight for each further stuck window (down to
        Min Weight) so a bad caption stops poisoning the rest of training.
      </>
    ),
  },
  'weighting.easy_weight': {
    title: 'Min Weight',
    description: (
      <>
        The loss multiplier a fully-learned image is turned down to. Images ramp between this and ×1 as their
        difficulty approaches the Easy Below threshold. 0.5 = an already-learned image contributes half its usual
        gradient.
      </>
    ),
  },
  'weighting.easy_threshold': {
    title: 'Easy Below',
    description: (
      <>
        Average noise-adjusted loss (1.0 = as hard as a typical sample at the same timestep) at or below which an
        image counts as learned. Lower it to only down-weight clearly memorised images.
      </>
    ),
  },
  'weighting.hard_threshold': {
    title: 'Hard Above',
    description: (
      <>
        Average noise-adjusted loss at or above which an image counts as hard, making it eligible for the boost (if
        improving) or the stuck throttle (if not).
      </>
    ),
  },
  'weighting.max_boost': {
    title: 'Max Weight',
    description: <>Ceiling for the hard-but-improving multiplier. 1.5 means a hard image contributes at most 1.5× its usual gradient.</>,
  },
  'weighting.boost_gain': {
    title: 'Boost Gain',
    description: (
      <>
        How steeply the boost grows with difficulty: multiplier = 1 + gain × (difficulty − 1), capped at Max Weight.
        With gain 0.5, an image twice as hard as typical gets ×1.5.
      </>
    ),
  },
  'weighting.stuck_weight': {
    title: 'Stuck Weight',
    description: (
      <>
        The throttle applied per consecutive stuck window: after the first stuck windows, weight = stuck weight ^ n, so
        it shrinks harder the longer the image refuses to improve. 0.6 gives ×0.60, ×0.36, ×0.22, ... With Cumulative
        off this is instead the fixed weight a stuck image keeps (×0.6 forever).
      </>
    ),
  },
  'weighting.stuck_windows': {
    title: 'Stuck Windows',
    description: (
      <>
        How many consecutive evaluation windows without improvement before the throttle starts. Higher gives a
        slow-improving image more chances before being treated as stuck.
      </>
    ),
  },
  'weighting.min_samples': {
    title: 'Min Samples',
    description: (
      <>
        How many times an image must be trained inside one window before it is classified at all — below this its
        previous weight is kept. Only relevant for very small datasets or very short windows.
      </>
    ),
  },
  'weighting.window': {
    title: 'Window',
    description: (
      <>
        How often every image&apos;s difficulty is re-evaluated, in the unit picked by Window Unit: epochs (passes
        over the dataset) or steps (training steps, the same unit as the job&apos;s Steps setting). Left empty it
        defaults to Min Samples epochs — one epoch only shows each image once, so a window shorter than Min Samples
        epochs could never gather enough samples to judge anything. Shorter reacts faster but classifies on thinner
        evidence.
      </>
    ),
  },
  'weighting.window_unit': {
    title: 'Window Unit',
    description: (
      <>
        Epochs: the Window value counts full passes over the dataset, so the same value behaves the same whatever the
        dataset size. Steps: the Window value counts individual training steps instead, for fixed wall-clock-style
        re-evaluation on large datasets.
      </>
    ),
  },
  'weighting.easy_proportional': {
    title: 'Proportional (Easy)',
    description: (
      <>
        On (default): the weight is proportional to how easy the image is (ramping between Min Weight when fully
        learned and ×1 at the Easy Below threshold) and escalates the longer it stays easy — the window&apos;s value
        compounds with each consecutive easy window, down to Min Weight, so a permanently memorised image gradually
        fades out. Off: every easy image gets exactly Min Weight.
      </>
    ),
  },
  'weighting.boost_proportional': {
    title: 'Proportional (Hard)',
    description: (
      <>
        On (default): the boost is proportional to how hard the image is (1 + Boost Gain × (difficulty − 1)) and
        escalates the longer it keeps improving — the boost compounds with each consecutive improving window, capped
        at Max Weight. Off: every hard-but-improving image gets exactly Max Weight.
      </>
    ),
  },
  'weighting.stuck_cumulative': {
    title: 'Cumulative',
    description: (
      <>
        On (default): the stuck throttle deepens with every additional window without improvement (Stuck Weight ^ n),
        so a hopeless image fades out. Off: a stuck image simply drops to Stuck Weight and stays there — it is turned
        down but keeps training at a fixed reduced weight.
      </>
    ),
  },
  'insights.every': {
    title: 'Measure Every',
    description: (
      <>
        How often (in training steps, the same unit as the job&apos;s Steps setting) the trainable weights are measured
        for the Insights tab: update size, weight norm, direction consistency and a trajectory snapshot. Gradient norms
        are collected every step regardless and averaged over this window. Lower = finer trajectory and faster warnings,
        at a small cost per measurement.
      </>
    ),
  },
  'insights.sample_dim': {
    title: 'Tracked Weights',
    description: (
      <>
        Number of randomly chosen weight values that are tracked, spread over all trainable tensors in proportion to
        their size. Distances and angles over a random subset are unbiased estimates of the full ones, so the default
        works the same for a small LoRA and a full finetune. Each trajectory snapshot costs 2 bytes per tracked weight
        on disk (64 KB at the default).
      </>
    ),
  },
  'insights.anchors': {
    title: 'Trajectory PCA Anchors',
    description: (
      <>
        The weight trajectory is drawn on its top principal components. The axes are fitted on this many evenly spaced
        snapshots (always including the first and the latest), and every snapshot is then projected onto them from disk
        in chunks, so memory use stays flat no matter how long the run is.
      </>
    ),
  },
  'insights.embedding_map': {
    title: 'Samples vs. Dataset Map',
    description: (
      <>
        At every sample step, compares the generated samples with the training images: how close each sample is to its
        nearest training image (copying), how different the samples are from each other (collapse) and how far they
        have moved from the first samples (drift). Only image samples are used.
      </>
    ),
  },
  'insights.embedding_model': {
    title: 'Embedding Space',
    description: (
      <>
        <b>Model latents</b> (recommended): uses the latents ai-toolkit already cached for training, so the dataset
        side costs nothing and no extra model is loaded. Samples are encoded with the model&apos;s own VAE. Needs Cache
        Latents on the dataset. Positions reflect layout and colour.
        <br />
        <br />
        <b>CLIP</b>: semantic image embeddings from a separate ~600 MB model (downloaded on first use). Positions
        reflect content, but it is a different model from the one being trained.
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
        word. Regularization images, or images without a trigger word, drop to a fully blank caption.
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
};

export const getDoc = (key: string | null | undefined): ConfigDoc | null => {
  if (key && key in docs) {
    return docs[key];
  }
  return null;
};

export default docs;
