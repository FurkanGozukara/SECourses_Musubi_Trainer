<!-- SECOURSES:START -->
<div align="center">

# SECourses Musubi Trainer: LoRA and Fine-Tuning App for Image and Video AI

**Train Qwen Image, FLUX, Krea 2, Z-Image, Wan 2.2, LTX and MiniMax H3 on your own photos, with a tested preset that loads for your GPU, from 6 GB of VRAM.**

<a href="https://www.patreon.com/posts/137551634"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Musubi Tuner App: 1-Click LoRA &amp; Fine-Tune Training With 500+ Presets"></a>
<a href="https://furkangozukara.com/apps/musubi-tuner-app-1-click-lora-fine-tune-training-with-435-presets/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=NMpPYpA0Vso"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Musubi Tuner App: 1-Click LoRA & Fine-Tune Training With 500+ Presets](https://www.patreon.com/posts/137551634)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [bmaltais/musubi-tuner-gui](https://github.com/bmaltais/musubi-tuner-gui)

SECourses Musubi Trainer is a local training app with a web page interface. You choose a base model, choose LoRA or full fine-tuning, and the app detects your graphics card and loads the preset that was measured for it. It then prepares your images, trains, draws a live loss chart and samples your test prompts at every save.

The app began as a fork of the Musubi Tuner GUI by bmaltais and trains with our [musubi-tuner fork](https://github.com/FurkanGozukara/musubi-tuner), which builds on Kohya's Musubi Tuner. The installers, presets and model downloader are in the zip file on Patreon, for Windows, RunPod, SimplePod and Massed Compute.

## What you get

- 39 base models in one app: 30 for images, 7 for video and 2 for audio. 24 of them can also be fully fine-tuned
- 510 ready presets across 37 folders for GPUs from 6 GB to 32 GB and bigger, named with the GPU size and the VRAM peak. The newest models use estimated training settings for now
- Up to 53% faster than stock Musubi Tuner in our own benchmark, measured with Z-Image
- Best Checkpoint Finder: scores likeness, prompt following and over-training, and names the checkpoint to use
- Live monitor with pause, resume, save now, sample now and stop after saving
- Dataset check before the training starts, with a preview of what the model will see
- Model downloader that verifies every file and resumes a stopped download
- Captioning, image preprocessing, model quantizer, model and LoRA merger, LoRA averaging (EMA), LoRA extractor and converter in the same window

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=NMpPYpA0Vso"><img src="https://img.youtube.com/vi/NMpPYpA0Vso/maxresdefault.jpg" width="100%" alt="Your Selfies Become Your AI Model: Train Krea 2 on Your Face With Musubi Trainer"></a><br><a href="https://www.youtube.com/watch?v=NMpPYpA0Vso"><b>Your Selfies Become Your AI Model: Train Krea 2 on Your Face With Musubi Trainer</b></a><br><a href="https://furkangozukara.com/videos/my-phone-selfie-vs-my-ai-photo-train-your-own-krea-2-model-with/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=DPX3eBTuO_Y"><img src="https://img.youtube.com/vi/DPX3eBTuO_Y/maxresdefault.jpg" width="100%" alt="Qwen Image Models Training - 0 to Hero Level Tutorial - LoRA &amp; Fine Tuning - Base &amp; Edit Model"></a><br><a href="https://www.youtube.com/watch?v=DPX3eBTuO_Y"><b>Qwen Image Models Training - 0 to Hero Level Tutorial - LoRA &amp; Fine Tuning - Base &amp; Edit Model</b></a><br><a href="https://furkangozukara.com/videos/qwen-image-models-training-0-to-hero-level-tutorial-lora-fine-tuning/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=ocEkhAsPOs4"><img src="https://img.youtube.com/vi/ocEkhAsPOs4/maxresdefault.jpg" width="100%" alt="The Complete Wan 2.2 Training Tutorial: T2I, T2V and I2V LoRAs With One-Click Installers"></a><br><a href="https://www.youtube.com/watch?v=ocEkhAsPOs4"><b>The Complete Wan 2.2 Training Tutorial: T2I, T2V and I2V LoRAs With One-Click Installers</b></a><br><a href="https://furkangozukara.com/videos/wan-2-2-complete-training-tutorial-text-to-image-text-to-video-image/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=RcoXd9v1t_c"><img src="https://img.youtube.com/vi/RcoXd9v1t_c/maxresdefault.jpg" width="100%" alt="Qwen Image 2512 Changes Realism Training: My Own Model Looks Like a Real Photo"></a><br><a href="https://www.youtube.com/watch?v=RcoXd9v1t_c"><b>Qwen Image 2512 Changes Realism Training: My Own Model Looks Like a Real Photo</b></a><br><a href="https://furkangozukara.com/videos/i-trained-qwen-image-2512-and-the-realism-jump-is-next-level-vs-the/">Chapters, notes and transcript</a></td>
</tr>
</table>

## 📖 Guides on furkangozukara.com

- [Musubi Tuner App: 1-Click LoRA & Fine-Tune Training With 500+ Presets](https://furkangozukara.com/apps/musubi-tuner-app-1-click-lora-fine-tune-training-with-435-presets/): SECourses Musubi Tuner trains LoRAs, DoRAs and full fine-tunes of 39 image, video and audio models on Windows or cloud GPUs, with 510 ready presets.
- [Qwen Image LoRA Training Locally, Step by Step With Musubi Tuner](https://furkangozukara.com/guides/qwen-image-lora-training-local/): Qwen Image LoRA training locally on Windows from 6 GB VRAM. Pick a Qwen model, load a GPU preset, caption with ohwx, set epochs and find the best checkpoint.
- [How to Train a LoRA on a Low VRAM GPU (6 GB and 8 GB)](https://furkangozukara.com/guides/train-lora-on-low-vram-gpu/): Train LoRA on low VRAM GPU cards with 6 GB or 8 GB. See which models and trainers fit, how block swap and FP8 cut VRAM, and how to free VRAM before you start.
- [Image Captioning for LoRA Training: Qwen3-VL vs JoyCaption](https://furkangozukara.com/guides/image-captioning-for-lora-training/): When a trigger word beat captions in our trainings, a CPU-tested free batch captioner, Qwen3-VL vs JoyCaption captions side by side, and Ideogram 4 JSON.
- [LoRA Training & AI Model Fine Tuning 2027: Train Your Own AI](https://furkangozukara.com/courses/lora-training-and-ai-model-fine-tuning-2027-train-your-own-ai/): Fine-tune FLUX, Qwen Image, Wan 2.2, SDXL, Z-Image, LTX, Krea 2: LoRA & DoRA for AI image generation and video.
- [LoRA and Fine-Tuning Training: Kohya, Musubi Tuner, OneTrainer, AI Toolkit](https://furkangozukara.com/topics/lora-training/): Train your own LoRAs and full checkpoints (FLUX, Qwen Image, Wan, SDXL, SD 1.5): 1-click trainer installers, the best configs, full tutorials and our training research.

## 🧩 Related SECourses apps and posts

- **[Qwen Image Training Tutorial: LoRA & Fine Tuning, Base & Edit Models](https://www.patreon.com/posts/142685093)**: Qwen Image LoRA and full fine-tuning tutorial with SECourses Musubi Tuner, built on 21 days of research; trains on Windows GPUs with as little as 6 GB VRAM. ([guide](https://furkangozukara.com/apps/qwen-image-training-tutorial-lora-fine-tuning-base-edit-models/))
- **[Wan 2.2 LoRA Training Tutorial: Text to Image & Video, Windows & Cloud](https://www.patreon.com/posts/146364344)**: Wan 2.2 complete LoRA training tutorial with Musubi Tuner, based on over 64 trainings; the ready configs train locally on GPUs with as little as 6 GB VRAM. ([guide](https://furkangozukara.com/apps/wan-2-2-lora-training-tutorial-text-to-image-video-windows-cloud/))
- **[Qwen Image 2512 Training Comparison: The Best Model to Train](https://www.patreon.com/posts/147501384)**: Qwen Image 2512 is the new king for training: the video compares trained Base, 2512, Edit 2509 and Edit 2511 models and shows a big leap in realism. ([guide](https://furkangozukara.com/apps/qwen-image-2512-training-comparison-the-best-model-to-train/))
- **[Ultimate Image Processing App: 1-Click Batch Cropping, SAM 3.1 Masking](https://www.patreon.com/posts/120352012)**: Ultimate Image Processing Premium turns raw photo folders into training-ready datasets with nine tools, from SAM 3.1 cropping to duplicate removal. ([guide](https://furkangozukara.com/apps/ultimate-image-processing-app-1-click-batch-cropping-sam-3-1-masking/))

## ❓ Questions and answers

**Where do I download SECourses Musubi Trainer?**

The newest zip with the 1-click installers and all presets is in the [Musubi Tuner App post on Patreon](https://www.patreon.com/posts/137551634).

**Can I train a LoRA with 6 GB or 8 GB of VRAM?**

Yes. The app has presets from 6 GB up. They use block swap, INT8 weights or a smaller training resolution to fit, so they run slower than the presets for bigger cards.

**How many photos do I need to train an AI model on my face?**

Use at least 20 sharp photos with different clothes, places, light and angles; 50 to 100 are better. The [Krea 2 training video](https://www.youtube.com/watch?v=NMpPYpA0Vso) shows the whole job with 27 phone photos.

**Do the trained files work in ComfyUI and SwarmUI?**

Yes. The app trains DoRA by default, with LoRA one click away, and the files load directly in ComfyUI and SwarmUI.

**Which models can it train?**

Among others Qwen Image and its edit models, FLUX.1, FLUX.2, FLUX.3 Klein, Z-Image, Krea 2, Ideogram 4 and 4.6, MiniMax H3 Image, Anima, FIBO 2.0, MOSS-Image, SDXL, Wan 2.1 and 2.2, LTX 2.3 and 2.5, MiniMax H3, and Kandinsky 6 and S2V.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

<!-- SECOURSES:END -->

# SECourses Musubi Trainer V41.5 —  Train LoRA, DoRA and Full Fine-Tunes of 39 Image, Video and Audio Models: Qwen Image, Wan 2.1 / 2.2, FLUX, Z-Image, Ideogram 4 / 4.6, Krea 2, LTX 2.3 / 2.5, MiniMax H3 and MiniMax H3 Image

**One app for image, video and audio models. Every model trains LoRA and DoRA, and 24 of the 39 also train full fine-tunes (DreamBooth). It comes with 1-click installers, 510 ready presets across 37 folders, and trainings up to 53% faster than the stock trainer in our benchmark.**

- **App Download Link (Patreon) : https://www.patreon.com/posts/secourses-musubi-137551634**
- **Latest Zip File : in [the Patreon post](https://www.patreon.com/posts/137551634)**
- **[Click here to choose a membership and Join to download the zip file](https://www.patreon.com/cw/SECourses/membership)**
- **Main training tutorial — mandatory to watch : https://youtu.be/DPX3eBTuO_Y**
  - Wan 2.2 training tutorial : https://youtu.be/ocEkhAsPOs4
  - SwarmUI (for inference of your trained models) : https://www.patreon.com/posts/114517862
  - ComfyUI : https://www.patreon.com/posts/105023709

---

## 27 December 2026 Version 41.0 Update

- **🖼️ MiniMax H3 Image and MiniMax H3 Image Edit (new models)** — LoRA / DoRA for text-to-image (6 presets, 8–32 GB) and editing with reference images (5 presets, 10–32 GB), plus full fine-tuning for text-to-image (6 presets, 8–32 GB). Samples in 6 steps without CFG. Downloader entries `minimax_h3_image` (INT8 model, about 38 GB, for LoRA and Edit) and `minimax_h3_image_bf16` (additional file for fine-tuning). DoRA rank 128 at 1024 px without block swap: 26.4 GB, editing with one reference 28.8 GB (32 GB Edit preset 27.9 GB with samples; RTX 5090, INT8 model). In a run with 13 photos the face match with the person rose from 0.01 to 0.66 after 455 steps. Full fine-tuning passed end-to-end (20-step AdaFactor train, 40 GB save, reload and resume with Automagic5, all 211 trainable matrices updated and the 52 AdaLN tensors frozen).
- **🎬 MiniMax H3 trains on photos alone & full fine-tuning** — 6 photo presets (`_Images`, 8–32 GB) join the 5 clip presets: 1.73 s/step with samples and saves and 27.5 GB without block swap on one RTX 5090 (13 photos, 1024 px, INT8 model, DoRA rank 128, training adapter); face match rose from 0.04 to 0.50 after 312 steps and fell to 0.29 after 520 (one portrait prompt, one seed). Loading the text encoder with streamed layers needs 15.3 instead of 29.4 GB of RAM. Images and clips in one run (short test, quality not judged), image editing / references (mechanics verified) and full fine-tuning (7 presets, 8–48 GB; trained, reloaded, resumed with bit-equal step-5 loss, and ComfyUI key-checked) are new too.
- **🎎 Anima 2.9B (new card)** — LoRA / DoRA and full fine-tuning of the 40-block Anima, BF16 or INT8 ConvRot, with 21 measured presets (7 BF16 LoRA, 7 INT8 LoRA, 7 fine-tuning, 6–32 GB). Downloader entries `anima_29b` (about 7.3 GB) and `anima_29b_int8` (about 3.1 GB). DoRA rank 128 at 1024 px without block swap: 9.5 GB and 2.1 s/step on an RTX 5090, 6.9 GB on the INT8 model; fine-tuning 7.4 GB.
- **🗣️ Kandinsky S2V 1.0 (new card)** — LoRA / DoRA for speech to video, Lite and Pro, with low-VRAM text caching. Downloader entries `kandinsky_s2v_lite` and `kandinsky_s2v_pro`. 7 presets for 6 to 32 GB (all caching peaks plus 16 and 32 GB training measured, remaining training tiers estimated). Tested with short runs, resume included.
- **📊 510 total presets across 37 folders.** Training settings (learning rate, rank, steps) of the new V41 models are estimates from the model makers' recipes and from related models. Anima 2.9B's 21 presets are measured for VRAM; the other new models combine measured points with block-scaled estimates. Only LTX 2.5 Audio and LTX 2.3 Audio (plus SDXL LoRA and Z-Image Turbo fine-tuning) have no shipped presets yet.
- **🧪 Automagic5 optimizer** (from ai-toolkit) — finds its own learning rate during the training; choosing an Automagic turns Fused Backward Pass off by itself. Verified across all 64 model/mode checks (every LoRA, DoRA, Edit, Turbo, INT8, Audio, Video, and full fine-tuning trainer). Automagic4 is no longer recommended.
- **🧮 Model Quantizer** — W6A8 (6-bit, 25% smaller than INT8, verified on real Anima 2.9B in ComfyUI GPU) and W4A4 (4-bit, for experiments, not for quality) for current ComfyUI, 14 new model filters (43 model-family profiles and 17 quality presets), and row-chunked streaming that cut VRAM on real Ideogram 4.6 from 1.49 to 0.55 GB reserved.
- **💾 Safer saving (all trainers)** — a LoRA save needs less extra memory (about half as much in the main trainer, about 60% less for a real SDXL DoRA); weights are written as `<name>.partial` and renamed when complete, so a failed save keeps the older checkpoint; one warning line when memory or disk space looks too small.
- **⚡ Faster page** — first load 7.2 → 1.8 s (median of five rounds on one PC). Gradio 6.34.
- **🎯 Changed results** — FLUX.1 and SDXL train every image exactly as often as its repeats say, so a seeded run differs slightly from V40; on several GPUs each GPU has its own noise.
- **🐛 Fixed:** a Krea 2 Turbo or Qwen-Image 2.1 Turbo preset loaded before its download lost the training adapter without a message; a resumed LoRA run goes on in the middle of an epoch with the images still to come (MiniMax H3, Kandinsky 6 and Qwen-Image 2.1 had started at step 0 again, the other models showed some images twice and left others out); SDXL LoRA with block swap stopped before the first step; resume for FLUX.1 / SDXL (LoRA and full fine-tuning) and for fused fine-tunes (resumed schedule learning rate); LTX 2.3 / 2.5 DiT-only fine-tune reload now keeps model config metadata; Kandinsky 6 caches could lose the last 4 frames of a clip (Frame Extraction "full", or lengths such as 61 or 125 frames) or, with little free VRAM, picture edges; Start now makes such caches again; caching stops on NaN / Inf; a NaN gradient no longer damages a fused AdaFactor fine-tune. Wan 2.1 / 2.2 also gain ConvRot INT8 LoRA quantization (~1 GB less VRAM than FP8, 400/400 DoRA patches verified in ComfyUI) and `--vae_cache_cpu` (2.0–3.1 GB less caching VRAM). The full list is in the app's Version History.

---

## 13 December 2026 Version 40.0 Update

- **🎨 Ideogram 4.6 and Ideogram 4.6 Edit (new models)** — DoRA / LoRA and full fine-tuning on Ideogram 4.6 dev, for text-to-image or for editing with reference images (each target's references in a `control_images` sub-folder, fed the way Ideogram's 4.6 edit pipeline feeds them). LoRA trains on the BF16 DiT quantized to ConvRot INT8 while loading, with ostris' Ideogram 4.6 training adapter merged in; training samples leave the adapter out and use Ideogram's 12-step sampler without CFG, so they show your LoRA on the plain model. The trained DoRA loads in ComfyUI with every key, and a fine-tune saves the released file layout. Downloader entry `ideogram46` (about 29.7 GB).
- **📊 Measured presets for every GPU tier** (RTX A6000, DoRA rank 128, AdaFactor LR 1e-4, 1024 px; speeds measured one preset at a time): LoRA 19.5 GB without block swap on 24 / 32 GB (5.4 s/step) down to 4.1 GB at 512 px on 6 GB; Edit LoRA 22.4 GB on 32 GB (6.6 s/step) down to 6.1 GB on 8 GB; fine-tuning (BF16, LR 1e-5) 30.1 GB on 32 GB (6.3 s/step) down to 10 GB at 768 px on 12 GB. New folders `Ideogram_4_6_Training_Configs` and `Ideogram_4_6_Edit_Training_Configs`.
- **🧪 Why the training adapter stays on** — the same 120-epoch DoRA training with and without it, judged blind on seven prompts: with the adapter every prompt kept its scene and won at epoch 120; without it the images drifted to the training photos' framing and broke by epoch 120 (doubled faces, warped hands).
- **🐛 Ideogram 4: rotary position frequencies stay in full precision** — loading the DiT in BF16 also rounded its rotary position table, so the angles between text and image tokens were off by up to 59 radians in training and training samples. New Ideogram 4 trainings use the exact table.
- **⚡ Faster start for ConvRot INT8 training** — the INT8 kernels now tune once per size group instead of for every caption length: the first pass over 40 caption lengths took 34 s instead of 362 s, with the same training speed.
- **🐛 Fixed:** validation loss no longer drops captions; Ideogram 4 / 4.6 and HiDream-O1 with uniform_shift or krea2_shift timesteps trained one thousandth of a step off; training on top of a LoRA with another alpha uses the loaded alpha; the Model Quantizer no longer quantizes excluded layers that also match a custom-layer rule; Krea 2 LoHa / LoKr detection and text-fusion names in `convert_lora.py`; a trainable block-swap ring backward that stopped early lost one block's update (no shipped preset could trigger it).
- **⬆️ Pillow 13.**

---

## 26 November 2026 Version 39.4 Update

- **⚡ Skip Checkpointing on Last N Blocks (new setting, every model)** — with gradient checkpointing every block recomputes its forward pass in the backward pass; the last N blocks can now keep their activations instead: more VRAM, faster steps, exactly the same gradients (⚡ Memory & Speed, LoRA and Fine-Tuning, every musubi model plus FLUX.1 and SDXL; ported from kohya sd-scripts and extended to every model). Each skipped block costs about 0.2-1.6 GB and saves about 0.6-0.9 % of the step time on an RTX A6000; FLUX.2 Klein with Compile trained 3x faster with all 25 blocks skipped.
- **📊 38 presets re-tuned with it** — every preset that trains without block swap and had VRAM to spare now skips as many blocks as keep it 1.5 GB under its tier, where that made it at least 3 % faster: for example Anima LoRA 24 / 32 GB 2.89 → 1.99 s/step (all 28 blocks, 20.8 GB), LTX 2.5 INT8 32 GB 6.73 → 5.27, LTX 2.3 32 GB 6.44 → 5.51, Z-Image Base 32 GB 2.63 → 2.17, MOSS-Image 32 GB 3.45 → 3.04, Klein 9B 32 GB 2.77 → 2.51, FLUX.3 Klein 24 GB 3.07 → 2.76, plus FIBO 2.0, FIBO 2.0 Edit, FLUX.3 Klein Edit, Klein 4B, Krea 2, MOSS-Image Edit and Mage-Flow tiers (the full list is in the app's Version History). The others stay exactly as they were.
- **🎛️ Run control in the live monitor** — 💾 Save now, 🖼️ Sample now, 📦 Save state, ⏸️ Pause (frees the GPU memory without ending the training) / ▶️ Resume (also with another Blocks to Swap number, since V41.1) and ⏹️ Stop after saving, for LoRA and, since V41.3, full fine-tuning of every model (kohya sd-scripts 0.13.0's run control, ported; pause also works with H2D-only block swap). After a run the monitor lists the training images with the highest loss.
- **📈 LoRA Post-Hoc EMA (new tool)** — averages the checkpoints of one training run into one LoRA, often steadier than any single checkpoint; the weights are shown before anything is written; Wan 2.2 high-noise files and Qwen-Image 2.1 ComfyUI copies are averaged too.
- **🎎 Anima 2.9B preview** loads and trains (the block count is read from the file).
- **🐛 Fixed:** Min / Max Timestep with the default "sigma" timestep sampling trained the mirrored range (875-1000 trained 1-125) and Logit Mean worked backwards; the shipped presets were not affected.

---

## 31 October 2026 Version 39.0 Update

- **🌸 FIBO 2.0 and FIBO 2.0 Edit (new models)** — DoRA / LoRA and full fine-tuning on Bria's FIBO 2.0 Dev (8.1B), for text-to-image or for editing with reference images (the way ai-toolkit trains it). The trained LoRA loads in ComfyUI on FIBO 2.0 Dev, Edit-Turbo and the INT8 ConvRot model. A ConvRot INT8 base option trains in 13.9 GB instead of 21.5 GB at 1024 px, its predictions within 1.5% of the BF16 model's. Training samples follow ComfyUI's FIBO 2.0 workflow. Downloader entry `fibo2` (about 25.7 GB; the Qwen3-VL 4B text encoder and the FLUX.2 VAE it shares with FLUX.3 Klein, Krea 2 and MOSS-Image are linked, not downloaded twice).
- **🎎 Anima (new model)** — DoRA / LoRA and full fine-tuning on CircleStone Labs' Anima-Base, the 2B anime and illustration model built on NVIDIA Cosmos-Predict2 (Qwen3-0.6B text encoder, Qwen-Image VAE). The LoRA loads in ComfyUI on Anima-Base, Anima-Aesthetic and Anima-Turbo; a ConvRot INT8 base option is there for small GPUs. Training samples follow ComfyUI's default Anima workflow. Downloader entry `anima` (about 5.6 GB, not gated) and the optional INT8 model.
- **🪞 MOSS-Image Edit (new model card)** — editing LoRAs on MOSS-Image Base with reference images (each target's references in `control_images`). Use the LoRA in ComfyUI with **Text Encode MOSS-Image Edit**, edit_format **ai-toolkit**, with the same reference images.
- **✏️ Krea 2 Edit, ⚡ Krea 2 Turbo and ⚡ Qwen-Image 2.1 Turbo** — Turbo LoRA / DoRA training on the 8-step Turbo models with ostris' training adapters (as ai-toolkit trains them); the adapter is used only while training, so samples and the LoRA show Turbo at 8 steps without CFG. Krea 2 Edit trains image-editing LoRAs with reference images, fed exactly as ComfyUI's Krea 2 edit workflow does. Downloader entries `krea2_turbo` (our mirror of the gated Krea 2 Turbo, byte-identical) and `qwen_image_21_turbo`.
- **📊 Measured GPU presets for the new models** (RTX A6000; the presets listed here keep at least 1.5 GB of their tier free):
  - **FIBO 2.0** LoRA for 6 to 32 GB: BF16 trains without block swap on 24 and 32 GB (21.9 GB); the INT8 presets lead 8-12 GB, where they step about 1.5x as fast as BF16 (12 GB: 10.3 GB peak), and 6 GB (4.4 GB at 768 px). Fine-tuning for 8 to 32 GB: 20.2 GB without block swap, 6.2 GB on 8 GB with all 42 swappable blocks swapped and activation CPU offload.
  - **FIBO 2.0 Edit** (one reference image per target) for 8 to 32 GB: BF16 25.1 GB without block swap on 32 GB, INT8 17.4 GB without block swap on 24 and 32 GB.
  - **Anima** LoRA without block swap from 10 GB (7.4 GB; the INT8 presets 5.9 GB, about a quarter slower), 4.3 GB on 6 GB; fine-tuning 5.9 GB without block swap from 8 GB, 4.4 GB on 6 GB.
  - **Krea 2 Turbo** for 8 to 32 GB (23.4 GB without block swap on 32 GB, 6.1 GB at 512 px on 8 GB) and **Krea 2 Edit** for 10 to 32 GB (30.2 GB without block swap on 32 GB), all on the ConvRot INT8 DiT.
  - **Qwen-Image 2.1 Turbo** for 6 to 32 GB: 20.3 GB without block swap on 24 and 32 GB, 4.2 GB at 768 px on 6 GB.
  - **MOSS-Image Edit** (one reference image per target) for 6 to 32 GB: 16.6 GB without block swap on 24 and 32 GB; the INT8 presets lead 8-12 GB and step faster there (10 GB: 6.7 instead of 13.1 s/step), 4.3 GB at 768 px on 6 GB.
  - **Learning rates** chosen from 200-epoch DoRA test runs: FIBO 2.0 and FIBO 2.0 Edit 1e-4, Anima 5e-5, Krea 2 Turbo and Krea 2 Edit 1e-4, Qwen-Image 2.1 Turbo 6e-5, MOSS-Image Edit 6e-5; LTX 2.5 Pre-Trained trains at the LTX 2.5 presets' 9e-5. Each preset's s/step was measured one preset at a time on an otherwise idle GPU.
- **🎬 LTX 2.5 Pre-Trained** — a new **Transformer Variant** on the LTX 2.5 cards: Lightricks' LTX-2.5 Pre-Trained, the checkpoint before supervised fine-tuning and post-training, for specialized fine-tunes. Only its transformer is new (downloader entry `ltx25_pt`, our mirror of the gated file); it uses the same text encoder, VAEs and presets as Dev.
- **🌌 MOSS-Image extras** — several captions per caption file (lines `---===---` separate them; each step trains one), Caption Dropout Rate, LoRA on the text embedder, the MOSS-Image pre-training timestep schedule (`truncated_logit_normal`) and training samples whose noise matches ComfyUI's for the same seed. **Replica GPUs** (experimental): MOSS-Image LoRA on several GPUs from one process, without DDP, Windows included; it trains exactly like one GPU with the matching gradient accumulation, but it is faster only where the GPUs, not the CPU, set the pace (on our test server it was not).
- **⚡ ConvRot INT8 training compiles** — the INT8 layers now run inside torch.compile (MOSS-Image, MiniMax H3, Kandinsky 6, Krea 2), with a faster backward pass (ported from kohya-ss sd-scripts 0.12.3): with Compile on, MOSS-Image INT8 trains 1.5x and Krea 2 INT8 1.3x faster on an RTX A6000. Without Compile the speed is unchanged, and the results are the same.
- **🧪 Automagic4 optimizer** (from ai-toolkit) next to Automagic v1-v3 and AutomagicEXPERIMENT: sensitivity-balanced updates, so very sensitive layers no longer overshoot at the learning rate the rest needs.
- **🛡️ Cloud GPUs (H100, H200, B200)** — training no longer uses cuDNN attention, which PyTorch picks first on these GPUs and which can return NaN gradients from valid inputs.
- **🔧 FLUX.1 / SDXL on PCs with several GPUs** — training with GPU IDs left empty stopped at once ("Default process group has not been initialized"); it now trains on the first GPU.
- **🧰 Model Quantizer** — MiniMax H3 layer filter and an INT8 ConvRot fallback (group 64) for layers whose width group 256 cannot divide.
- **⬆️ Latest libraries** — transformers 5.21.0, diffusers 0.42.1 (security release), Gradio 6.31.0, Starlette 1.10.0, pytorch-optimizer 4.1.0. OpenCV stays 4.14: OpenCV 5 works with every part of the trainer but its current build lacks an FFmpeg security fix.

---

## 25 October 2026 Version 38.0 Update

- **🎬 LTX 2.5 training (new model)** — DoRA / LoRA and full fine-tuning on Lightricks' LTX-2.5 22B dev transformer: video in the **🎬 LTX 2.5** card (🎬 Video Models, Audio + Video trains sound too) and sound in the **🔊 LTX 2.5 Audio** card (🔊 Audio Models).
  - **Best-quality presets**: DoRA rank 128 on the **BF16** transformer (the frozen base is not quantized), 768x512, 33 frames, AdaFactor LR 9e-5 (chosen from 200-epoch test runs at 5e-5, 1e-4, 2e-4 and 4e-4), 200 epochs — measured GPU presets for 8 to 32 GB: 32 GB without block swap (29.7 GB peak), 24, 16, 12 and 10 GB with 17, 33, 41 and 45 blocks streamed H2D-only (22.2, 14.2, 10.2 and 8.2 GB), 8 GB at rank 64 with activation CPU offload (6.4 GB). Text caching alone peaks at 5.7 GB, so nothing fits 6 GB.
  - **INT8 presets** (`_INT8`, in the same folder; first on 8-12 GB GPUs, where the preset picker selects them, one rung below BF16 from 16 GB up) quantize the transformer to ConvRot INT8 while loading: 24 and 32 GB without block swap (17.8 GB), 16, 12 and 10 GB with 16, 32 and 40 blocks (14.3, 10.3 and 8.2 GB), 8 GB at rank 64 (6.4 GB). From 24 GB down they need 27-59% less time per step than the BF16 presets (10 GB: 12.34 against 16.85 s/step, 8 GB: 32.73 against 79.60 on an RTX A6000) and draw training samples 2-3x faster on 8-12 GB; at 32 GB the BF16 preset is the faster one. In a 50-epoch check on the same clips both families learned the subject at the same pace.
  - **Full fine-tuning presets** for 10 to 32 GB GPUs: every transformer weight in BF16 with fused Adafactor (LR 1e-5), 768x512, 33 frames, from block swap 1 on 32 GB (30.2 GB) to 45 blocks through the trainable ring on 10 GB (8.2 GB); they need 64 GB+ system RAM, and the fine-tuned transformer is saved as its own file in the released layout.
  - Downloader entry 39 fetches the four model files (about 65.5 GB): the BF16 dev transformer, the Gemma 4 12B text encoder with the LTX projections, the video VAE and the audio VAE with its vocoder.
  - Training samples use the dev model's full schedule (30 steps, CFG with STG) and the diffusion video VAE. Your sample prompts are encoded together with the captions, so training never loads the 24.5 GB text encoder (with it, the BF16 presets' samples peaked at 61 GB of RAM).
  - **Low-VRAM Text Caching** streams the text encoder through the GPU one layer at a time: about 5.7 GB of VRAM instead of 31.3 GB (Audio + Video about 6.5 instead of 32.0, as Windows reports it) with identical caption embeddings, about 10 s per caption.
  - The trained DoRA file loads in ComfyUI and SwarmUI on LTX 2.5 (checked with ComfyUI's own LoRA loader: all 1152 keys as 384 DoRA patches).
  - The trainer refuses the Gemma 4 text encoder file Lightricks replaced on 17 August 2026: copies downloaded before then (mirrors, other downloaders) do not match the LTX 2.5 transformer; the message says what to download.
- **📥 Model downloader and presets work on every PC** — the downloader saves each bundle in the `Training_Models_*` folders next to itself (the install folder), wherever it is started from (before, the folder the console was in), and says where at the top of its menu; every shipped preset names its model files relative to the install folder (`Training_Models_*/...`) instead of the path of the PC it was measured on, so a preset applied before downloading finds the files after ⬇️ Download, and Start uses them.
- **🔊 LTX Audio and Audio + Video training fixed (LTX 2.3 too)** — the training mode never reached the trainer, so Audio + Video runs trained video only, and Audio runs stopped while caching their audio. Both work now: an Audio + Video run trains the audio-video model and draws samples with sound. Skip ComfyUI export and Keep only ComfyUI file now work for LTX as well.
- **⬆️ Latest libraries** — transformers 5.20.2, diffusers 0.42.0, huggingface_hub 2.3, FastAPI 0.162 / Starlette 1.9, PyAV 19.0.2, setuptools 84.2.1, and newer certifi, comfy-kitchen, cyclopts and adv_optm; hf_transfer removed. Every model was checked with 8 real training steps on the old and the new libraries (31 checks): the base-model samples are identical bit for bit and the losses agree within 2%; SDXL trained with the same seed gives the same checkpoint bit for bit. Ideogram 4 text caching fixed for transformers 5.20. Pillow stays 12.3 (Gradio requires a version below 13; a lossless-JPEG decoding issue of 12.3 is guarded in Check dataset).

---

## 12 October 2026 Version 37.0 Update

- **💫 FLUX.3 Klein training (new model)** — LoRA / DoRA on Black Forest Labs' undistilled FLUX.3 Klein Base (5.4B, Qwen3-VL 4B text encoder, FLUX.2 VAE), for text-to-image and, in its own **✏️ FLUX.3 Klein Edit** card with GPU presets measured on an editing dataset, for editing with reference images.
  - The trained file loads in ComfyUI (v0.41.0 or newer) and SwarmUI on the Base, the 16-step distilled and the INT8 ConvRot models (checked with ComfyUI's own LoRA loader).
  - Measured GPU presets for 6 to 32 GB (`FLUX_3_Klein_Training_Configs`): rank 128 at 1024 px down to 10 GB (8.2 GB peak), 768 px on 8 GB and 512 px with an FP8 base on 6 GB (4.3 GB).
  - Downloader entry 29 fetches the Base model (no Hugging Face login needed), the FLUX.2 VAE and the Qwen3-VL 4B text encoder.
- **🌌 MOSS-Image training (new model)** — LoRA / DoRA on OpenMOSS MOSS-Image (5B, Qwen3.5-9B text encoder, FLUX.2 VAE), Base or SFT.
  - The trained file loads in ComfyUI (v0.42.0 or newer) and SwarmUI on Base and SFT, BF16 and INT8 ConvRot (checked with ComfyUI's own LoRA loader).
  - Uses the INT8 ConvRot Qwen3.5 text encoder SwarmUI already downloads; downloader entries 30 (Base) and 31 (SFT).
  - GPU presets for 6 to 32 GB GPUs (DoRA rank 128 at 1024 px from 8 GB; 768 px rank 32 at 6 GB), measured on an RTX 5090: no block swap from 16 GB, 2.02 s/step.
  - **Full fine-tuning** of the whole DiT in BF16 (fused AdaFactor, trainable block-swap ring, resume), saved in the released layout for ComfyUI and SwarmUI. GPU presets for 6 to 32 GB measured on an RTX A6000: 13.6 GB without block swap from 16 GB, down to 4.2 GB on 6 GB.
  - **Colour / depth control adapters** for ComfyUI's MOSS-Image Color/Depth Control node (ComfyUI v0.42.2 or newer): turn on Use Control Images, and missing colour-region and depth maps are made before caching.
  - **ConvRot INT8 base for LoRA**: ConvRot INT8 Base (or Comfy-Org's INT8 ConvRot DiT file) keeps the DiT's block projections in INT8, 5.1 instead of 9.5 GB of the GPU, with predictions closer to BF16 than FP8 Scaled gives. INT8 GPU presets for 6-12 GB (`_INT8`, beside the BF16 ones; the trainer pre-selects them on 8-12 GB): 12 GB without block swap, and on one RTX A6000 1.2x (12 GB) and 1.53x (8 GB) faster per step than the BF16 presets; a corgi LoRA trained both ways from the same seeds came out alike.
- **🎥 Kandinsky 6 full fine-tuning and multi-reference (R2AV) training** — the whole Lite or Pro DiT in BF16 with GPU presets for 6 to 32 GB, and video + audio from a prompt plus up to 8 reference images.
- **⚡ FLUX.1 LoRA presets train 41-81% faster per step on 12-24 GB GPUs**: their swapped blocks stream to the GPU only (H2D-only block swap), at the same VRAM (measured on an RTX A6000; the gain depends on the PC).
- **⚡ LTX 2.3 LoRA presets train 1.9-2.4x faster per step on 10-16 GB GPUs**: their swapped blocks stream to the GPU only (H2D-only block swap) at the same VRAM, and training samples with Sample With Offloading draw about 6x faster (measured on an RTX A6000; the gain depends on the PC).
- **FLUX.1 / SDXL train on the whole caption file**: a caption appended on a new line or written in several paragraphs no longer trains on its first line only, as with every other model.
- **🏆 Best Checkpoint Finder (image and video models)**: no more comparing sample grids by eye to pick a checkpoint.
  - Turn it on in its section, keep or edit the test prompts (preset from our `Grid_Find_Best_Checkpoint` tutorial prompts; add, change or delete any), set your subject (trigger word and class, read from your `10_ohwx man` folder with one click) and press Start.
  - The run renders the prompts with the base model before training and at every checkpoint save, with the same seeds. When training ends, every checkpoint is scored with local models: likeness to your training photos (face recognition; image similarity for subjects without faces), prompt following, variety between prompts, and over-training signs such as copies of training photos, colour or sharpness drift, and the subject appearing in prompts without its trigger.
  - The finder names the checkpoint to use and explains why, with a trend chart of the scores, a score table, a base / best / last comparison gallery and a full HTML report with every sample side by side. A run whose likeness never rose above the base model is called undertrained (train longer or with a higher learning rate). Works for every image and video model, FLUX.1 and SDXL included. **🔍 Analyze** scores any finished run that saved samples, also one trained without the finder.
  - Off by default. The scoring models (about 4.7 GB) download on first use to `Training_Models_Checkpoint_Finder`. Edit models are skipped: their samples need control images.
- **🧬 DoRA training for every model** — Qwen-Image, Qwen-Image 2.1, FLUX.2 Dev / Klein, FLUX.3 Klein, Z-Image, Krea 2, Ideogram 4, ERNIE-Image, Mage-Flow, HiDream-O1, Wan 2.1 / 2.2, LTX 2.3, MiniMax H3, Kandinsky 6, FLUX.1 and SDXL.
  - **Adapter Type (LoRA / DoRA)** is the first setting of the LoRA Network section and defaults to DoRA. Every shipped LoRA preset now trains DoRA; switch back to LoRA with one click at any time.
  - DoRA (Weight-Decomposed LoRA) learns a magnitude for every input channel next to the LoRA matrices, which usually follows the trained subject more faithfully at the same rank. Measured on every model's 32 GB preset: about 10% more time per step than LoRA (median of 18 models; the small fast Mage-Flow, HiDream-O1 and LTX 2.3 presets 29-43%) and the same VRAM within about half a GB.
  - **DoRA files load directly in ComfyUI and SwarmUI** (input-axis `dora_scale`, applied exactly by ComfyUI, Forge and A1111), checked with ComfyUI's own LoRA loader for every model it supports. Z-Image, Qwen-Image 2.1 and HiDream-O1 need the updated **SECoursesAudioTools** ComfyUI nodes, which also load layer names ComfyUI used to skip for LoRA files: Qwen-Image 2.1's MLP layers, Z-Image's q / k / v and every HiDream-O1 layer. Kandinsky 6 has no ComfyUI support yet.
  - Works with BF16, FP8, FP8-scaled and ConvRot INT8 base models, block swap, gradient checkpointing and torch.compile. Wan 2.2 runs that train the high- and low-noise experts together keep one DoRA magnitude per expert and save two files: `<name>.safetensors` for the low-noise model and `<name>_high_noise.safetensors` for the high-noise model.
- **AutomagicEXPERIMENT optimizer** (from Ostris AI Toolkit) next to Automagic v1-v3 on every training pipeline, including FLUX.1 / SDXL: Automagic v3's learning-rate controller with a full per-element second moment stored as ConvRot INT8.
- **🔍 Check dataset improvements** — folders inside a training folder are no longer reported as skipped, a **🔁 Repeats & steps** panel explains repeats and computes steps per epoch and total steps, and **🧹 Clean old caches** removes caches left by other resolutions or models (never images or captions).
- **Arguments typed any way** — Optimizer, LR Scheduler and Network Arguments accept spaces, commas, new lines, quotes and `key = value`.
- **Presets** — model paths are filled from the `Training_Models_*` folders next to the app on Windows and Linux (relative paths included), the last preset loads at start and older presets are recognized correctly.
- **2 px larger fonts** everywhere, and updated libraries: transformers 5.19, diffusers 0.41, newer accelerate / safetensors / huggingface_hub / PyAV.

---

## 12 October 2026 Version 36.0 Update

- **New unified interface** — 🖼️ Image Models, 🎬 Video Models, 🔊 Audio Models, 🧰 Tools and 📜 Version History. Pick the base model, choose LoRA or Fine-Tuning, and the measured preset for your GPU loads; every setting is grouped in searchable sections. The classic per-model tabs are still available with `python gui.py --classic`.
- **SDXL and FLUX.1 Dev training** through kohya sd-scripts, with the proven DreamBooth / LoRA presets for every GPU tier.
- **Presets in `Training_Presets`**, your own presets saved by name, the last preset per model reloaded at start, and presets of another model or training type detected before they are applied.
- **Live Training Monitor** (stages, step progress, loss chart, learning rate, speed, ETA, VRAM, log), **🔍 Check dataset** with problems and previews of what the model trains on, and a **⚡ VRAM panel** that shows what a changed setting does to VRAM before Start.
- **Settings reach the trainer exactly**: values are written in the types the trainer reads, pasted paths are cleaned, and Start / Print Command list every unusable setting by name before anything runs.

---

## 11 October 2026 Version 35.0 Update

- **Five new model families, each in its own tab**
  - **Qwen-Image 2.1** — LoRA and Full Fine-Tuning, plus editing LoRAs with ordered control images.
  - **ERNIE-Image** (Baidu, 8B) — LoRA.
  - **Mage-Flow** and **Mage-Flow-Edit** (Microsoft, 4B) — LoRA, text-to-image and instruction editing with 1-3 reference images.
  - **HiDream-O1** (pixel-space, single checkpoint) — LoRA and Full Fine-Tuning, t2i and i2i.
  - **Kandinsky 6 Lite** — video + audio LoRA.
- **Measured GPU-tier presets for every model** — 6, 8, 10, 12, 16, 24 and 32 GB tiers for all new models and for FLUX.2 Dev, FLUX.2 Klein 9B / 4B, Z-Image Base / Turbo, Krea 2, Ideogram 4, Wan 2.1, LTX 2.3 and MiniMax H3, LoRA and Full Fine-Tuning where the backend supports it. A tier ships only when a configuration really fits it; each folder's README lists any tier that cannot.
  - The presets of these models were trained on a real GPU with VRAM sampled every 100 ms. Training **and** caching keep at least 1.5 GB of the tier free, so their 32 GB presets never go above 30.5 GB. Some older Wan 2.2 and FLUX.1 presets keep less.
  - File names carry the tier and the measured peak (`24_GB_GPUs_21.3_GB_Quality_1.toml`); every model folder has a README table with peaks, speeds and settings.
  - Presets now live in one folder per model next to the app (`Qwen_Image_2.1_Training_Configs`, `FLUX_2_Training_Configs`, `Krea_2_Training_Configs`, ...), each with `LoRA_Training` and `Fine_Tuning_Training` sub-folders, like `Wan22_Training_Configs`.
- **⚡ GPU preset picker on every trainer tab** — filter by model, training type and GPU VRAM (auto-detected), the best preset for your GPU is pre-selected, and Apply loads it exactly like the Load button. Shipped presets are read-only.
- **LTX 2.3 Full Fine-Tuning** — new Training Mode in the LTX tab (dense BF16, fused Adafactor, trainable block-swap ring) with an automatic merge into an inference-ready single-file LTX bundle after training.
- **Live training monitor** under Start Training (phase, elapsed time, live VRAM and peak per GPU), **one-click model downloads** inside the new tabs, new downloader entries 20-26, and a faster UI (grouped navigation, lazily rendered tabs, Gradio run history disabled).
- **Backend**: musubi-tuner upgraded to upstream 0.3.6 + dev with transformers 5.17, plus the new model trainers and several fixes found while measuring the presets.

---

## 14 August 2026 Version 34.0 Update

- **Full MiniMax H3 video + audio LoRA training added**
  - Brand-new **MiniMax H3 Video Training** tab for text-to-video-with-audio (T2VA), first/last-frame FL2VA and reference-to-video Ref2VA training.
  - One Start Training button chains dataset generation → video/audio latent caching → Qwen3-VL text-embedding caching → training.
  - Joint audio supervision uses embedded audio or matching `.wav` files; silent clips are not incorrectly supervised toward silence.
  - Dataset rules are handled automatically: batch size 1, valid `17n+5` frame counts, 24 FPS normalization and 32-pixel resolution steps.
  - Guidance-distillation protection is enabled by default to preserve H3's CFG-distilled behavior.
  - Advanced teacher matching supports both the `first,last` endpoint teacher and the new `ref` self-reference teacher, with stronger teaching signals and real audio targets.
  - Sigma protection, timestep focus, DC/magnitude shaping, audio-loss weighting and video-only controls are exposed in the GUI.
- **Consumer-GPU memory support**
  - Automatically loads the approximately 21 GB pruned ConvRot INT8 H3 transformer.
  - Supports the NVFP4+AWQ Qwen3-VL text encoder with layer-by-layer CPU streaming.
  - Swaps up to 48 of H3's 50 transformer blocks with H2D-only block swapping.
  - Full BF16 checkpoints can use on-the-fly ConvRot INT8 and AdaLN pruning.
  - Compatible ComfyUI pre-quantized ConvRot INT8 checkpoints load directly; unsupported H3 FP8 configurations are blocked with a clear error.
- **Models and ready-to-use presets**
  - New **MiniMax H3 Training Models — Low VRAM** downloader bundle, plus optional higher-quality ConvRot INT8 text-encoder and Ref2VA transformer downloads.
  - `MiniMax_H3_LoRA_Demo_24GB.toml`: 384px, 124 frames, measured at 22.5 GB peak on an RTX 3090.
  - `MiniMax_H3_LoRA_Demo_Lowest_VRAM.toml`: 256px, 124 frames with heavy block swapping, measured at approximately 8.5 seconds/iteration on an RTX 5090.
- **LTX 2.5 quantization**
  - New Model Quantizer preset converts an original BF16 dev or distilled model into an approximately 22 GB ComfyUI-ready mixed BF16/INT8 ConvRot checkpoint.
  - The workflow detects the model variant, applies the benchmark-validated video layer plan, selects the ConvRot group size per layer, validates the architecture and writes a detailed JSON quality report.
  - Older V32.4 LTX 2.5 workflow configurations migrate automatically.
- **Model Quantizer improvements**
  - Added or improved profiles for Qwen VLM/Qwen3.5+, Chroma/Distilled, Mistral, NeRF, Radiance, visual encoders and other architectures.
  - Qwen VLM protection now handles the final language layer, embeddings, MTP weights and visual stack dynamically.
  - Added BF16/FP16 output selection and regex controls for layers that must preserve their source dtype.
  - Quantizer panels now appear only when relevant; preset/workflow switching, pre-quantized ConvRot validation and mixed group-size handling are more consistent.
- **Critical Full Fine-Tuning safety fix**
  - Runtime TOMLs now preserve LoRA versus Full Fine-Tuning / DreamBooth mode across FLUX, FLUX.2, FLUX Klein, Qwen Image, Z-Image, Ideogram 4 and Krea 2.
  - Older configurations infer the correct mode from their network settings.
  - Loading a saved or failed full-finetune run no longer silently changes it to LoRA, and the matching GUI panels update correctly after loading.
- **Reliability improvements**
  - Fixed H3 FlashAttention 2 dtype handling, CPU-offloaded activations before the final layer and condition-noise random-number aliasing.
  - Improved audio timestamp-jitter recovery and JSONL relative-path resolution.
  - Added official MiniMax H3 processor/configuration handling.
  - Fixed end-to-end H3 dataset validation and `flash_auto` launch support.
  - Expanded regression coverage across configuration round-trips, caching, quantization, teacher matching and dataset generation.
- New training tab interface below

<img height="600" alt="image" src="https://github.com/user-attachments/assets/5f1159ac-ce53-4f5e-8e27-ff458110a19e" />

- Updated model downloader bat file interface below

<img  height="600" alt="image" src="https://github.com/user-attachments/assets/f2726961-022e-4cfd-ae49-95e1d15a6309" />

- Demo presets folder screenshot below

<img height="600" alt="image" src="https://github.com/user-attachments/assets/cd38f0cc-7e17-4e20-a5de-b9b5fc18a46a" />

- To update, download the latest zip, extract and overwrite the existing files, run `Windows_Install_and_Update.bat`, and use the newest preset TOMLs.

## 13 August 2026 Version 32.3 Update

- Fixed a FLUX 2 Klein training bug and updated the related demo presets.
- Extract and overwrite the existing files, run `Windows_Install_and_Update.bat`, and use the newest preset TOMLs.

## 3 August 2026 Version 32.1 Update

- **Interface fully modernized and upgraded** — every screenshot in this post shows the new look.
- **LTX 2.3 full training capability implemented** with demo preset — even higher quality and faster INT8 ConvRot base training supported, same as Krea 2.
- Now even if you forget to write 1_folder_name (the repeating number) in dataset preparation, the app counts it automatically as 1 repeat and tells you exactly how to set it explicitly.
- **Automagic optimizers now fully working** — ported from the famous Ostris AI Toolkit (details below).
- Full version history is now inside the Gradio app — Version History tab.
- The post is fully updated so please read all. To update: get the latest zip file, overwrite previous files and run Windows_Install_and_Update.bat.

LTX 2.3 is unusual among supported families — a single checkpoint carries the DiT transformer, video VAE, audio VAE, vocoder and text-encoder connector weights. The app handles the whole pipeline for you, including the 8k+1 valid frame rule and FPS resampling — here is the built-in explanation of how LTX 2.3 training works:

![How LTX 2.3 training works — built-in guide](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/A_LTPRdRJptTTr2Dh_Agt.png)

**Automagic optimizers — which one should you pick?** Automagic is an experimental family of adaptive optimizers originally from Ostris AI Toolkit, integrated into this trainer — and not limited to Krea 2: every model offers it (FLUX.1 and SDXL without versions 1 and 2).

- **Automagic5 — the newest one (V41).** It finds its own learning rate for the whole training, with the constant scheduler and no warmup, and picks the fused or normal mode by itself like Automagic3 (verified across all 64 model/mode checks). Automagic4 is kept only for old presets.
- **Automagic3 — the longest tested one.** It automatically selects the correct operating mode: fused updates when your configuration is compatible, safe non-fused updates when you use gradient accumulation / clipping or other incompatible features (with a warning), and a compact sign-history state for its adaptive learning rate. Choose Automagic3 when unsure.
- **Automagic2 — lowest gradient memory, strict requirements.** It updates parameters during backward propagation, so it needs: one GPU and one process, Gradient Accumulation Steps = 1, Max Gradient Norm = 0, BF16 or no mixed precision (FP16 unsupported), Fused Backward Pass disabled (it manages its own) and Patch Optimizer for Block Swap disabled. If your configuration is incompatible, the trainer **stops before loading the model** and explains exactly which settings to change.
- **Automagic v1 — the most detailed adaptive state.** Adafactor-style second moment plus an adaptive per-element learning-rate mask; supports normal stepping, gradient accumulation, clipping and block swapping, at somewhat higher optimizer memory.
- **Learning-rate behavior:** for all Automagic versions the Learning Rate you set is only the *starting* rate — Automagic adapts it during training and bypasses external schedulers. Start from the model preset values, don't copy AdamW rates.
- Tested successfully with ConvRot (BF16 and INT8 backward) and Scaled FP8 base quantization.

---

## SECourses Musubi Trainer Premium App Full Features

## Why This App Exists

Kohya's Musubi Tuner is the best training backend in the open-source world — but out of the box it is a command-line tool: hand-written TOML files, manual model downloads, manual wheel compilation, and no Windows Torch Compile. I maintain my own fork of Musubi Tuner and wrapped it in a complete product: a full GUI, 1-click installers for Windows and every major cloud, an ultra-fast verified model downloader, researched configs for every GPU tier from 6 GB to 96 GB, and performance work that makes trainings up to 53% faster at identical quality.

This is not a thin wrapper. Every feature of Musubi Tuner is exposed — **100% parameter coverage** — plus dozens of features that exist only here: INT8 ConvRot quantized training, LTX 2.3 and MiniMax H3 video + audio training, LTX 2.5 quantization, guarded Windows SDPA acceleration, a model quantizer that beats GGUF Q8 quality, Automagic optimizers, and much more. It is updated constantly: **the Version History lists 55 updates since August 2025.**

![SECourses Musubi Trainer vs stock Musubi Tuner comparison](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/s2x-IOZChpAQ1IZNSUDHa.png)

## Up to 53% Faster Than Stock Musubi Tuner — Zero Quality Loss

I pre-compiled the entire acceleration stack myself (FlashAttention, SageAttention, xFormers, TorchAO, mslk — for Torch 2.13 + CUDA 13.1, abi3 wheels working on Python 3.10–3.13, on consumer and datacenter GPUs), and built an automatic Torch Compile toolchain that discovers and validates your MSVC/CUDA environment on Windows, caches the result for 30 days, and falls back safely if anything fails. The result — measured model by model against default Musubi Trainer settings, same exact output quality:

![Training speed-up benchmark chart — up to 53% faster](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/kXglvnJvZR2FuG0tKmBML.png)

- **Z-Image Base / Turbo : 53% faster · FLUX Klein 9B : 46% · Qwen 2511 Edit : 40% · Krea 2 : 36% · Qwen 2512 : 24.5% · Wan 2.1 : 22% · FLUX 2 Dev : 15.6% · Wan 2.2 : 15% · Ideogram 4 : 14%**
- All of it works out of the box on Windows and Linux — no compiler setup, no environment variables, no praying.
- On Krea 2 and LTX 2.3 you can stack the exclusive **INT8 ConvRot quantized training** on top — the measured speed table is in the Krea 2 section below.

## Every Model. One App.

LoRA and DoRA for all 39 models, and full fine-tuning for 24 of them: most image models, LTX 2.3 and 2.5 (video and audio), Kandinsky 6, and MiniMax H3. The picture shows the models of V34; the app's cards show today's list:

![Supported models and training modes matrix](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/NU3YnMGs8iT6lwqzZ7gUd.png)

## The Presets We have in the Zip File and the Automatic Installers

Everything in this post ships as one zip file. Extract it and you get the 1-click installers for Windows, RunPod, SimplePod and Massed Compute, the model downloader (Windows_Download_Training_Model_Files.bat / Download_Train_Models.py), the app starter, the instruction files for every cloud — and every researched preset folder shown below:

![Zip file contents — installers, downloader and preset folders](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/OnFcR-bKDOwKK1Vrjyp-U.png)

**Measured GPU-tier presets for every model family (new in V35)** — one folder per model inside `Training_Presets` (`FLUX_2_Training_Configs`, `FLUX_Klein_9B_Training_Configs`, `FLUX_Klein_4B_Training_Configs`, `Z_Image_Base_Training_Configs`, `Z_Image_Turbo_Training_Configs`, `Krea_2_Training_Configs`, `Ideogram_4_Training_Configs`, `Ideogram_4_6_Training_Configs` and `Ideogram_4_6_Edit_Training_Configs` (new in V40), `Wan_21_Training_Configs`, `LTX_2.3_Training_Configs`, `LTX_2.5_Training_Configs` (new in V38), `MiniMax_H3_Training_Configs`, `Qwen_Image_2.1_Training_Configs`, `ERNIE_Image_Training_Configs`, `Mage_Flow_Training_Configs`, `Mage_Flow_Edit_Training_Configs`, `HiDream_O1_Training_Configs`, `Kandinsky_6_Training_Configs`, `FLUX_3_Klein_Training_Configs`), each with `LoRA_Training` and, where supported, `Fine_Tuning_Training` presets for 6 / 8 / 10 / 12 / 16 / 24 / 32 GB GPUs (a tier ships only when a configuration really fits it). The tier presets were measured on a real GPU and tuned to keep 1.5 GB of VRAM free during training and caching (some older Wan 2.2 and FLUX.1 presets keep less); the tier and the peak are in the file name, and most folders have a README with peaks, speeds and settings. V41 adds 58 presets across Anima 2.9B (21 measured), MiniMax H3 Image / Edit, MiniMax H3 photos and fine-tuning, and Kandinsky S2V (510 presets in 37 folders total; training hyperparameters of the V41 models are estimates). In the app, the ⚡ preset picker pre-selects the right one for your GPU. The previous single demo folder (shown below for V34) was replaced by these folders:

![V34 demo training config presets, including MiniMax H3](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/LVtXuIFGJWQAF998Vd-3d.png)

**The full Qwen research config library** — separate LoRA_Training and Fine_Tuning_Training-DreamBooth tiers for every GPU class, plus complete example datasets for regular training and for Qwen Image Edit control-image training, and a Tutorial_Workflow.html reference:

![Qwen Training Configs folder — LoRA and Fine-Tuning tiers with example datasets](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/7AnBcG8rLfcTtYGOWDlde.png)

**A ready-made prompt library for testing your trainings** — demo prompt sets for style / character / product trainings, Gemini prompt-generator templates, and Grid_Find_Best_Checkpoint prompt files you use to X/Y-grid your saved checkpoints and find the best epoch:

![Qwen Training Tutorial Prompts folder — ready prompt libraries](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/DPC7lus0Xh9GoH_bLwyQe.png)

**The official Wan 2.2 config sets** — Text-to-Video, Image-to-Video and Text-to-Image folders distilled from my 64+ research trainings, with a Configs_Explanation guide image:

![Wan 2.2 Training Configs folder — T2V, I2V and T2I sets](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/1xLKR3ObEGjrj2SE4-spZ.png)

---

## The Grand Tour — Model by Model, With Real 4K Screenshots

Since V36 the app has five tabs: Image Models, Video Models, Audio Models, Tools and Version History. Each model is a card in one of them. The screenshots below show the older layout with one tab per trainer, which still opens with `python gui.py --classic`; the settings are the same.

### 1 — Qwen Image Training

The flagship tab. Trains Qwen Image, the new Qwen 2512, and Qwen Image Edit Plus 2509 / 2511 (with up to 3 control images and one-click auto-generated control images). LoRA and Full Fine-Tuning / DreamBooth, backed by my research of **over 50 complete trainings** — the resulting configs cover every GPU from 6 GB to 96 GB in quality tiers, so you load a preset matching your VRAM and press Start.

![Qwen Image Training tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/aByv9ZtT7zxyTU7yQoPC6.png)

And this is what one single tab actually contains — every Musubi Tuner parameter, organized, documented with tooltips, and searchable. You never touch a TOML file by hand again. Here is the Qwen tab, section by section:

**Configs, Accelerate & checkpointing** — preset save / load, the settings search bar, Accelerate launch options (multi-GPU, mixed precision) and complete checkpoint save / resume / retention management:

![Qwen tab 1/6 — configs, Accelerate and checkpointing](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/Dc7-jeLQuevjqoExnjayL.png)

**Dataset preparation** — point it at a Kohya-style folder (e.g. `1_ohwx man`) and the full dataset TOML is generated for you, including Qwen Edit control-image modes and automatic caption file creation. And if you forget the repeat-count prefix on a folder, the app does not silently guess: it counts the folder as 1 repeat and tells you exactly how to name it to set repeats explicitly:

![Qwen tab 2/6 — dataset preparation](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/99MyoxmTFdMPOykPkI0NX.png)

**Model settings, Torch Compile & caching** — BF16 model paths with auto-fill, FP8 base + Scaled FP8, Edit / Edit-Plus modes, Torch Compile controls, latent and text-encoder output caching:

![Qwen tab 3/6 — model settings, Torch Compile and caching](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/Aj2Y1cJ_56ywXHYLTggBN.png)

**Optimizers, scheduler & LoRA** — the full optimizer catalog including Automagic 1/2/3 with per-optimizer guidance, learning-rate schedulers, and every LoRA architecture option (DyLoRA, LoRA-FA, custom modules):

![Qwen tab 4/6 — optimizers, scheduler and LoRA](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/UFXuVihUYQYnE34JO5jUA.png)

**Training settings & sample generation** — epochs / steps, attention backends, block swap, gradient checkpointing, and live sample image generation during training:

![Qwen tab 5/6 — training settings and sample generation](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/bK1EvrIqQ97Hek_MYMRae.png)

**Advanced, metadata & Hugging Face** — flow matching and timestep sampling, SwarmUI auto-detection metadata, direct Hugging Face checkpoint upload, and the one-click training start:

![Qwen tab 6/6 — advanced, metadata and Hugging Face](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/7hurmaGbZYO7DzHPoJNbz.png)

### 2 — Wan Models Training

Everything Wan: 2.1 and 2.2, Text-to-Video, Image-to-Video, Text-to-Image, FramePack and Fun-Control — including proper dual-model Wan 2.2 training with smart CPU/GPU offloading. My Wan 2.2 configs come from **64+ research trainings analyzed on an 8x B200 machine**, published for literally every GPU tier.

![Wan Models Training tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/ZV5nMQiO6P6R8UlgFtsks.png)

The Wan tab is the deepest video-training UI in the app — here it is, section by section:

**Configs, Accelerate & checkpointing** — preset save / load, instant settings search, Accelerate multi-GPU launch, output naming, exact training resume from saved states, LoRA save precision and checkpoint retention (save every N epochs / steps, keep last N, save state on train end):

![Wan tab 1/7 — configs, Accelerate and checkpointing](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/PQUiH21Zf-TB7hncYkYpI.png)

**Video dataset preparation** — point it at Kohya-style folders of videos and/or images and the full dataset TOML is generated: frame extraction method (head / chunk / slide / uniform), Frame Stride, Frame Sample Count, Target Frames with **Auto Normalize** (scans your videos and clamps Target Frames to the shortest one so no clip is silently skipped), Maximum Frames, Source FPS override and automatic caption file creation:

![Wan tab 2/7 — video dataset preparation](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/C-pxSq-GiEaTZlLLJS_os.png)

**The built-in Complete Wan Dataset Guide** — a full reference rendered right inside the tab: the N*4+1 valid frame-count rule, optimal resolutions per model, video / image / mixed dataset folder structures, multiple datasets with different repeat counts, model-specific dataset recommendations (T2V, I2V, T2I, FLF2V, Fun-Control), automatic frame processing behavior, supported file formats and the experimental One Frame Training mode — you never need to leave the app to look any of this up:

![Wan tab 3/7 — built-in complete Wan dataset guide](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/xiZCOYjAoj5eSw3HHk3Rx.png)

**Wan model settings** — every Wan variant in one dropdown (T2V 1.3B / 14B, I2V, T2I, FLF2V, Fun-Control) with per-model max block swap limits, the **Wan 2.2 dual-model system** (high-noise + low-noise DiT paths with automatic timestep boundary switching and inactive-model CPU offload), DiT / VAE / T5 / CLIP paths with browse buttons and auto-fill, FP8 base + Scaled FP8 + FP8 T5, block swap with pinned-memory and H2D-only modes, VAE tiling / chunking, and Torch Compile with resident-blocks-only compilation for block-swapped training:

![Wan tab 4/7 — Wan model settings](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/dlrCg1q3-KhSPb5jayvGQ.png)

**Advanced timestep sampling, loss weighting & CUDA** — timestep sampling methods with Discrete Flow Shift guidance per model (Wan 2.2 T2V-A14B needs 12.0, I2V-A14B needs 5.0, Wan 2.1 needs 1.0 — the tooltip tells you), min / max timestep focus training, stratified timestep buckets for small datasets, loss weighting schemes (logit normal, mode), TF32 and cuDNN benchmark switches, and memory-efficient model-loading options:

![Wan tab 5/7 — timestep sampling, loss weighting and CUDA](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/fO1lF-ba7OQQLiveIgKuT.png)

**Training, network, optimizer & caching** — epochs / steps, attention backends (SDPA, FlashAttention, SageAttention, xFormers), gradient checkpointing, LoRA network dimension / alpha / dropout, the full optimizer + scheduler catalog, and separate latent-caching and text-encoder-caching controls with skip-existing and keep-cache behavior:

![Wan tab 6/7 — training, network, optimizer and caching](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/42NnYtB8c1TYqkX0Dpe0X.png)

**Samples, advanced, metadata & Hugging Face** — live sample video generation during training from a prompt file, advanced flags, SwarmUI auto-detection metadata, direct Hugging Face upload, then one click on Start Training runs latent caching → text-encoder caching → training back-to-back:

![Wan tab 7/7 — samples, advanced, metadata and Hugging Face](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/g4ObWKb5V6Kw_gbw_g5C-.png)

### 3 — FLUX Training

FLUX 2 Dev and FLUX Klein 9B / 4B — LoRA **and** Full Fine-Tuning. LoRA from as low as **5.6 GB VRAM** (Klein 4B, rank 128 at 1024px), 9.6 GB for Klein 9B, 18 GB for FLUX 2 Dev. Klein 9B trains 46% faster here than on the stock trainer.

![FLUX Training tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/9vrNlayFDTLn5OfadXGHI.png)

**Model family, dataset & model settings** — one Model Family dropdown switches the whole tab between FLUX.2 Dev and Klein 9B / 4B, LoRA or Full Fine-Tuning modes, dataset TOML generation with optional control images (for FLUX.1 Kontext-style training), DiT / VAE / text-encoder paths with auto-fill, FP8 base / scaled / text-encoder options and per-model block swap limits (FLUX 2 Dev up to 29 blocks, Klein 9B 16, Klein 4B 13):

![FLUX tab 1/3 — model family, dataset and model settings](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/DDM7AW3LThAarlq0oKJqx.png)

**Torch Compile, training & sampling** — Torch Compile backend / mode / dynamic shapes, flow matching and timestep settings, epochs / batch size / attention backends, live sample generation during training and latent + text-encoder caching controls:

![FLUX tab 2/3 — Torch Compile, training and sampling](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/a8ykn8n1ANIjYdJy2Pt9g.png)

**Optimizer, LoRA & advanced** — the full optimizer catalog with schedulers, LoRA rank / alpha / dropout, advanced flags, metadata and direct Hugging Face upload — then the one-click start:

![FLUX tab 3/3 — optimizer, LoRA and advanced](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/RoZHPNpkH9QLyqqWFCw-Q.png)

### 4 — Z Image Training

Z-Image Base and Turbo, LoRA and Full Fine-Tuning from **6 GB VRAM** — and the single biggest speed win of the whole app: 53% faster than stock. I published the first FP8 Scaled Z-Image Turbo model in the community using this very app's converter.

![Z Image Training tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/UeNpqAwgSy35VBVosIJc8.png)

**Configs, dataset & model settings** — Base or Turbo checkpoints, LoRA or Full Fine-Tuning / DreamBooth, dataset TOML generation with automatic captions, FP8 options, block swap and complete checkpoint management:

![Z Image tab 1/3 — configs, dataset and model settings](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/_15Kf931W7lEsd13KoaR5.png)

**Torch Compile, training & sampling** — the 53%-faster Torch Compile pipeline, flow matching and timestep settings, epochs / batch / attention backends, live sample generation and full latent + text-encoder caching:

![Z Image tab 2/3 — Torch Compile, training and sampling](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/KBGLqLsEAy98UwT7TknEC.png)

**Optimizer, LoRA & advanced** — optimizer + scheduler catalog, LoRA architecture settings, advanced flags, checkpoint retention, metadata and Hugging Face upload with the one-click start:

![Z Image tab 3/3 — optimizer, LoRA and advanced](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/I2gCy0yLQkKVF3VPfhRmB.png)

### 5 — Ideogram 4 Training

Ideogram 4 LoRA and Full Fine-Tuning with ready demo presets. Ideogram 4 loves structured JSON captions — and this tab is built for them: it pairs perfectly with my JSON-prompt captioning workflow ([tutorial](https://youtu.be/TW3MRdd0MV4), [Ultimate Image Captioner Pro](https://www.patreon.com/SECourses/posts/ultimate-image-captioner-pro-162527725)).

![Ideogram 4 Training tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/sT1S15L3C5n80z9KczL4q.png)

**Configs, dataset & model settings** — LoRA or Full Fine-Tuning, dataset TOML generation with automatic captions and **structured JSON-caption checking** (your caption files are validated with clear warnings before training, not after a wasted run), model paths with auto-fill, FP8 options and Torch Compile:

![Ideogram 4 tab 1/3 — configs, dataset and model settings](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/AVYoFiA3P_RAMRDXOi1rR.png)

**Flow matching, training & sampling** — flow matching and timestep settings, epochs / batch / attention backends, **Ideogram sampler presets for live sample generation**, loss diagnostics, caching and the optimizer catalog:

![Ideogram 4 tab 2/3 — flow matching, training and sampling](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/_6HUAyvtbyeZeY9lP19ZD.png)

**LoRA, advanced & Hugging Face** — LoRA rank / alpha / dropout, advanced flags, SwarmUI metadata and direct Hugging Face upload with the one-click start:

![Ideogram 4 tab 3/3 — LoRA, advanced and Hugging Face](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/PeD1-vSZy0HJ0_wrNZq9p.png)

### 6 — Krea 2 Training (with Exclusive INT8 ConvRot)

Krea 2 Raw and Turbo — LoRA and Full Fine-Tuning, 36% faster than stock. And Krea 2 is where I shipped something nobody else has: **INT8 ConvRot quantized training**.

![Krea 2 Training tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/24yc-cxY8iOyDYfLwduia.png)

ConvRot rotates the frozen base weights with a Hadamard transform before quantizing them to INT8, then runs the forward pass as a real fused Triton INT8 matmul. Scaled FP8 cannot do that — Krea 2's FP8 path has no FP8 matmul at all: it dequantizes the weights back to BF16 on **every forward pass** and then runs an ordinary BF16 matmul, which is why FP8 only saves VRAM and actually measures slower than BF16 once you are not bandwidth-starved. ConvRot's INT8 tensor-core path is a genuinely cheaper matmul — and INT8 tensor cores exist on every NVIDIA GPU from Turing onward, which finally makes Krea 2 fast on RTX 30 series cards that have no FP8 hardware at all.

**Measured end-to-end training speed** — real rank-128 LoRA runs at 1024×1024 through the GUI's own pipeline on an RTX 5090 (the shipped presets' exact settings; every number is the steady-state median over long runs):

![Krea 2 INT8 ConvRot measured end-to-end training speed table](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/3hkEAQ5SutoON0LrO8XBo.png)

- **Same VRAM class as FP8** (1 byte per base weight, and measured ~0.9 GB *less* peak VRAM than Scaled FP8), roughly **2.5x faster Linear forward than BF16 and 2.7x faster than Scaled FP8** in isolated kernel benchmarks — on both RTX 5090 and RTX 3090.
- **More accurate than Scaled FP8**: mean per-step loss deviation from the BF16 reference is 0.273% for ConvRot (bf16 backward) vs 0.289% for FP8, and generated images deviate from BF16 by the same amount FP8's do (1.25 vs 1.23 grey levels out of 255).
- The **demo preset now ships with ConvRot INT8 as the default**, and a new Krea_2_LoRA_Demo_High_VRAM.toml preset (blocks_to_swap = 16) collects 1.72x the throughput of the old FP8 default on 24 GB+ cards.
- Works with block swap, gradient checkpointing and torch.compile — triton ships with the installer on both Windows and Linux.

Here is where it lives in the interface — the Model Settings row with the ConvRot INT8 checkbox and the bf16 / int8 backward selector:

![Krea 2 Model Settings — INT8 ConvRot quantized training controls](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/cOqOGwv2VsApsWdwjBKOH.png)

**Configs, dataset & INT8 ConvRot model settings** — LoRA or Full Fine-Tuning, dataset TOML generation, and the model settings row where ConvRot INT8 lives: one checkbox plus a bf16 / int8 backward selector, next to FP8 Base + Scaled FP8, block swap up to 26 with H2D-only mode, and optional Turbo DiT for training-time samples. The GUI validates every illegal combination (ConvRot + FP8, ConvRot + Turbo sampling, ConvRot + Full Fine-Tuning) before anything launches:

![Krea 2 tab 1/3 — configs, dataset and INT8 ConvRot](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/kwUholbD22YxJDtxBsJGM.png)

**Flow matching, training & sampling** — flow matching and timestep settings with the Krea-2-specific shift schedule, epochs / batch / attention backends, live sample generation, caching and the optimizer catalog:

![Krea 2 tab 2/3 — flow matching, training and sampling](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/oaqJ8lWELGkHLXZs4As9z.png)

**LoRA, advanced & Hugging Face** — LoRA architecture settings, advanced flags, metadata and Hugging Face upload — a single click runs caching and training back-to-back:

![Krea 2 tab 3/3 — LoRA, advanced and Hugging Face](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/w6HX3g-869nNaw4yimRjH.png)

### 7 — LTX 2.3 Video Training (Added in V32)

The LTX tab provides full LoRA training for LTX-2 19B and LTX-2.3 22B text-to-video models — including **audio-video joint training**. The complete pipeline is chained behind one Start Training button: dataset TOML generation from your folders (the 8k+1 frame rule and 25 FPS resampling are handled for you), VAE latent caching, Gemma 3 12B text-encoder caching, then training. The demo preset trains a rank-128 LoRA on 24–32 GB GPUs, and the model downloader grabs the full ~59 GB model bundle with no gated-repo login needed.

**Model, quantization & video dataset** — LTX-2 19B / LTX-2.3 22B checkpoints with automatic version detection, Gemma 3 12B text encoder (single-file FP8 or HF folder with 8-bit / 4-bit loading), video / audio-video / audio-only training modality, first-frame conditioning probability, attention backends with split-attention VRAM control — and the richest quantization panel in the app: FP8 Base / Scaled with keep-blocks and W8A8 activations, **INT8 ConvRot** (quantize at load or load pre-quantized checkpoints, group size, MSE clip, per-layer quality report), NF4, block swap up to 47 blocks with pinned-memory and H2D-only modes, blockwise gradient checkpointing with CPU offload, and low main-RAM loading. Below it, the video dataset generator applies the 8k+1 frame rule, target FPS resampling and automatic captions:

![LTX 2.3 tab 1/3 — model, quantization and video dataset](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/c4qYV1lGvdgWoYGSNSm5G.png)

**Audio, caching, network & training** — audio source selection (video container or external .wav) with separate audio buckets, VAE latent caching with spatial / temporal tiling and chunking, Gemma text-encoder caching with pre-connector features for connector LoRA training, LoRA network settings with target presets (t2v / audio / full) and automatic ComfyUI-format export alongside the musubi format, AdaFactor-tuned optimizer defaults, timestep sampling with shifted_logit_normal, and video sample generation during training with tiled VAE decode, sampling presets and optional audio merge into the preview mp4:

![LTX 2.3 tab 2/3 — audio, caching, network and training](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/crn8JQz7AYlWN2tUzzcyT.png)

**Logging, metadata & one-click start** — TensorBoard / Weights & Biases logging, metadata, Hugging Face upload and the single Start Training button that chains VAE caching → text-encoder caching → training:

![LTX 2.3 tab 3/3 — logging, metadata and one-click start](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/TzcYo7CF-VSp7EnpMDmGx.png)

### 8 — MiniMax H3 Video + Audio Training

**MiniMax H3 LoRA / DoRA training** on consumer GPUs: text-to-video-with-audio (T2VA), first/last-frame FL2VA and reference-to-video Ref2VA. One Start Training button chains dataset TOML generation, video + audio latent caching, Qwen3-VL 32B text-embedding caching and training.

- **New in V41: photos alone** — a folder of images trains as single frames without the sound part, and the training samples are images; 27.5 GB at 1024 px with the INT8 model and no block swap (RTX 5090), with 6 `_Images` presets for 8 to 32 GB GPUs. Images and clips can share one run (short test, quality not judged). Full fine-tuning of the BF16 model is new as well (7 presets, 8 to 48 GB).
- **New in V41: training adapter, recommended for photos** — an alternative to the guidance loss that needs no extra pass; it also works beside the INT8 model. In our comparison with photos it gave the same likeness and cleaner pictures. The tab starts with the guidance loss, which stays the default for clips.

- **Dataset and audio safety** — batch size is fixed to 1, frame counts are normalized to the `17n+5` rule (released range 124–345), videos are normalized to 24 FPS, and resolutions use 32-pixel steps. Embedded audio or same-stem `.wav` sidecars provide joint audio supervision; silent clips are never trained toward silence.
- **Distillation protection and teacher matching** — the default guidance loss preserves H3's CFG-distilled behavior and automatically creates its unconditional probe cache. Advanced users can select the `first,last` endpoint teacher or the stronger `ref` self-reference teacher and tune sigma protection, timestep focus, DC/magnitude shaping and audio-loss weighting.
- **Consumer-GPU memory stack** — auto-detected approximately 21 GB pruned ConvRot INT8 transformer, approximately 15.7 GB NVFP4+AWQ text encoder with layer-by-layer CPU streaming, and H2D-only swapping for up to 48 of 50 transformer blocks. Full BF16 and compatible ComfyUI pre-quantized ConvRot checkpoints are supported; unsupported FP8 files are rejected before launch.
- **Measured presets (V35)** — 124-frame (5 s) clips at 512 px on 32 GB GPUs (30.0 GB peak), 384 px on 24 GB (21.7 GB) and 256 px on 16 GB (14.4 GB), all rank 128 with H2D-only block swap. On 12 and 10 GB GPUs, rank 64 with activation CPU offload (9.5 / 8.4 GB, much slower). 8 GB and smaller GPUs cannot train H3 with 1.5 GB of VRAM kept free.

![MiniMax H3 Video Training tab — T2VA, FL2VA and Ref2VA video + audio LoRA training](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/Y3e6_1J65e3Te14ypNeDg.png)

### 9 — Image Captioning

Automatic dataset captioning with Qwen2.5-VL, built in — and far deeper than a simple "caption my folder" button:

- **Single-image and batch captioning** with recursive subfolder scanning, live progress, ETA and a safe stop button.
- **TXT and JSONL output formats** — JSONL mode can optionally copy the images into a self-contained dataset, ready for structured-caption trainings like Ideogram 4.
- **FP8 model loading** to fit the captioner on smaller GPUs, and **automatic model unloading** to release VRAM the moment captioning finishes — so you can go straight into training.
- **Full generation control**: custom system prompt, temperature, top-k, top-p, repetition penalty and maximum tokens.
- **Caption post-processing rules**: prefix, suffix and word replacements — applied in the right order so your trigger words always end up exactly where you want them.
- Skip-existing or append-to-existing modes — recaption safely without destroying manual edits.

![Image Captioning tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/VHk22EXu-mdHwDySkCCe7.png)

### 10 — Model Quantizer

Turn your trained checkpoints (or any base model) into deploy-ready quants: FP8 Scaled, INT8 ConvRot, NVFP4, MXFP8, and since V41 W6A8 (6-bit, 25% smaller than INT8, verified on real Anima 2.9B in ComfyUI GPU) and W4A4 (4-bit, for experiments, not for quality). The INT8 Row ConvRot HQ preset produces quants that are **96.2% similar to BF16 while GGUF Q8 manages only 90.0%** — and they run about 2x faster than GGUF Q8 on RTX 3000 / 4000 / 5000. ComfyUI and SwarmUI load them natively. This is a full production quantization suite:

- **17 quality / workflow presets** and **43 model-family profiles** — FLUX, Klein, Krea, Ideogram, Wan, LTX, Qwen Image, Qwen VLM/Qwen3.5+, Chroma/Distilled, Mistral, NeRF, Radiance, visual encoders, Z-Image, Hunyuan, ERNIE, Gemma, T5 and more — each with recommended exclusions and defaults baked in.
- **Learned ConvRot** using SVD and Prodigy optimization, activation calibration and bias correction — the "Best Quality / Slow" preset that beats GGUF Q8.
- Optional **LoRA-informed calibration** — quantize a base model with your LoRA's behavior taken into account.
- **Per-layer control**: layer exclusions, sensitive-layer protection, mixed precision, dry-run analysis and automatic layer-template generation.
- **Single-file conversion queue and recursive folder batch conversion** — both with cancellation — plus low-memory conversion controls for modest machines.

- The **LTX 2.5** model preset creates the video-tuned approximately 22 GB ComfyUI checkpoint directly from the original BF16 dev or distilled model in one streaming pass. It automatically detects the variant and applies the benchmark-validated mixed BF16/INT8 layer plan, architecture checks, per-layer ConvRot group-size search and JSON quality report; older V32.4 workflow configurations migrate automatically.
- **Architecture-aware protection** dynamically preserves the final Qwen language layer, embeddings, MTP weights and visual stack. Pre-quantized ConvRot validation and mixed group-size handling were also strengthened.
- **Cleaner workflow controls** show quantizer panels only when relevant and keep preset/workflow switching consistent. BF16/FP16 output policy and a regex for layers that must retain their source dtype are exposed directly in the GUI.

![Model Quantizer tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/Nu2G3yw12oAN381kmomDw.png)

### 11 — LoRA Extractor

Extract a small, distributable LoRA out of any full fine-tuned / DreamBooth checkpoint — keep the full-quality fine-tune for yourself, ship the LoRA. Single-file and recursive batch extraction, configurable SVD rank and clamp quantile, device and precision selection, metadata preservation, and progress with cancellation:

![LoRA Extractor tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/ZGxWs5r8jp7GePJ8IhvTW.png)

### 12 — Model Merger

Merge **any number of base models and LoRAs**, each with its own percentage, for **every model the trainer supports** (same architecture only):

- **Base + LoRA → model** — bake one or more LoRA / DoRA / LoHa / LoKr files into a base model at any strength (100 % = as trained, negative removes). DoRA strengths behave as in ComfyUI and SwarmUI, so the merged model matches the LoRA used there at that strength.
- **Base + base → model** — mix several checkpoints by percentage (normalized to 100 %), or with raw weights for add-difference recipes (A 100 % + B 100 % + C −100 %); LoRAs in the same list are applied on top of the mix, top to bottom.
- **LoRA + LoRA → LoRA** — *Exact* stacks the ranks, so the merged LoRA equals the LoRAs applied one after another (DoRA files included: list the base model they were trained on, it is only the reference); *SVD* re-decomposes every layer to a rank you choose.
- Streams one tensor at a time from memory-mapped files on the GPU (or CPU): merging a DoRA into the 26 GB Krea 2 model peaked at 2.5 GB of RAM (PyTorch included) and 4.5 GB of VRAM; untouched tensors are copied byte for byte, metadata is kept, and an interrupted merge never leaves a half-written file.
- Reads BF16 / FP16 / FP32 models, scaled FP8 and INT8 ConvRot files (written back in their own format, or in BF16 / FP16 / FP32 / FP8), sharded models, bundles such as LTX's single file, the trainer's own LoRA files and the ComfyUI / PEFT / Diffusers layouts; every LoRA layer is matched to its tensor (fused q / k / v and MLP layers included) and anything that does not fit is refused with the reason.

### 13 — LoRA Post-Hoc EMA (NEW in V39.4)

Average the checkpoints of **one training run** into one LoRA. The saves near the end of a training differ from save to save; their exponential moving average is often steadier than any single one. Pick the run's folder and the app finds its checkpoints (epoch, step and final saves, in training order), you choose how many of the last ones to use and the average — **Power EMA** (EDM2's σ_rel, newer checkpoints weigh more) or a **fixed beta** — and a table shows each checkpoint's weight before anything is written. Runs on the CPU, no base model needed; Wan 2.2 high-noise expert files and Qwen-Image 2.1's ComfyUI copies of the same saves are averaged into matching files.

### 14 — LoRA Converter

Move your LoRAs between ecosystems without touching a script: **seven conversion profiles** covering Diffusers, Musubi, ComfyUI and SwarmUI formats, dedicated HunyuanVideo 1.5 and Z-Image conversions, single-file and recursive folder batch processing:

![LoRA Converter tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/G71vAxjHtm8xuqgj4FU4t.png)

### 15 — Image Preprocessing

A unique safety net: this tool runs your dataset through the **actual Musubi Tuner training code** and shows you exactly what the trainer will see — final resolutions, aspect ratios, bucketing decisions. It also catches the classic silent killer: EXIF-rotated images that would train sideways. Preview first, never waste a training run again.

![Image Preprocessing tab](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/STa9YIEOYrDA1PBZe6YmU.png)

### 16 — Version History

The full changelog of every release since V1 lives **inside the app** — every version in its own collapsible section with an Open / Close All button, so you always know exactly what changed and when. This app is in constant, active development: what you subscribe to today keeps getting better every single week.

![Version History tab — every release in collapsible sections](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/5rKrK8K-wqUcOLmMx5C6z.png)

---

## Preflight Guardrails — It Refuses to Waste Your GPU Time

The most expensive failure in training is the one you discover 20 minutes in — after caching, after model loading, after VRAM allocation. This app validates your configuration **before** any of that happens, with plain-language messages that tell you exactly what to change:

- Invalid full-fine-tuning and quantization combinations are rejected before model loading.
- FP8 conflicts are detected (e.g. fp8_base without fp8_scaled, FP8 + ConvRot).
- MiniMax H3's unsupported FP8 modes are rejected before caching or model loading; compatible ConvRot INT8 and NVFP4+AWQ formats are auto-detected.
- Unsafe block-swap combinations and per-model block-swap limits are enforced.
- Multi-GPU incompatibilities are caught before the run starts.
- Optimizer and mixed-precision conflicts are explained before VRAM is allocated — including the strict Automagic2 requirements, with a recommendation to switch to Automagic3 when needed.
- Krea 2 ConvRot conflicts with FP8, Turbo sampling and full fine-tuning are prevented outright.

## 1-Click Installation — Windows, RunPod, Massed Compute, SimplePod

- **Windows** : run **Windows_Install_and_Update.bat** — that's it. The installer creates an isolated Python 3.12 venv (your system and other apps are never touched), and uses ultra-fast **uv** installation with my pre-compiled wheels. The same bat file also updates existing installs.
- **RunPod / SimplePod** : follow **Runpod_SimplePod_Musubi_Trainer_Instructions.txt** — Python 3.12 is installed automatically. Installation is literally ~100x faster than pip thanks to uv.
- **Massed Compute & local Linux** : follow **Massed_Compute_Instructions_READ.txt**.
- Everything runs on **Torch 2.13 + CUDA 13.1** with pre-compiled FlashAttention, SageAttention, xFormers, TorchAO and mslk — supporting effectively every NVIDIA GPU: RTX 3000 / 4000 / 5000, A40, L40S, A100, H100, B200 and more.

### Windows Requirements

- Python 3.12.10 (3.10 / 3.11 / 3.13 also work), Git, FFmpeg, cuDNN 9.17+, CUDA 13.0, Visual Studio Community Edition with all C++ options, NVIDIA driver 590+.
- Follow this requirements tutorial video exactly : https://youtu.be/DrhUHnYfwC0
- Follow its updated post with links and screenshots exactly : https://www.patreon.com/posts/windows-AI-requirements-tutorial-111553210

### Cloud Registration Links

- **Massed Compute (recommended)** : [register here](https://vm.massedcompute.com/signup?linkId=lp_034338&sourceId=secourses&tenantId=massed-compute) — special SECourses coupon : **SECourses** — how-to starts at 12:58 : https://youtu.be/KW-MHmoNcqo?si=G1WbG-Qw4ujWvOtG&t=778
- **RunPod** : [register here](https://get.runpod.io/955rkuppqv4h) — how-to starts at 22:03 : https://youtu.be/KW-MHmoNcqo?si=QN8X8Sjn13ZYu-EU&t=1323
- **SimplePod (cheaper than RunPod — RTX 5090 at $0.45/hr vs $0.89/hr)** : [register here](https://simplepod.ai/ref?user=secourses) — [use our ready template](https://dash.simplepod.ai/account/explore/100/ref-secourses/) — tutorial from 21:51 : https://youtu.be/yOj9PYq3XYM?si=Z86wZZLBeYzWo1Qo&t=1311

## Built-In Model Downloader — Never Hunt for Model Files Again

- Run **Windows_Download_Training_Model_Files.bat** (or the cloud equivalents) and choose the bundle you need, for every model the app trains: all Qwen variants and Qwen-Image 2.1, Wan 2.1 (T2V 14B / 1.3B, I2V 480p / 720p, first-last-frame, Fun-Control 1.3B / 14B) and Wan 2.2 T2V / I2V, FLUX.1 Dev, FLUX.2 Dev, Klein 9B / 4B, FLUX.3 Klein, Z-Image Base / Turbo, Ideogram 4, Krea 2, MOSS-Image, ERNIE-Image, Mage-Flow and Mage-Flow-Edit, HiDream-O1, FIBO 2.0, Anima and Anima 2.9B, Ideogram 4.6, LTX 2.3 and 2.5, **MiniMax H3 Training Models — Low VRAM**, MiniMax H3 Image, Kandinsky 6 Lite, Kandinsky S2V and SDXL (RealVis v5). No bundle needs a Hugging Face login. Select several at once with comma lists or ranges — e.g. **1-3,5**.
- The public MiniMax H3 low-VRAM bundle is approximately 42.5 GB and needs no gated-repository login. Optional entries provide the higher-quality ConvRot INT8 text encoder and Ref2VA transformer.
- My own downloader engine (not the Hugging Face client): up to **16 parallel connections** reaching **~1 GB/s on cloud machines**, with an automatic **aria2 → Python range-downloader → Hugging Face hub fallback chain**, retry with exponential backoff, and resume that preserves partial downloads.
- **Integrity you can trust**: SHA-256 (or Git-SHA) verification of every file, immutable Hugging Face revision pinning, and **atomic installation** — an incomplete file can never replace a good one. Already-verified local files are reused across model folders instead of re-downloading.
- **It protects your disk and your time**: total download size is calculated and free disk space checked *before* anything starts; offline and force-redownload modes are available.
- The standard model bundles use BF16 weights where on-load quantization is supported, so Musubi can convert to FP8, FP8-scaled or ConvRot INT8 while loading. MiniMax H3 additionally offers compatible pre-quantized ConvRot INT8 and NVFP4+AWQ files for its consumer-GPU memory path.
- When you load any config, the app validates its model paths and **auto-fills them from the downloader's default locations** — on Windows, Linux and every cloud.

![V34 model downloader interface with MiniMax H3 training models](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/pBTxzQd0e4k1Zt0NtKHYw.png)

## Researched Presets — Not Guesses

- **Qwen Image** : LoRA + Fine-Tuning configs from my 50+ full training research runs, tiered from **6 GB to 96 GB GPUs**, in 50 / 100 / 200-epoch variants (folder: `Training_Presets/Qwen_Training_Configs`). 30+ result examples: [see this article](https://medium.com/@furkangozukara/qwen-image-lora-trainings-stage-1-results-and-pre-made-configs-published-as-low-as-training-with-ba0d41d76a05).
- **Wan 2.2** : official configs distilled from 64+ unique research trainings — Text-to-Video, Image-to-Video and Text-to-Image, for every GPU tier (folder: `Training_Presets/Wan22_Training_Configs`).
- **Krea 2** : LoRA presets quantize the frozen DiT with **INT8 ConvRot** (faster and slightly more accurate than Scaled FP8 at the same VRAM floor), measured per GPU tier (folder: `Training_Presets/Krea_2_Training_Configs`).
- **MiniMax H3** : measured LoRA presets for clips on 10 to 32 GB GPUs, rank 128 from 16 GB and rank 64 below (folder: `Training_Presets/MiniMax_H3_Training_Configs`).
- **Every other model** : measured 6-32 GB GPU-tier presets in one folder per model inside `Training_Presets` (`FLUX_2_Training_Configs`, `FLUX_Klein_9B_Training_Configs`, `Z_Image_Base_Training_Configs`, `Ideogram_4_Training_Configs`, `LTX_2.3_Training_Configs`, `Wan_21_Training_Configs`, ...), each with a README of measured peaks and speeds. They replace the V34 demo folder.
- Sample generation during training, TensorBoard / Weights & Biases logging with gradient statistics, training resume in the middle of an epoch, checkpoint retention policies and direct Hugging Face upload are all built in.

## Quality of Life You Will Not Find Anywhere Else

- **Search bar over 500+ settings** — type "block swap" and jump straight to the option, no panel hunting.
- **Tooltips everywhere** — every single parameter documented in plain language, with recommended values.
- **Config save / load** with automatic validation, model-path auto-fix and cross-platform path normalization (spaces in paths just work). Runtime TOMLs preserve LoRA versus Full Fine-Tuning mode, older configs infer it safely, and reloading a saved or failed full-finetune run no longer falls back to LoRA.
- **Dataset folder safety** — forget the N_ repeat prefix on a training folder and the generator counts it as 1 repeat and tells you exactly how to fix the name; a 0_ prefix (which would silently skip the dataset) is caught and corrected too, and every generated dataset reports its final num_repeats so you can verify at a glance.
- **Built-in dataset guides and normalization** — the Wan tab renders a complete dataset reference, while MiniMax H3 automatically enforces batch size 1, `17n+5` frame counts, 24 FPS and 32-pixel resolution steps.
- **Errors and warnings surface as Gradio notice bubbles** — no more scanning terminal walls.
- **Accurate step-speed display** almost immediately after training starts (fixed in my fork).
- **Automagic optimizers, now with Automagic5** (from Ostris AI-Toolkit) with adaptive learning rates — plus the full standard optimizer catalog, each with guidance and unsafe-combination validation before training starts.
- **Guarded SDPA acceleration on Windows** — external FlashAttention is used only after passing real CUDA forward/backward probes, with automatic fallback, so you get maximum speed without mystery crashes.
- **The active quantization is always visible** — training stdout states exactly which base quantization is live (e.g. "base weights quantized to ConvRot INT8 (224 Linears, fused Triton INT8 GEMM)"), so a silently slow fallback can never hide.

---

## Who Am I and Why Trust This

I am Dr. Furkan Gözükara (PhD in Computer Engineering) — SECourses is my full-time work: tutorials, research and production-grade AI apps. This trainer alone has had **55 updates since August 2025**, each with its changelog in the app. My configs are not copied defaults — they come from hundreds of paid-GPU research trainings that I publish and document. When something breaks upstream, my fork usually has the fix before the issue is even triaged.

## What Your Subscription Gets You

- The full **SECourses Musubi Trainer** app with 1-click installers (this post's zip file, updated constantly).
- All researched training configs — Qwen tiers, Wan 2.2 official configs, and demo presets for every supported model.
- Every other SECourses app and script in the [Patreon posts index](https://github.com/FurkanGozukara/Stable-Diffusion/blob/main/Patreon-Posts-Index.md) — SwarmUI installers, ComfyUI installers, captioners, upscalers and much more.
- Private Discord support — tell me your username and get your special rank : [SECourses Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388).
- Constant updates: when a new model drops, this app gets it fast — Krea 2, Ideogram 4, LTX 2.3 and MiniMax H3 were all added rapidly, with LTX 2.5 quantization following in V34.

**[→ Join SECourses on Patreon and download the latest zip file ←](https://www.patreon.com/cw/SECourses/membership)**

---

## How To Install and Use

### Windows

- Install the requirements (see the requirements section above), then just run **Windows_Install_and_Update.bat** for install and update.
- Run **Windows_Download_Training_Model_Files.bat** to download the exact right model files for your training.
- Start the app with **Windows_Start_App.bat**, load a preset config matching your GPU, generate your dataset TOML with the Generate Dataset Configuration button (Kohya folder logic, e.g. parent folder > `1_ohwx man`), and press Start Training.
- Follow the main tutorial for the complete workflow : https://youtu.be/DPX3eBTuO_Y

### Massed Compute (Recommended Cloud)

- Register via [this link](https://vm.massedcompute.com/signup?linkId=lp_034338&sourceId=secourses&tenantId=massed-compute) — coupon **SECourses** for all GPUs. GPU guide : https://www.patreon.com/posts/126671823
- Select RTX A6000 or better (L40S, A6000 ADA, A100, H100, RTX 6000 PRO), pick the **SECourses** image from the Creator dropdown, then follow **Massed_Compute_Instructions_READ.txt**.

### RunPod / SimplePod (Cloud)

- Register via [RunPod](https://get.runpod.io/955rkuppqv4h) or [SimplePod](https://simplepod.ai/ref?user=secourses) and follow **Runpod_SimplePod_Musubi_Trainer_Instructions.txt** — use the template written in the instructions file.

### Auxiliary Tools & Resources

- Ultimate Batch Image Preprocessing app : https://www.patreon.com/posts/120352012
- Batch Image Caption Editor app : https://www.patreon.com/posts/108992085
- How to install and use SwarmUI with ComfyUI backend : https://youtu.be/c3gEoAyL2IE
- Extremely fast Hugging Face upload / download notebook : https://youtu.be/X5WVZ0NMaTg
- Training style images dataset : [GTA5_Style_Dataset.zip](https://www.patreon.com/file?h=137551634&m=556630570) — model : [on CivitAI](https://civitai.com/models/2084406?modelVersionId=2358426)
- Example training images dataset : https://www.patreon.com/posts/114972274

## Version History

The complete changelog from V1 (28 August 2025) on is built into the app — open the **Version History** tab and expand any release. Highlights:

- **V41.5** — a sample prompt the model cannot use is reported at Start, not after the caching.
- **V41.4** — resumed fine-tuning of Qwen Image, Qwen-Image 2.1, Z-Image and HiDream-O1 continues at its step; Pause checks the free memory first.
- **V41.3** — pause, resume, save, sample and change Blocks to Swap in full fine-tuning too; HiDream-O1 samples with block swap fixed.
- **V41.2** — SDXL trains with Compile, LTX LoRA combines H2D-only block swap with activation CPU offload, Qwen Image trains with 59 swapped blocks.
- **V41.1** — change Blocks to Swap while a LoRA training is paused; safer H2D-only block swap for LTX 2.3 / 2.5.
- **V41** — MiniMax H3 Image and Edit, Anima 2.9B, Kandinsky S2V, MiniMax H3 from photos and with full fine-tuning, 510 total presets, Automagic5, safer saving, exact LoRA resume, faster page.
- **V40** — Ideogram 4.6 with LoRA, editing LoRA and full fine-tuning.
- **V39.3 / V39.4** — Model Merger for every model; Skip Checkpointing presets, run control, LoRA Post-Hoc EMA.
- **V39** — FIBO 2.0, Anima, MOSS-Image Edit, Krea 2 Turbo / Edit, Qwen-Image 2.1 Turbo, LTX 2.5 Pre-Trained.
- **V38** — LTX 2.5 training. **V37** — FLUX.3 Klein, DoRA for every model, Best Checkpoint Finder.
- **V36** — the unified interface, SDXL and FLUX.1. **V35** — five new models and measured presets for every GPU size.
- **V34.0** — MiniMax H3 T2VA / FL2VA / Ref2VA video + audio LoRA training; consumer-GPU ConvRot/NVFP4 memory stack and demo presets; LTX 2.5 quantization; quantizer upgrades; full-finetune config safety and H3 reliability fixes.
- **V32.3** — FLUX 2 Klein training fix and related demo-preset updates.
- **V32.1** — Interface fully modernized; Automagic optimizers fully working; dataset repeat-count safety (forgotten N_ folder prefixes counted as 1 repeat with a clear notification); full version history moved into the app.
- **V32** — LTX 2.3 (22B) / LTX-2 (19B) video training tab with INT8 ConvRot and audio-video modes.
- **V31** — Krea 2 INT8 ConvRot quantized training (faster than BF16, more accurate than Scaled FP8).
- **V30** — Massive performance release: up to 53% faster; Full Fine-Tuning for FLUX 2, Klein, Ideogram 4 and Krea 2; guarded Windows SDPA.
- **V29** — Torch 2.13 + CUDA 13.1 stack with self-compiled abi3 wheels; Krea 2 and Ideogram 4 training added; auto model-path detection.
- **V25 → V27** — uv installers (~100x faster), Qwen Edit 2511, Wan 2.2 official configs, FLUX / Z-Image tabs, Model Quantizer.

**Ready to train? [Join SECourses](https://www.patreon.com/cw/SECourses/membership), grab the latest zip file from [the Patreon post](https://www.patreon.com/posts/137551634), watch [the main tutorial](https://youtu.be/DPX3eBTuO_Y) — and your first LoRA can be training within the hour.**
