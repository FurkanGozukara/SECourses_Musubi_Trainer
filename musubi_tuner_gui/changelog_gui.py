import gradio as gr

# Each entry: (accordion title, markdown body).
# Newest first. The newest entry is rendered open by default.
CHANGELOG_ENTRIES = [
    (
        "V41.5 — 2 January 2027 — 📝 Sample Prompts Checked at Start, Every Large Model Tested",
        """
**📝 A sample prompt the model cannot use is reported when you press Start.** Before, the training stopped with an error only after all images and captions were cached. The message names the line and says what to change.

- **MiniMax H3**: samples have no guidance, no negative prompt and no control video, so a line cannot contain `--g`, `--l`, `--n` or `--cn`. This happened with prompt files written for another model.
- **Mage-Flow**: an edit prompt needs one to three reference images (`--ci`), a normal prompt cannot have one.
- **Kandinsky S2V**: an image (`--i`) and a speech file (`--ra`) belong together. Leave out both to use those of the first training clip.
- **Kandinsky 6**: a reference (`--ref`) needs Task r2av.

**✅ Pause, Resume and Blocks to Swap tested with the large models too.** Full fine-tunings of Krea 2, FIBO 2.0, Qwen Image, Kandinsky 6, Ideogram 4.6, MiniMax H3, MiniMax H3 Image, LTX 2.5 and FLUX.2 Dev drew samples, saved, paused three times and went on with another number of swapped blocks each time. All of them except FLUX.2 Dev were also stopped, resumed from the saved state and trained exactly the steps that were left. Their final weights differ from an undisturbed training by 0.1 to 0.4 %, about as much as two identical trainings differ from each other. For FLUX.2 Dev we made only the run with the pauses, which finished without errors and with clean samples.
""",
    ),
    (
        "V41.4 — 1 January 2027 — 🔁 Resumed Fine-Tuning Continues Where It Stopped, Safer Pause",
        """
**🐞 Fixed: resuming a full fine-tuning of Qwen Image, Qwen-Image 2.1, Z-Image or HiDream-O1.** Started again from a saved training state, these four loaded the weights and the optimizer but counted from step 0, so they trained all their steps once more on top of the finished ones. Now they continue at the step, epoch and image where the state was saved, as LoRA training and the fine-tuning of every other model already did.

- If you resumed one of these fine-tunings in an earlier version, it trained longer than you had set. Compare its checkpoints with samples before you use the last one.
- States saved by earlier versions continue at their step too, with a new order of the images.
- To train a finished run further, set higher Max Epochs (or Max Steps) than it had. With the same number there is nothing left to train.

**⏸️ Pause checks the free memory first.** A pause moves the model from the GPU to RAM, in fine-tuning the optimizer's state too. When that does not fit, the system could end the training, above all on rented machines with a memory limit (RunPod). Now the Run control panel shows how much is needed and how much is free, and the training simply goes on. You can close other programs and press Pause again, or use Stop after saving and resume later.

**💾 Less RAM on Windows with block swap and pinned memory.** RAM that the training no longer needs now goes back to Windows at once. FLUX.2 Klein 4B fine-tuning with 12 swapped blocks used 17.0 GB instead of 19.5 GB, at the same speed.

**📉 Right average loss after a resume.** When a fine-tuning was resumed in the middle of an epoch, the average loss in the progress bar was too low until that epoch ended, because the steps before the resume were counted as 0. The training itself was not affected.

**✅ Tested with the real models.** Fine-tunings of Qwen Image, Qwen-Image 2.1, Z-Image, HiDream-O1, Krea 2, FIBO 2.0 and FLUX.2 Klein 4B were stopped, resumed and trained exactly the steps that were left.
""",
    ),
    (
        "V41.3 — 1 January 2027 — ⏸️ Pause, Resume and Live Block Swap for Full Fine-Tuning",
        """
**⏸️ Full fine-tuning now has every button of the 🎛️ Run control panel: Save now, Sample now, Save state, Pause / Resume and Stop after saving. And as in LoRA training, you can type another number into Blocks to Swap beside ▶️ Resume and continue with it.**

- **Every model the app can fine-tune**: FLUX.1, SDXL, FLUX.2 Dev and Klein, Qwen Image, Qwen-Image 2.1, Z-Image, Krea 2, Ideogram 4 / 4.6, HiDream-O1, MOSS-Image, FIBO 2.0, Anima, MiniMax H3 and H3 Image, LTX 2.3 / 2.5 and Kandinsky 6, also with the Trainable Block-Swap Ring.
- **Pause frees the GPU**: the model and the optimizer's state wait in RAM, and PyTorch kept 0.1 to 0.5 GB of VRAM in our runs. Keep enough free RAM for both: about the size of the model file, and most for LTX 2.3 (a paused fine-tuning, and a change of its blocks, took up to 46 GB of RAM here).
- **Measured at 768 px on an RTX 5090, changed while paused:** FLUX.2 Klein 4B 10.5 GB without swap, 7.7 GB with 6 blocks, 5.1 GB with 13; Qwen-Image 2.1 9.6 GB with 18 blocks, 4.8 GB with 30; Z-Image 10.4 GB with 10 blocks, 5.5 GB with 24; MOSS-Image 9.7 GB with 8 blocks, 5.3 GB with 30; Anima 4.6 GB without swap, 1.8 GB with 22 blocks; FLUX.1 15.5 GB with 18 blocks, 7.3 GB with 32; SDXL 5.2 GB with 50 blocks, 3.4 GB with 66; LTX 2.3 at 768x512 21.0 GB with 18 blocks, 15.0 GB with 30. (Memory of the training itself; Windows shows a little more.)
- **The training stays the same**: runs with a sample, a save, four pauses and three changes had the losses of an unpaused run, and their final weights differ from it by less than 0.5 %, about as much as two unpaused runs differ from each other (SDXL repeats exactly; there it was 0.009 %). With Compile, a change can alter the order of the images in later epochs.
- **When the number cannot change**, the panel says why: bitsandbytes optimizers (AdamW8bit and similar) unless they update during the backward pass, LTX without such updates or with Motion Attention Preservation, and training on several GPUs.

**🐞 Fixed: HiDream-O1 training samples with block swap.** Every training sample stopped the training with an error about tensors on different devices. LoRA and fine-tuning presets that swap blocks can draw samples now.

**🐞 Fixed: FLUX.1 fine-tuning with swapped blocks and a normal optimizer** stopped at the first step. The app now says before the start what to turn on: Fused Backward Pass, Blockwise Fused Optimizers, or an Automagic optimizer. The presets were not affected.

**🐞 Fixed: Automagic5 with `batch_updates=True` and block swap** stopped fine-tuning with an error.
""",
    ),
    (
        "V41.2 — 1 January 2027 — ⚡ SDXL With Compile, Faster LTX on 8 GB, 59 Swapped Blocks for Qwen Image",
        """
**Three settings that stopped a training with an error, or that the app refused, now work. Nothing changes for trainings that already ran.**

- **⚡ SDXL with Compile and without block swap**: LoRA, DoRA and full fine-tuning stopped at the first step. Now they train, with the same losses as without Compile. Measured at 1024 px on an RTX 5090: DoRA (rank 16) 1.12 instead of 2.02 s/step, LoRA (rank 16) 0.67 instead of 0.85 s/step, full fine-tuning 0.81 instead of 0.84 s/step, at about the same VRAM. The first step compiles, which took from 10 seconds to over a minute. With block swap SDXL trains without Compile; changed to 0 blocks while paused, it compiles again.
- **🎬 LTX 2.3 / 2.5 LoRA: H2D-only block swap together with Checkpointing CPU offload.** The app refused this pair. Our 8 GB LTX 2.3 LoRA preset (42 swapped blocks with activation offload) trained at 4.8 instead of 9.5 to 9.8 s/step on an RTX 5090 after turning on H2D-only block swap, with 5.9 GB either way. The presets are unchanged, so turn it on yourself to use it.
- **🐉 Qwen Image: 59 swapped blocks.** The slider allowed 59 of the 60 blocks, but a training with normal block swap stopped at the first step. Now it trains: 5.5 GB at 10.0 s/step, against 5.8 GB at 9.0 s/step with 58 blocks (768 px, 6 GB preset, RTX 5090).
""",
    ),
    (
        "V41.1  — 1 January 2027 — 🔁 Change Blocks to Swap While Training Is Paused",
        """
**🔁 Press ⏸️ Pause, type another number into Blocks to Swap beside ▶️ Resume, and the training continues with it: more blocks when VRAM runs high, fewer when there is room. Nothing restarts; step, optimizer and LoRA stay as they are.**

- It works for LoRA / DoRA training of every musubi model, FLUX.1 and SDXL, with every swap type (normal, pinned memory, H2D-only), with and without Compile. You can start without block swap and add it later, or take it away again.
- Measured in real trainings on an RTX 5090 (768 px, rank 16), changed while paused: FLUX.2 Klein 4B 16.1 GB without swap, 12.6 GB with 8 blocks, 11.1 GB with 13; Qwen-Image 2.1 16.0 GB without swap, 11.9 GB with 10 blocks, 4.2 GB with 29; FLUX.1 23.2 GB with 8 blocks, 11.8 GB with 30; SDXL 6.6 GB without swap, 2.8 GB with 60 blocks.
- More blocks make steps slower, as at the start of a training. With Compile on, the first step after a change compiles again, which takes some seconds; SDXL continues without Compile after a change (until V41.2).
- A number the model cannot use is refused with the reason, and the training stays paused with the old number. Typing nothing new resumes exactly as before.
- Block swap and Skip Checkpointing exclude each other: swapping blocks turns Skip Checkpointing off, and going back to 0 blocks turns it on again.
- Not for full fine-tuning (until V41.3), training on several GPUs, or a model that is compiled as a whole: their block swap is set at the start. The panel gives the reason when a run cannot change it.
- From the command line: `sd-scripts/tools/run_control_cli.py resume --blocks_to_swap N`.

**🐞 Fixed: Pause with H2D-only block swap on Kandinsky S2V.** After Resume the last swapped block continued with the weights of another block, without an error message. If you paused and resumed a Kandinsky S2V training with H2D-only block swap in V41, train that LoRA again. The shipped presets do not use H2D-only swap for this model, and other models were not affected.

**🐞 Fixed: LTX 2.3 / 2.5 LoRA training with H2D-only block swap.** When the GPU fell far behind, for example with other programs on the same GPU, a swapped block could be loaded over weights that were still in use, and that step trained with wrong values. In 508 such loads of real LTX 2.3 trainings on an RTX 5090 it never happened, so LoRAs you already have are most likely fine; now it cannot happen on any GPU.
""",
    ),
    (
        "V41 — 27 December 2026 — 🖼️ MiniMax H3 Image, 🎎 Anima 2.9B, 🗣️ Kandinsky S2V, H3 from photos & fine-tuning, 🧪 Automagic5, faster page",
        """
**🆕 Four new model cards, 510 total presets across 37 folders, MiniMax H3 training from photos alone and full fine-tuning, the Automagic5 optimizer, a page that opens about four times faster, safer saving and exact resume, and fixes that change some results: please read "Results that change" below.**

**🖼️ MiniMax H3 Image and MiniMax H3 Image Edit (new cards)**

- Text-to-image (LoRA / DoRA and full fine-tuning) and editing with reference images (LoRA / DoRA; each target's references go into a `control_images` sub-folder).
- The model draws an image in 6 steps without CFG. Training uses exactly those six noise levels, so Timestep Sampling and Flow Shift have no effect here.
- ostris' training adapter is on while training and is left out of the training samples and of the saved file.
- Tested on the real model: DoRA rank 128 at 1024 px on the INT8 model without block swap peaked at 26.4 GB for text-to-image and 28.8 GB for editing with one reference (RTX 5090). The 32 GB Edit preset swaps 6 blocks (measured 27.9 GB with samples). The text-to-image DoRA works in ComfyUI (same prompt and seed give the same person and scene). Resuming works: a resumed training behaves like the uninterrupted one. Two trainings with the same seed do not give exactly the same LoRA with this model. In a run with 13 photos the face match with the person rose from 0.01 to 0.66 after 455 steps (portrait prompt, three seeds). With captions of only the trigger word, prompts without it took over part of the look too. An Edit DoRA trained 144 steps on six test pairs and followed them, while another instruction still worked: that shows that Edit training works, not how well it learns a particular edit. Full fine-tuning passed end-to-end (20-step AdaFactor train, 40 GB checkpoint save, reload and resume with Automagic5, all 211 trainable matrices updated and the 52 AdaLN tensors kept frozen, plus 8 GB LoRA preset verified with samples at 5.81 GB on Linux).
- Shipped presets: 6 LoRA (8 to 32 GB) and 6 full fine-tuning (8 to 32 GB) for MiniMax H3 Image, plus 5 LoRA (10 to 32 GB) for MiniMax H3 Image Edit.
- Downloads: **MiniMax H3 Image** (about 38 GB, INT8 model for LoRA and Edit). Fine-tuning needs the BF16 model as well, which is its own entry in the downloader.

**🎬 MiniMax H3: train it on images, on clips, or on both**

- **Images only:** point the card at a folder of photos, no video needed. Tested on one RTX 5090 with 13 photos at 1024 px (INT8 model, DoRA rank 128, training adapter, no block swap): 27.5 GB with training samples, 1.73 s/step with samples and saves. The face match with the person rose from 0.04 to 0.50 after 312 steps and fell to 0.29 after 520 (one portrait prompt, one seed), so compare the checkpoints in the middle. Prompts without the trigger word took over the person's look too. ComfyUI's loader takes the whole file. Six photo presets (`_Images`, 8 to 32 GB) ship alongside the five clip presets.
- **Images and clips in one run**, also from one folder: images never touch the sound loss. Tested briefly with 13 photos and two clips: both kinds train and the sound stays; we have not judged the quality.
- **Full fine-tuning** of the BF16 model (new): 7 shipped presets (8 to 48 GB). Tested on the real model (13-step train, 40.2 GB save, reload, resume with bit-equal step-5 loss, and ComfyUI key check with 0 missing/unknown/mismatched keys).
- **Image editing & references:** Task fl2va with Use Control Images, or Task ref2va with references (short runs verified mechanics: all 200/200 LoRA layers trained with reference encoding; edit quality not judged).
- **Training adapter: recommended when you train on photos.** It needs no extra pass and also works beside the INT8 model, so the 40 GB BF16 file is not needed for a LoRA. In our comparison (one photo set, 520 steps, four seeds) it learned the person as well as the guidance loss, with cleaner pictures that follow the prompt better. The tab still starts with the guidance loss, which stays the default for clips. The adapter comes with the MiniMax H3 downloads. Save every few epochs and choose by the samples: the last save is not always the best one.
- **Less RAM while loading:** loading the text encoder with streamed layers peaks at 15.3 instead of 29.4 GB of RAM, and with block swap only the swapped blocks go through RAM (LoRA training). MiniMax H3 Image uses the same loader.
- **Training samples need less VRAM:** blocks of the model wait in RAM while a sample is decoded. When most blocks are swapped, the 4.9 GB video VAE itself runs layer by layer: about 1 GB instead of 5.5 GB for a 1024 px photo, with identical pixels. On an RTX 5090 that took about 13 seconds for the photo and 22 seconds for a 5-second clip at 384x576.

**🎎 Anima 2.9B (new card)**

- The 40-block Anima has its own card: LoRA / DoRA and full fine-tuning, on BF16 or INT8 ConvRot. Block Swap goes up to 38 blocks and Skip Checkpointing up to 40, read from the file.
- Tested on one RTX 5090 at 1024 px without block swap: DoRA rank 128 9.5 GB and 2.1 s/step, on the INT8 model 6.9 GB, fine-tuning 7.4 GB. A 1024 px training sample needs up to 17.7 GB for a moment; a smaller GPU decodes it on the CPU. ComfyUI loads the whole DoRA, and a fine-tuned model loads and trains again.
- 21 measured presets ship (7 BF16 LoRA, 7 INT8 LoRA, 7 full fine-tuning, 6 to 32 GB).
- A LoRA fits the size it was trained on: train on this card for Anima 2.9B, on the Anima card for Anima-Base, Aesthetic and Turbo.
- Downloads: **Anima 2.9B** (about 7.3 GB) and an optional INT8 ConvRot model (about 3.1 GB).

**🗣️ Kandinsky S2V 1.0 (new card)**

- A card for LoRA / DoRA training of the speech-to-video model that turns a reference image, a voice recording and a prompt into a talking video. Lite and Pro.
- Tested with short runs: training, saving, clean talking samples and resuming from a saved state all work, and the speech changes the mouth and head movement. A long training and the lip sync were not judged yet.
- 7 presets for 6 to 32 GB GPUs: all caching peaks and the 16 and 32 GB training peaks are measured; the remaining training peaks are estimates.
- The dataset is clips of up to 125 frames at 25 fps, each with speech and a caption. Low-VRAM Text Caching streams the speech and text encoder through the GPU.

**📊 Presets for the new models (510 total across 37 folders).** Learning rate, rank and step counts of the V41 models are estimated from the model makers' recipes and from related models, not from a hyperparameter study. Anima 2.9B's 21 presets are measured for VRAM; MiniMax H3 Image, H3 Image Edit, H3 photos / fine-tuning and Kandinsky S2V combine measured points with block-scaled estimates. Only LTX 2.5 Audio and LTX 2.3 Audio (plus SDXL LoRA and Z-Image Turbo fine-tuning) have no shipped presets yet.

**🧪 Automagic5 optimizer** (from ai-toolkit)

- It finds its own learning rate during the training; the live monitor shows the rate it is using, and your Learning Rate is only the start.
- You can choose it for every model: verified across all 64 model/mode checks (every image, video, edit, Turbo, INT8, audio, and full fine-tuning trainer — finite loss, live learning-rate adaptation, Automagic5 CUDA kernels, and clean checkpoint reloads).
- Choosing an Automagic optimizer now turns Fused Backward Pass off by itself.
- Automagic4 stays for old presets but is no longer recommended: its author withdrew it.

**🧮 Model Quantizer**

- Two new formats for current ComfyUI versions: **W6A8** (6-bit weights, 25% smaller than INT8) and **W4A4** (4-bit, experimental). Verified on real Anima 2.9B converted to W6A8 (2.65 GB, 0.59 GB VRAM, 4.08 GB RAM) and loaded on ComfyUI GPU (40/40 layers OK, mean weight error 0.0193, output error 0.0213); W4A4 verified on synthetic ComfyUI GPU load checks (no pictures made yet).
- 14 new model filters (43 model-family profiles and 17 quality presets total), including MiniMax H3, MOSS-Image, FIBO 2.0, Mage-Flow and HiDream-O1.
- Large layers are converted in parts to use less VRAM: on real Ideogram 4.6 BF16, VRAM allocated dropped from 1.23 to 0.53 GB (reserved 1.49 to 0.55 GB) and RAM from 9.66 to 8.28 GB with matching outputs. A learned FP8 / INT8 conversion can finish a layer on the CPU when the GPU runs out of memory (off by default).
- Layers that are left out keep the data type of the source file.

**💾 Safer saving (all trainers)**

- **Saving a LoRA needs less extra memory**, because the file is no longer built two more times in RAM: about half as much in the main trainer (measured on Linux), about 60% less for a real SDXL DoRA (Windows, RAM plus page file). A save that ran out of memory could end the training without a clear message.
- **A failed save no longer damages an older checkpoint:** LoRAs and fine-tuned models are written as `<name>.partial` first and renamed when they are complete (verified across Kandinsky 6, Anima, MiniMax H3, FLUX.1 and SDXL).
- **One warning line** before a save when memory or disk space looks too small.
- Fine-tuning gains the last two points; its saves need as much memory as before. The saved weights are the same.

**⚡ The page opens and reacts faster.** The first load went from 7.2 to 1.8 seconds (median of five rounds on one PC). Changing the model and typing a number keep the browser busy for less time too. Clean old caches and the Tools fields fit on phones and tablets, and unchecked boxes have a visible border in the light theme.

**🎯 Results that change against V40**

- **FLUX.1 and SDXL: the same seed gives slightly different results.** FLUX.1 and SDXL now train every image exactly as often as its repeats say: the first batches of an epoch came from the previous epoch's shuffle, so some images were trained twice and others not at all. The other models already shuffled correctly and keep their order.
- **Several GPUs:** every GPU now trains on its own noise and timesteps (verified with two-process CPU tests). With a seed set, all GPUs drew the same ones. A resumed LoRA run goes on with new image orders instead of repeating the first epochs. Single-GPU training is not affected.

**🐛 Fixes**

- **Krea 2 Turbo and Qwen-Image 2.1 Turbo could train without their training adapter.** Loading a Turbo preset before its files were downloaded emptied the Training Adapter path, without a message. The path now stays, and Start names a missing file; a saved preset with an empty path gets it back when you load it. If you loaded a Turbo preset in V40 before the download, that LoRA was probably trained without the adapter: consider training it again.
- **SDXL LoRA with block swap** stopped with "object of type 'bool' has no len()" before the first step. It trains now. Only runs where you had raised Blocks to Swap yourself were affected: the default is 0, and the SDXL fine-tuning presets use other code.
- **Resume, LoRA of all models:** a resumed run continues in the middle of an epoch with the images that were still to come, and with the right step, epoch and file numbers. LoRA runs of MiniMax H3, Kandinsky 6 and Qwen-Image 2.1 (and Turbo) started at step 0 again and trained the full number of steps; the other models showed some images of the interrupted epoch twice and left others out. LTX audio training and runs on several GPUs continue at the right step, but not with exactly the same images or noise.
- **States saved with V40 and earlier still load.** Their step is read from the state's learning-rate schedule (`scheduler.bin`) or its folder name; if neither has it, the log says so and the count starts at 0. The interrupted epoch gets a new image order.
- **Resume, FLUX.1 and SDXL:** a resumed run continues where the state was saved, for both LoRA and full fine-tuning (verified on real FLUX.1 LoRA, SDXL LoRA and SDXL fine-tuning runs: step after resume bit-equal, same images and timesteps). Before, it trained the full number of steps again. Older LoRA states load. To train a finished run further, raise Max Epochs or Max Steps.
- **FLUX.1 and SDXL LoRA, FLUX.1 fine-tuning:** the progress bar counts the first step and ends on the final step; it stayed one step behind before (verified on Windows through the live app). The training itself was right.
- **Resume, full fine-tuning** with Fused Backward Pass (Anima, FIBO 2.0, FLUX.2, FLUX Kontext, Ideogram 4, Kandinsky 6, Krea 2, MOSS-Image): the run uses the learning rate of the resumed schedule instead of the old one (verified on real Kandinsky 6 R2AV linear-schedule resume).
- **LTX 2.3 and LTX 2.5 fine-tuning reload:** DiT-only fine-tuned checkpoints now preserve the model configuration metadata and strip the wrapper prefix on load, so continuing training from a DiT-only fine-tune works cleanly (verified on real LTX 2.3 and LTX 2.5 fine-tune reloads).
- **Kandinsky 6 latent caches could be cut off** (V35 to V40). With Frame Extraction "full", or typed lengths such as 61 or 125 frames, the last 4 frames of a clip were missing while its sound was complete. With little free VRAM or a low VAE Tiling Memory, larger sizes could also lose rows at the bottom or columns at the right edge, in caches and in samples. Start now finds cut caches and makes them again, as long as latent caching is on (the default); otherwise training stops with a message. The shipped presets and the default of 121 frames use safe lengths.
- **Caching** stops with an error that names the file when an encoder returns NaN or Inf. Before, NaN was replaced by zeros and trained. If an earlier caching run warned about NaN, delete those caches.
- **Fine-tuning with Fused / Triton AdaFactor:** a NaN or Inf gradient no longer damages the model. The update of that layer is skipped and the log says how often it happened.
- **Fused Backward Pass on several GPUs** is refused with a clear message (HiDream-O1, Qwen Image, Qwen-Image 2.1, Z-Image fine-tuning): each GPU would have trained its own copy.
- **Ideogram 4 / 4.6:** text features are prepared on the GPU and only for the text, with the same output apart from rounding. The 24 GB LoRA preset we measured on Ideogram 4.6 needs about 2.9 GB less VRAM (19.4 → 16.4 GB, same loss).
- **INT8 ConvRot in FP16:** very small activations are no longer lost.
- **MiniMax H3:** caching with Disable MMAP on no longer stops with an unknown option.
- **Wan 2.1 text-to-video:** caching the videos no longer loads the CLIP model, which this training never uses. Every clip was encoded twice when a CLIP path was set, as in our presets. Existing caches stay valid.
- **Wan 2.2 text-to-image, both 12 GB presets:** images are cached on the GPU (about 5.6 GB) and texts on the CPU. It was the other way round, although the text encoder needs 11 GB of VRAM. The training settings are unchanged.
- **Automagic v1** no longer stops at the first logged step when TensorBoard or another tracker is on.
- **FLUX.1 / SDXL sample prompts** that begin like an option ("n gauge train ...") are read as text.

**⚠️ Known limits**

- **AdaFactor with full BF16:** loading a training state rounds the optimizer's memory to BF16, as before. A resumed run comes very close to the uninterrupted one but is not bit-for-bit equal.
- **Automagic5 fine-tuning in BF16:** the part of an update that is smaller than one BF16 step is not saved in a training state. The rest of the state comes back exactly.
- **W4A4 is for experiments, not for quality:** its error in our test was about 0.21, against 0.02 for W6A8 and 0.01 for INT8.
- **Training states and the merge, extract and resize scripts** still write straight to their final files, without the `.partial` step and the warning.
- **MiniMax H3 Image, fine textures:** very fine weave, newsprint and similar textures can show a grid of small purple marks. They come from the model's own image VAE, not from your LoRA; ComfyUI draws them too.

**🧰 Wan 2.1 / 2.2:** ConvRot INT8 is a new base quantization option for LoRA training (verified on Wan 2.2 T2I and two-expert T2V DoRA runs: ~1 GB less VRAM than FP8 at matching loss, clean 33-frame 832x480 sample, all 400/400 DoRA patches accepted by ComfyUI; no shipped preset uses it yet), and `--vae_cache_cpu` saves 2.0–3.1 GB of VRAM during latent caching at 768–960 px.

**⬆️ Gradio 6.34.** The other libraries stay at their V40 versions.

**🧪 Checked:** 5,981 CPU tests passed on Windows across all four repositories (0 failed, 0 errors, 249 CUDA-only skipped; 0 regressions against V40), all 39 model cards and 57 recommended presets verified end-to-end in the live Gradio UI (0 console errors, 0 layout overflows, 0 shifted settings), real `Windows_Start_App.bat` launch verified, and real Windows GPU runs checked for SDXL LoRA progress bar and Kandinsky 6 cut-cache handling.
""",
    ),
    (
        "V40 — 13 December 2026 — 🎨 Ideogram 4.6 (LoRA, Edit, Fine-Tuning), faster INT8 start, Ideogram 4 position fix",
        """
**🎨 New model: Ideogram 4.6 dev — LoRA, editing LoRA and full fine-tuning, with measured presets for every GPU tier.**

- Two new cards in 🖼️ Image Models: **Ideogram 4.6** (LoRA / Fine-Tuning) and **Ideogram 4.6 Edit** (the model learns an edit from each target image and its reference images in a `control_images` sub-folder, fed the way Ideogram's 4.6 edit pipeline feeds them).
- Downloader bundle **Ideogram 4.6 Training Models** (about 29.7 GB): the BF16 DiT, the Ideogram 4 text encoder and VAE, and ostris' Ideogram 4.6 training adapter.
- LoRA trains on the BF16 DiT quantized to ConvRot INT8 while loading, with ostris' training adapter merged in; training samples leave the adapter out and use Ideogram's 12-step sampler without CFG, so they show your LoRA on the plain model. Timesteps follow Ideogram's own LoRA recipe.
- Why the adapter stays on: a 120-epoch DoRA study at LR 1e-4, the same training with and without it, judged blind on seven prompts: with the adapter every prompt kept its scene to the end and won at epoch 120; without it the images drifted to the training photos' framing and broke by epoch 120 (doubled faces, warped hands).
- Presets measured on an RTX A6000 (DoRA rank 128, AdaFactor LR 1e-4, 1024 px):
  - **LoRA:** 19.5 GB without block swap on 24 / 32 GB (5.4 s/step), 14.2 GB on 16 GB (7.8 s/step), 10.2 GB on 12 GB, down to 4.1 GB at 512 px on 6 GB.
  - **Edit LoRA** (one reference per target): 22.4 GB without block swap on 32 GB (6.6 s/step), 21.5 GB on 24 GB (6.5 s/step), 14.3 GB on 16 GB, down to 6.1 GB at 512 px on 8 GB.
  - **Fine-tuning** (BF16, fused AdaFactor at LR 1e-5): 30.1 GB without block swap on 32 GB (6.3 s/step), 22.2 GB on 24 GB (11.8 s/step), 14.3 GB on 16 GB, 10 GB at 768 px on 12 GB.
- Speeds were measured one preset at a time; every preset's description gives its own.
- Checked: a trained DoRA loads in ComfyUI with every key, a fine-tune saves the released file layout, Edit training samples render with their reference images, and the Model Merger handles Ideogram 4.6.

**🐛 Ideogram 4: rotary position frequencies stay in full precision.** The Ideogram 4 presets load the DiT in BF16, and that cast also rounded the model's rotary position table: the angles between text and image tokens were off by up to 59 radians, in training and in training samples. The table now stays in float32 through every cast.

**⚡ Faster start for ConvRot INT8 training.** The INT8 kernels used to tune themselves again for every new caption length; they now tune once per size group: the first pass over 40 caption lengths took 34 s instead of 362 s on an RTX A6000, with the same training speed (every ConvRot INT8 training except LTX, which has its own INT8 path).

**🐛 Fixes**

- **Validation loss** no longer drops captions (FLUX.1 / SDXL validation datasets and MOSS-Image), so validation losses compare between runs.
- **Ideogram 4 / 4.6 and HiDream-O1** with Timestep Sampling uniform_shift or krea2_shift trained one thousandth of a step away from the noise they were given; fixed.
- **Training on top of a LoRA with another alpha** (Network Weights) now uses the loaded file's alpha for its scale.
- **Model quantizer:** layers you exclude are no longer quantized when they also match a custom-layer rule.
- **Krea 2 (command-line tools):** LoHa / LoKr files are recognised, and `convert_lora.py` keeps the text-fusion layer names.
- **Run control** lists a sampling's images in order on Linux.
- **Trainable block-swap ring:** a backward pass that stopped before the first streamed block lost that block's update; no shipped preset could trigger it.

**⬆️ Pillow 13** (Gradio 6.32 allows it).
""",
    ),
    (
        "V39.4 — 26 November 2026 — ⚡ Skip-Checkpointing Presets, 🎛️ Run Control, 📈 LoRA Post-Hoc EMA",
        """
**⚡ New setting for every model: Skip Checkpointing on Last N Blocks — spare VRAM becomes faster training, and the presets use it.**

- With gradient checkpointing, every block recomputes its forward pass during the backward pass. The new setting (⚡ Memory & Speed, next to Gradient Checkpointing; LoRA and Fine-Tuning, every musubi model plus FLUX.1 and SDXL) lets the last N blocks keep their activations instead: more VRAM, fewer recomputations, **exactly the same gradients**. 0 (the default) checkpoints every block as before; the range is the model's block count (for example 0-60 for Qwen Image, 0-25 for FLUX.2 Klein 4B). It needs Gradient Checkpointing and cannot be combined with Block Swap; Start, Print Command and Save explain any conflict, and the VRAM panel shows the change.
- Each skipped block costs about 0.2-1.6 GB (HiDream-O1 0.18, Anima 0.44, MOSS-Image 0.7, FIBO 2.0 1.0, Qwen-Image 2.1 1.6) and saves about 0.6-0.9 % of the step time (RTX A6000). FLUX.2 Klein with Compile gains far more: all 25 blocks skipped trained 3x faster. Wan, MiniMax H3, Kandinsky 6 and FLUX.1 gain no measurable time on a 48 GB card, so their presets are unchanged.
- **Re-tuned presets:** every shipped preset that trains without block swap and had VRAM to spare now skips as many blocks as keep it at least 1.5 GB under its tier, where that made it at least 3 % faster. Measured on an RTX A6000 (the speeds from the quiet steps of runs on a busy shared server, so they are less exact than the presets' other numbers); the file names carry the new measured peak:
  - **Anima**: LoRA 24 / 32 GB with all 28 blocks (20.8 GB): 2.89 → 1.99 s/step; 16 / 12 GB 15 / 7 blocks; the INT8 LoRA presets for 10-32 GB 5-28 blocks (24 / 32 GB: 3.93 → 2.55 s/step); fine-tuning 10-32 GB 6-28 blocks (24 / 32 GB: 1.12 → 0.91 s/step).
  - **MOSS-Image** LoRA 32 GB 21 blocks (29.8 GB): 3.45 → 3.04 s/step, 24 GB 11 blocks; **MOSS-Image Edit** 32 GB 9 blocks (BF16) and 12 (INT8: 6.61 → 6.11 s/step), INT8 24 GB 6.
  - **FIBO 2.0** LoRA 32 GB 8 blocks (29.4 GB): 4.94 → 4.76 s/step; INT8 24 / 32 GB 8 / 16 blocks (5.01 → 4.59); **FIBO 2.0 Edit** INT8 32 GB 7 blocks (9.64 → 9.19).
  - **FLUX.3 Klein** 24 GB 15 blocks (22.5 GB): 3.07 → 2.76 s/step; **FLUX.3 Klein Edit** 24 / 32 GB 5 / 12 blocks (32 GB: 5.98 → 5.41).
  - **FLUX.2 Klein 4B** LoRA 16 GB 8 blocks (14.2 GB): 1.44 → 1.34 s/step, fine-tuning 24 GB 14 blocks (22 GB): 2.45 → 2.26; **Klein 9B** LoRA 32 GB 14 blocks (29.9 GB): 2.77 → 2.51.
  - **Krea 2** LoRA 32 GB 4 blocks (28.7 GB): 6.12 → 5.84 s/step.
  - **LTX 2.3** LoRA 24 / 32 GB 9 / 23 blocks (32 GB: 30.3 GB, 6.44 → 5.51 s/step); **LTX 2.5** INT8 LoRA 24 / 32 GB 10 / 25 blocks (32 GB: 30.2 GB, 6.73 → 5.27).
  - **Z-Image Base** LoRA 24 / 32 GB 11 / 24 blocks (32 GB: 30.2 GB, 2.63 → 2.17 s/step).
  - **Mage-Flow** LoRA 16 GB 5 of 12 blocks (14 GB): 1.62 → 1.47 s/step; **Mage-Flow Edit** 24 GB 7 blocks (21.6 GB): 2.47 → 2.17.
- 38 presets changed; those that had no room or gained less than 3 % stay exactly as they were (SDXL fine-tuning gained 2.6 %, Ideogram 4, Krea 2 Turbo, Qwen-Image 2.1 and others too little). If the app remembered one of the renamed presets, pick your GPU tier again: it loads the new file.

**🎛️ Run control in the live monitor: Save now, Sample now, Save state, Pause / Resume, Stop after saving.**

- While a training runs, the monitor shows buttons that act on it after its next step: 💾 **Save now** (the LoRA / model at the current step), 🖼️ **Sample now** (your sample prompts, at any time), 📦 **Save state** (to resume later), ⏸️ **Pause** (frees the GPU memory without ending the training) / ▶️ **Resume**, and ⏹️ **Stop after saving** (saves the model and the training state, then ends cleanly so you can resume). Works for the musubi trainers and FLUX.1 / SDXL LoRA (kohya sd-scripts 0.13.0's run control, ported); pause also works with H2D-only block swap.
- After a run, the monitor lists the training images with the highest loss: an image whose loss stays high often has a caption that does not fit it. The trainer also writes `<output>/<name>_run/` (status, events, a per-image loss log) for scripts and AI agents.
- Checked on real trainings: training is unchanged with run control on (the same losses), every command works in both musubi training loops and on FLUX.1 / SDXL, and a stopped run resumes where it stopped.

**📈 New tool: LoRA Post-Hoc EMA (Tools tab).**

- Averages the checkpoints of one training run into one LoRA: the saves near the end of a training differ from save to save, and their exponential moving average is often steadier than any single one. Pick the run's folder, choose how many of the last checkpoints to use and the average (Power EMA with σ_rel, or a fixed beta); the table shows each checkpoint's weight before anything is written. Runs on the CPU, no base model needed.
- Wan 2.2 high-noise expert files and Qwen-Image 2.1's ComfyUI copies of the same saves are averaged into matching files.

**🎎 Anima 2.9B preview** — the grown Anima checkpoint (40 blocks instead of 28) loads and trains: the trainer reads the block count from the file.

**🐛 Fixes**

- **Min / Max Timestep with the default "sigma" timestep sampling trained the mirrored range:** Min 875 / Max 1000 trained timesteps 1-125, and Logit Mean worked backwards. Fixed (the shipped presets were not affected: none sets a range in that mode).
- **Fine-tuning with skipped blocks** stopped in its first step on models whose loader splits a fused weight (Qwen-Image 2.1, Z-Image): every split weight is now its own tensor. Found and fixed before release; no values were ever wrong.

**🧪 Checked:** every model trained real steps with the new setting on the 8x RTX A6000 server (LoRA and fine-tuning); the full test suites pass (GUI 2327 passed, trainer 2132, kohya sd-scripts 261).
""",
    ),
    (
        "V39.3 — 23 November 2026 — 🧬 Model Merger for Every Model, Gradio 6.32",
        """
**🧬 New Model Merger (Tools tab): any number of base models and LoRAs, each with its own percentage, for every model the trainer supports.**

- **Base + LoRA → model:** bake one or more LoRA / DoRA / LoHa / LoKr files into a base model at any strength (100 % = as trained, negative removes a LoRA). DoRA strengths behave as in ComfyUI and SwarmUI, so the merged model equals the LoRA used there at that strength.
- **Base + base → model:** mix checkpoints by percentage (normalized to 100 %), or with raw weights for add-difference recipes (A 100 % + B 100 % + C −100 %). LoRAs in the same list are applied on top of the mix, top to bottom.
- **LoRA + LoRA → LoRA:** *Exact* stacks the ranks, so the merged LoRA equals the LoRAs applied one after another, DoRA files included (add the base model they were trained on: in LoRA mode it is only the reference). *SVD* re-decomposes every layer to a rank you choose.
- **Light on memory:** tensors stream one at a time with plain file reads (no memory maps), on the GPU or the CPU: merging a DoRA into the 26 GB Krea 2 model peaked at 2.5 GB of RAM (PyTorch included) and 4.5 GB of VRAM; untouched tensors are copied byte for byte, metadata is kept, and an interrupted merge never leaves a half-written file.
- **Every format the trainer uses:** BF16 / FP16 / FP32, scaled FP8 and INT8 ConvRot models (merged weights written back in the same format with the trainer's own quantizers, or as BF16 / FP16 / FP32 / FP8), sharded models, LTX single-file bundles and SDXL checkpoints with their text encoders; LoRAs from this trainer, kohya, ComfyUI, PEFT and Diffusers. Layers the trainers split or fuse (MOSS-Image and Z-Image q / k / v, Qwen-Image 2.1's MLP halves, SDXL's second text encoder, LTX's wrapper names) map to the right rows of the right tensor.
- **Checked before it starts:** different architectures or sizes, LoRA layers the base model lacks, control adapters, GGUF files, too little disk space or an output that is one of the inputs are refused with the reason; 🔍 Check shows what will happen without writing anything.
- Verified on the real model files with each trainer's own model loader and LoRA network as the reference: every merged layer matched the expected weights (within BF16 rounding), every untouched tensor stayed bit-identical.
- Replaces the old LoRA Merger (three LoRAs, only Qwen-Image / Hunyuan / Wan, LoRA + LoRA by adding factors key by key).

**⚡ Faster page loads over remote links:** Gradio compresses only files with an extension, so the app page (8.7 MB, the whole interface inlined) and its config (2.6 MB) went out uncompressed on every load. They are now sent Brotli-compressed: 0.32 MB and 0.18 MB, about 11 MB less per page load through RunPod / Massed Compute proxies or a share link.

**🛠️ Gradio 6.32.0:** the full GUI test suite and the browser checks pass on it.
""",
    ),
    (
        "V39.2 — 9 November 2026 — Krea 2 LoRA Presets Train at 9e-5",
        """
**🎯 The Krea 2 LoRA / DoRA presets now use learning rate 9e-5 (was 2e-4).**

- Chosen from a 200-epoch DoRA study on the 32 GB preset with a 28-photo person dataset, comparing eight learning rates from 6e-5 to 4e-4 at epochs 150, 175 and 200 (likeness, body, prompt following and over-training signs).
- All six Krea 2 LoRA tiers (8 to 32 GB) change; Krea 2 Turbo and Krea 2 Edit keep their 1e-4, and the fine-tuning presets are unchanged.
- Your own saved presets keep the learning rate you set. To use the new rate, apply a shipped Krea 2 preset again or type 9e-5 into Learning Rate.
- Training Krea 2 at 2048 px: keep Compile off. In the same study, torch.compile made a 2048 px DoRA diverge (loss up from step 30, NaN by step 607, black samples), while the same run without Compile trained normally; 1024 to 1536 px trained fine with Compile on.
""",
    ),
    (
        "V39.1 — 6 November 2026 — Preset Saving Keeps Your Edits",
        """
**💾 Your edited settings are saved again: leaving the preset selector no longer resets them.**

- Clicking into the **Preset** or **GPU VRAM** selector and then anywhere else (for example the preset name box, to save) reloaded the selected preset, so every setting you had changed (model paths, learning rate, …) went back to the preset's values and **💾 Save** stored those. The selectors now load only when you pick a different option.
- Picking the preset that is already shown still reloads it, so you can still reset your edits that way.
- If you saved a preset with V39.0 after editing, check it: it may hold the preset's values instead of your changes. Make the changes again and save.
""",
    ),
    (
        "V39.0 — 31 October 2026 — FIBO 2.0, Anima, MOSS-Image Edit, Krea 2 Turbo / Edit, Qwen-Image 2.1 Turbo, LTX 2.5 Pre-Trained, Faster INT8 with Compile, Automagic4",
        """
**🆕 Seven new model cards with measured GPU presets (FIBO 2.0, FIBO 2.0 Edit, Anima, MOSS-Image Edit, Krea 2 Turbo, Krea 2 Edit, Qwen-Image 2.1 Turbo), LTX 2.5 Pre-Trained as a base, ConvRot INT8 that compiles, Automagic4 and the latest libraries.**

- **🌸 FIBO 2.0 and FIBO 2.0 Edit (new models)** — DoRA / LoRA and full fine-tuning on Bria's FIBO 2.0 Dev (8.1B), for text-to-image or for editing with reference images (the way ai-toolkit trains it). The trained LoRA loads in ComfyUI on FIBO 2.0 Dev, Edit-Turbo and the INT8 ConvRot model. A ConvRot INT8 base option trains in 13.9 GB instead of 21.5 GB at 1024 px, its predictions within 1.5% of the BF16 model's. Training samples follow ComfyUI's FIBO 2.0 workflow. Downloader entry `fibo2` (about 25.7 GB; the Qwen3-VL 4B text encoder and the FLUX.2 VAE it shares with FLUX.3 Klein, Krea 2 and MOSS-Image are linked, not downloaded twice).
- **🎎 Anima (new model)** — DoRA / LoRA and full fine-tuning on CircleStone Labs' Anima-Base, the 2B anime and illustration model built on NVIDIA Cosmos-Predict2 (Qwen3-0.6B text encoder, Qwen-Image VAE). The LoRA loads in ComfyUI on Anima-Base, Anima-Aesthetic and Anima-Turbo; a ConvRot INT8 base option is there for small GPUs. Training samples follow ComfyUI's default Anima workflow. Downloader entry `anima` (about 5.6 GB, not gated) and the optional INT8 model.
- **🪞 MOSS-Image Edit (new model card)** — editing LoRAs on MOSS-Image Base with reference images (each target's references in `control_images`). Use the LoRA in ComfyUI with **Text Encode MOSS-Image Edit**, edit_format **ai-toolkit**, with the same reference images.
- **✏️ Krea 2 Edit, ⚡ Krea 2 Turbo and ⚡ Qwen-Image 2.1 Turbo** — Turbo LoRA / DoRA training on the 8-step Turbo models with ostris' training adapters (as ai-toolkit trains them); the adapter is used only while training, so samples and the LoRA show Turbo at 8 steps without CFG. Krea 2 Edit trains image-editing LoRAs with reference images, fed exactly as ComfyUI's Krea 2 edit workflow does. Downloader entries `krea2_turbo` (our mirror of the gated Krea 2 Turbo, byte-identical) and `qwen_image_21_turbo`.
- **📊 Measured GPU presets for the new models** (RTX A6000; every preset keeps at least 1.5 GB of its tier free):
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
"""
    ),
    (
        "V38.0 — 25 October 2026 — LTX 2.5 Training, LTX Audio and Audio + Video Fixes, Latest Libraries",
        """
**🎬 LTX 2.5 DoRA / LoRA and full fine-tuning with best-quality BF16 presets, LTX audio training that really trains audio, and the latest libraries checked on every model.**

- **🎬 LTX 2.5 training** (🎬 Video Models and 🔊 Audio Models): DoRA / LoRA and full fine-tuning on Lightricks' LTX-2.5 22B dev transformer, for video, audio + video and audio. The model comes as four files (downloader entry 39, about 65.5 GB): the BF16 dev transformer, the Gemma 4 12B text encoder with the LTX projections, the diffusion video VAE and the audio VAE with its vocoder.
- **Best-quality presets**: DoRA rank 128 on the BF16 transformer (the frozen base is not quantized), 768x512, 33 frames, AdaFactor LR 9e-5 (chosen from 200-epoch test runs at 5e-5, 1e-4, 2e-4 and 4e-4), 200 epochs. Measured GPU presets for 8 to 32 GB (32 GB without block swap, 8 GB at rank 64), INT8 presets that train faster where blocks are swapped (pre-selected on 8-12 GB, one rung below BF16 from 16 GB up), and full fine-tuning presets for 10 to 32 GB; the 8-12 GB presets were also run with training samples at those cards' memory limits.
- **Training samples** use the dev model's full schedule (30 steps, CFG with STG) and decode with the diffusion video VAE; the sample prompts are encoded together with your captions, so training never loads the 24.5 GB text encoder (with it, the BF16 presets' samples peaked at 61 GB of RAM).
- **Low-VRAM Text Caching for LTX 2.5** streams the text encoder through the GPU one layer at a time: about 5.7 GB instead of 31.3 GB of VRAM (Audio + Video about 6.5 instead of 32.0, as Windows reports it), with identical caption embeddings.
- **Works in ComfyUI and SwarmUI**: the trained DoRA file loads on LTX 2.5 (checked with ComfyUI's own LoRA loader: all 1152 keys as 384 DoRA patches).
- **Wrong text encoder refused**: Lightricks replaced the Gemma 4 text encoder file on 17 August 2026; copies downloaded before then do not match the LTX 2.5 transformer, and the trainer says what to download.
- **Model downloader and presets on every PC**: the downloader saves each bundle in the `Training_Models_*` folders next to itself (the install folder), wherever it is started from (before, the folder the console was in), and says where at the top of the menu; every shipped preset names its model files relative to the install folder (`Training_Models_*/...`) instead of the path of the PC it was measured on, so a preset applied before downloading finds the files after ⬇️ Download, and Start uses them.
- **🔊 LTX Audio and Audio + Video fixed (LTX 2.3 too)**: the training mode never reached the trainer, so Audio + Video runs trained video only, and Audio runs stopped while caching their audio. Both work now; Skip ComfyUI export and Keep only ComfyUI file also work for LTX.
- **Libraries**: transformers 5.20.2, diffusers 0.42.0, huggingface_hub 2.3, FastAPI 0.162 / Starlette 1.9, PyAV 19.0.2, setuptools 84.2.1; hf_transfer removed. Every model was checked with 8 real training steps on the old and the new libraries (31 checks): the base-model samples are identical bit for bit and the losses agree within 2%; SDXL trained with the same seed gives the same checkpoint bit for bit. Ideogram 4 text caching fixed for transformers 5.20.
"""
    ),
    (
        "V37.0 — 24 October 2026 — FLUX.3 Klein Training, DoRA for Every Model, Best Checkpoint Finder, Automagic EXPERIMENT, Smarter Dataset Check",
        """
**🧬 DoRA training for every model with a one-click LoRA / DoRA switch, DoRA files that load directly in ComfyUI and SwarmUI, a 🏆 Best Checkpoint Finder that picks the checkpoint for you, the AutomagicEXPERIMENT optimizer on every pipeline, and a dataset check that no longer skips folders.**

- **💫 FLUX.3 Klein training** (🖼️ Image Models): LoRA / DoRA on Black Forest Labs' undistilled FLUX.3 Klein Base (5.4B, Qwen3-VL 4B text encoder, FLUX.2 VAE), for text-to-image or for editing with reference images (each reference keeps its own framing at the training pixel count instead of being cropped to the target's shape, as ai-toolkit now does; batch size 1). The trained file loads in ComfyUI (v0.41.0 or newer) and SwarmUI on the Base, the 16-step distilled and the INT8 ConvRot models (checked with ComfyUI's own LoRA loader). Training samples use BFL's reference sampler settings (50 steps, CFG 3.5, shift 6.93). Measured GPU presets for 6 to 32 GB: rank 128 at 1024 px down to 10 GB (8.2 GB peak), 768 px on 8 GB and 512 px with an FP8 base on 6 GB (4.3 GB); for editing, which needs more, the tips name the preset to use on each GPU size (measured with one reference per image). Downloader entry 29 fetches the Base model (no Hugging Face login needed), the VAE and the text encoder.
- **🌌 MOSS-Image training** (🖼️ Image Models): LoRA / DoRA on OpenMOSS MOSS-Image (5B, Qwen3.5-9B text encoder, FLUX.2 VAE), Base or SFT. The trained file loads in ComfyUI (v0.42.0 or newer) and SwarmUI on Base and SFT, BF16 and INT8 ConvRot (checked with ComfyUI's own LoRA loader). Training reads the INT8 ConvRot Qwen3.5 text encoder SwarmUI already uses; training timesteps use shift 3 (about the pre-training distribution, kohya's recommendation; on two training seeds the prompts stayed clean one checkpoint longer than at the vendor's shift 5), and samples use the vendor's sampler (shift 5, 50 steps, CFG 3, its negative branch skipping block 22). Downloader entries 30 (Base) and 31 (SFT). GPU presets for 6 to 32 GB GPUs (DoRA rank 128 at 1024 px from 8 GB; 768 px rank 32 at 6 GB), measured on an RTX 5090: no block swap from 16 GB, 1.65 s/step.
- **🏆 Best Checkpoint Finder** (image and video models, off by default): turn it on, keep or edit the test prompts (preset from the `Grid_Find_Best_Checkpoint` tutorial prompts) and set your subject (read from your `10_ohwx man` folder with one click). The run renders the prompts with the base model and at every checkpoint save with the same seeds; when training ends, local models score every checkpoint for likeness to your training photos (face recognition, or image similarity without faces) and how far the faces moved away from the base model's own person, prompt following and over-training signs (the subject drawn as close as in the training photos whatever the prompt asks, copies of training photos, colour or sharpness drift), each compared with the base model's sample of the same prompt and seed, and the finder names the checkpoint with the most likeness before over-training starts (a sign that comes and goes at the later saves is shown but not counted; video runs are told from which checkpoint the training clip's surroundings start to replace the prompts' scenes; calibrated on 117 research runs (seed replicates included) of 19 image and video models judged by eye, FLUX.1 and SDXL (kohya), LTX 2.3, Wan 2.1, MiniMax H3 and Kandinsky 6 included) with its reasons, a trend chart with the over-training onset marked, a score table, a base / best / last gallery and a full HTML report; a run whose likeness never rose above the base model is called undertrained. 🔍 Analyze scores any finished run that saved samples. The scoring models (about 4.7 GB) download on first use to `Training_Models_Checkpoint_Finder`; edit models are skipped (their samples need control images).
- **DoRA (Weight-Decomposed LoRA) for every model**: Qwen-Image, Qwen-Image 2.1, FLUX.2 Dev / Klein, Z-Image, Krea 2, Ideogram 4, ERNIE-Image, Mage-Flow, HiDream-O1, Wan 2.1 / 2.2, LTX 2.3, MiniMax H3, Kandinsky 6 and FLUX.1 / SDXL (kohya). **Adapter Type** (LoRA / DoRA) is the first setting of the 🎯 LoRA Network section and defaults to DoRA. DoRA learns a magnitude for every input channel next to the LoRA matrices, which usually follows the trained subject more faithfully at the same rank. Every shipped LoRA preset now trains DoRA. Wan 2.2 runs that train the high- and low-noise experts together keep one DoRA magnitude per expert and save two files: `<name>.safetensors` for the low-noise model and `<name>_high_noise.safetensors` for the high-noise model. Switch back to LoRA at any time: the choice is stored in Network Arguments as `use_dora=True`, so presets stay readable by the classic tabs and the command line. Measured on every model's 32 GB preset (RTX 5090): DoRA takes about 10% more time per step than LoRA (median of 18 models; 3-19% on most, 29-43% on the small fast Mage-Flow, HiDream-O1 and LTX 2.3 presets) and the same VRAM within about half a GB.
- **Works directly in ComfyUI and SwarmUI**: the file stores `<layer>.dora_scale` in the input-axis layout ComfyUI (and Forge / A1111) apply exactly; every model ComfyUI supports was checked with ComfyUI's own LoRA loader (Kandinsky 6 has no ComfyUI support yet); FLUX.2, Qwen-Image, Krea 2, Ideogram 4, ERNIE-Image, Mage-Flow, Wan, LTX 2.3, MiniMax H3 and FLUX.1 load in stock ComfyUI. LTX 2.3 still writes its `.comfy.safetensors`, now with DoRA. Z-Image, Qwen-Image 2.1 and HiDream-O1 need the updated **SECoursesAudioTools** nodes, which make ComfyUI load layer names it used to skip, for LoRA files too: Qwen-Image 2.1's MLP layers, Z-Image's q / k / v (no conversion needed anymore) and every HiDream-O1 layer.
- **Lean DoRA implementation**: no merged weight is ever built; BF16, FP8, FP8-scaled and ConvRot INT8 base models, block swap, gradient checkpointing and torch.compile all work, and layers that share one input keep it once, as with LoRA.
- **AutomagicEXPERIMENT optimizer** (from ai-toolkit) next to Automagic v1-v3 on every training pipeline, including FLUX.1 / SDXL: Automagic v3's learning-rate controller with a full per-element second moment stored as ConvRot INT8 (about 2 bytes of optimizer state per trained value). Fused or non-fused mode is chosen automatically like Automagic v3.
- **🔍 Check dataset**: a training folder that contains other folders (old caches, control images, extracted audio) is no longer reported as skipped: only the files directly inside it are trained and the inner folders are listed. A **🔁 Repeats & steps** panel explains each folder's repeat count and computes samples per epoch, steps per epoch and total steps. **🧹 Clean old caches** deletes cache folders left by other resolutions or models after a confirmation, never images or captions.
- **Arguments typed any way**: Optimizer, LR Scheduler and Network Arguments accept spaces, commas, new lines, quotes and `key = value`; `betas=0.9 0.999`, `true` / `false` / `none` and decimal commas reach the trainer as intended.
- **Presets and model files**: a fresh install lists the shipped presets; loading a preset fills its model paths from the `Training_Models_*` folders next to the app on Windows and Linux (relative paths included); the last preset loads at start; older presets are recognized correctly. FLUX.1 Dev and SDXL (kohya) download their models from the Model Files section like every other model, and the file list turns ✅ when a download finishes.
- **Hardware & Launch**: GPU IDs accept `0 1`, `0;1` or `[0, 1]`; extra accelerate arguments keep their quotes.
- **2 px larger fonts** everywhere (14 px base) for readability.
- **Libraries**: transformers 5.19, diffusers 0.41, newer accelerate / safetensors / huggingface_hub / PyAV; unused packages removed.
- **Training samples**: Krea 2 and Qwen-Image 2.1 samples generated during training now use CFG like the official samplers (they were generated without it, so RAW Krea 2 samples looked much worse than the trained LoRA), samples show the trained weights without LoRA dropout (network / rank / module dropout made them random), a step that ends an epoch is sampled once, and the Krea 2 Turbo sampling and Ideogram 4 unconditional-DiT sampling options work in LoRA training (they were ignored). The musubi generation scripts (Qwen-Image, Qwen-Image 2.1, FLUX.2, Z-Image, ERNIE, Krea 2, Wan) load DoRA files with their magnitudes.
- **Linux (Massed Compute, RunPod)**: paths typed or pasted from Windows (backslashes, a trailing separator, `..\\Training_Outputs`, `file:///` URLs) are normalized, and cached latents are read in the same order as on Windows, so the same seed trains the same batches. The full test suites pass on Ubuntu.
- **Preset learning rates from the 🏆 finder research** (every save of every research run judged by eye: a 13-photo person, and a corgi and a toy for the image models): Krea 2 2e-4, Qwen-Image 1.2e-4 for 200 epochs and 3e-4 for 100 or 50, Qwen-Image 2.1 6e-5, Z-Image Turbo 5e-5, Z-Image Base 3e-5, FLUX.2 Dev 3e-5, FLUX.2 Klein 9B / 4B 6e-5, FLUX.3 Klein 1.2e-4, MOSS-Image 6e-5, Ideogram 4 1e-4, ERNIE-Image 9e-5, Mage-Flow 1e-4, HiDream-O1 1e-4, Wan 2.1 and 2.2 6e-5, LTX 2.3 2e-4, MiniMax H3 1e-4 (the Edit cards use their model's rate). Every LoRA preset is DoRA; all tiers changed, VRAM is unchanged. A higher rate reaches the subject in fewer epochs, so let the 🏆 finder pick the save.
- **Model downloader**: no model needs a Hugging Face login any more (FLUX.3 Klein Base now comes from a byte-identical copy), and entries 33-38 download the other Wan 2.1 tasks: text-to-video 1.3B, image-to-video 14B 480p / 720p, first-last-frame 14B and Fun-Control 1.3B / 14B.
- **MiniMax H3 trains faster**: its rotary position step ran as millions of tiny matrix products; it is now plain arithmetic with identical results (kohya-ss musubi-tuner #1156, done in place here to keep the VRAM). Re-measured presets on a shared RTX A6000 server: 10 GB 110 → 92 s/step, 12 GB 98 → 83, 16 GB 51 → 40, 24 GB 39 → 24, 32 GB 53 → 34 (1.2-1.6x), all within their VRAM budgets. Ref2VA training with video references works again with the new transformers (#1157).
- **Qwen-Image 2.1 LoRAs in ComfyUI and SwarmUI**: Comfy-Org's Qwen-Image 2.1 checkpoints fuse each block's MLP layers, and ComfyUI applies a LoRA's two MLP halves only with Diffusers keys, so it ran the trainer's own file without 2 of the 7 trained layers per block (reported upstream as kohya-ss/musubi-tuner #1163). Every checkpoint now also gets a <name>.comfy.safetensors copy that ComfyUI applies completely (checked with ComfyUI's own loader, DoRA included); older LoRAs convert in 🧰 Tools with the new Qwen-Image 2.1 -> ComfyUI / SwarmUI profile.
- **🌌 MOSS-Image text encoder**: captions are encoded 8 at a time in one padded pass (Qwen3.5's layers only look back, so each caption's result is unchanged: against a full-precision reference it is as accurate as one caption at a time). With the text encoder streamed through the GPU, 8 captions took 8 s instead of 63 s; with it on the GPU, 0.4 s instead of 1.3 s. The presets cache 8 captions per batch, and training samples encode their prompts the same way. Model Files also offers the unquantized BF16 Qwen3.5-9B (a 19 GB download): it loaded in 5 s instead of 49 s, and its caption embeddings differ from the INT8 ConvRot file's by about 3%, so cache with the file you generate with. Training in FP16 now warns: MOSS-Image's residual stream comes close to FP16's limit (about 62,000 of 65,504).
- **🌌 MOSS-Image full fine-tuning**: Training Type Fine-Tuning trains every MOSS-Image DiT weight in BF16 with fused-backward AdaFactor (block swap through the trainable block-swap ring, Triton AdaFactor, resume with the optimizer, scheduler and next batch). The fine-tuned DiT is saved in the released file layout, so it loads as the DiT here, in ComfyUI and in SwarmUI. GPU presets for 6 to 32 GB at 1024 px (measured on an RTX A6000 with Triton Adafactor, now on by default for MOSS-Image: it needs 1.4 GB less than the standard update and steps 2.67 instead of 3.5 s; on Kandinsky 6's video presets it gains about 1% and stays off): 13.6 GB without block swap from 16 GB (2.64 s/step), 10.4, 8.3 and 6.4 GB with 14, 24 and 33 blocks through the ring on 12, 10 and 8 GB, 4.2 GB on 6 GB with activation offload. Measuring them found two bugs that stopped fine-tuning: it ran the LoRA training loop, and with the ring a recomputed block could start before its weights arrived ("Expected all tensors to be on the same device"). Both are fixed.
- **🎥 Kandinsky 6 multi-reference (R2AV) training**: Task r2av trains video with audio from a prompt plus up to 8 reference images that the caption names @Image 1, @Image 2 ...; references are cached with the clip (letterbox grey, maximum count), Reference Drop keeps a reference-free branch for Reference Guidance in samples. A released checkpoint first gets its reference slots from a Fine-Tuning run; LoRA r2av on a DiT without them is refused before caching.
- **🌌 MOSS-Image colour / depth control adapters**: with Use Control Images on, a MOSS-Image LoRA run trains an adapter for ComfyUI's MOSS-Image Color/Depth Control node (ComfyUI v0.42.2 or newer) instead of a subject LoRA, so generations follow a colour-region map (one flat colour per region) and a depth map (near = white), together or alone. Missing maps are made before caching (Mask2Former regions, Depth Anything V2 depth; the two models download on first use), the published adapter's recipe is the default (control columns at 10x the learning rate, 35 / 35 / 20 / 10 % map dropout, 10% empty captions, the text refiner trained too), and every checkpoint is the file ComfyUI loads: on a test run it held exactly the published adapter's keys and shapes, with the DoRA scales beside them. Training samples take the maps with --ci.
- **✏️ FLUX.3 Klein Edit**: editing LoRAs for FLUX.3 Klein have their own model card with GPU presets measured on an editing dataset (one reference image per target): 16.9 GB without block swap on 24 and 32 GB GPUs, 14.3 GB on 16 GB, 10.3 GB on 12 GB, 768 px on 10 GB and 512 px on 8 GB. The FLUX.3 Klein card is now text-to-image only; its presets are measured without references, which need more VRAM. A saved FLUX.3 preset with control images on opens in the Edit card.
- **Block swap copies with less CPU**: the host staging copy of H2D-only block swap is one memmove per tensor (kohya-ss sd-scripts 3a082f5): on the MOSS-Image 12 GB preset 5.19 instead of 5.23 s/step with about 3% less CPU time, the same VRAM.
- **Preset speeds restated**: the s/step in each GPU preset's description and folder README is now the steady training speed from its measurement log. The old figures came from the progress bar's closing line: fine-tuning presets averaged saving the model into 3 measured steps and read up to 3x slower than they train (HiDream-O1 32 GB 3.43 → 1.04 s/step), LoRA presets counted one step too many and read up to a third too fast (MOSS-Image 32 GB 1.65 → 2.02 s/step).
- **FLUX.1 LoRA presets train 41-81% faster per step**: the 12, 16 and 24 GB presets that swap blocks now stream them H2D-only (a LoRA leaves FLUX frozen, so the swapped blocks are never copied back), with 3-4 more blocks swapped at the same VRAM (measured on an RTX A6000; the gain depends on the PC): 24 GB Quality 1 13 → 16 blocks, +41%; 16 GB 20-27 → 24-30 blocks, +57-72%; 12 GB 27-32 → 31-35 blocks, +65-81%. The 12 GB Quality 1 preset is now named 11.04 GB (+0.21 GB). The 10 GB and smaller presets already swap 33-35 of the 35 blocks and keep the classic swap.
- **🎬 LTX 2.3 LoRA presets train 1.9-2.4x faster per step**: the 10, 12 and 16 GB presets now stream their swapped blocks H2D-only (a LoRA leaves LTX frozen, so the swapped blocks are never copied back), at the same block count and the same VRAM (measured on an RTX A6000; the gain depends on the PC): 10 GB 32.1 → 13.5 s/step, 12 GB 25.0 → 11.6, 16 GB 15.8 → 8.4. H2D-only block swap now works with Sample With Offloading, so training samples keep the low VRAM and draw about 6x faster (12 GB preset: 12.5 instead of 80 s per sampling step, about 6 instead of 40 minutes per sample). The 8 GB preset uses activation CPU offload, which H2D-only cannot be combined with, and keeps the classic swap.
- **🎬 LTX 2.3 training samples no longer run out of memory on 10 and 12 GB GPUs**: training loaded Gemma's embedding table, text projection and connectors onto the GPU together to encode the sample prompts (11.7 GB allocated on the 12 GB LoRA preset), so the 10 and 12 GB LoRA presets stopped at their first sample on their own cards (an RTX A6000 capped to 9.5 / 11.5 GB). With Low-VRAM Text Caching on, training now encodes its sample prompts the same way, one module on the GPU at a time: both presets drew their samples at their training peak (7.3 and 9.3 GB), and the 12 GB preset's sample came out identical.
- **🎬 LTX 2.3 training samples 7x faster on 8 GB GPUs**: the 8 GB LoRA preset's activation CPU offload sent every block's weights back to the CPU after each use, during samples too, and its block swap copied every finished block back as well. Samples now leave the weights where they are and stream the swapped blocks to the GPU only; training gets its own setup back afterwards. On an RTX A6000 capped to 7.5 GB a 30-step sample took 8.5 instead of 56-64 minutes, at the same VRAM peak, with the same training steps and a sample that looks the same.
- **🎥 Kandinsky 6 full fine-tuning**: Training Type Fine-Tuning trains the whole Lite or Pro DiT in BF16 with fused-backward AdaFactor (`kandinsky6_train.py` from AkaneTendo25's Kandinsky 6 branch). Options: a trainable block-swap ring (swapped blocks stream through reusable GPU buffers from pinned CPU copies), Triton AdaFactor, and frozen blocks. Resume restores the optimizer, the scheduler, the random state and the next batch. GPU presets from 6 to 32 GB (measured on an RTX A6000): 864x480 at 121 frames in 24 GB without block swap, 22.2 GB with 10 swapped blocks and 14.3 GB with 25 swapped blocks and activation offload; 640x352 on 12 and 10 GB; 512x288 on 8 and 6 GB.
- **FLUX.1 / SDXL train on the whole caption**: sd-scripts used only a caption file's first line, so a caption the captioner appended on a new line, or one written in several paragraphs, trained on its first line only (every other model reads the whole file). FLUX.1 and SDXL now use the whole file with its line breaks (kohya-ss sd-scripts `enable_multiline_caption`, ported); a dataset TOML sets `enable_multiline_caption` per subset, and there lines starting with `---===---` split a file into captions picked at random each step.
- **🌌 MOSS-Image training as in the reference trainers**: the DiT is now told the noise level it sees (t = 1000 × σ; the shared samplers' HunyuanVideo offset told it σ + 0.001), and full fine-tuning computes its target in FP32 (BF16 rounded the latents), as kohya's sd-scripts and sdbds's MOSS-Image trainers do.
- **🌌 MOSS-Image ConvRot INT8 base (LoRA)**: LoRA training can keep the DiT's 252 block projections in ConvRot INT8 (kohya-ss sd-scripts' MOSS-Image port, which takes it from musubi-tuner): turn on ConvRot INT8 Base to quantize the BF16 file while loading, or choose Comfy-Org's INT8 ConvRot DiT file, which now trains as it is (it holds exactly the INT8 weights the BF16 file quantizes to). On an RTX A6000 the INT8 DiT holds 5.1 GB of the GPU instead of 9.5 GB, and on cached training images its predictions were 1.5-4.1% from the BF16 DiT's, against 2.9-7.3% for FP8 Scaled at the same memory. The fused INT8 kernels need Triton. Full fine-tuning keeps the BF16 DiT. New INT8 GPU presets for 6-12 GB GPUs sit beside the BF16 ones (`_INT8`), and on 8-12 GB GPUs they are the presets the trainer pre-selects (BF16 follows one notch lower; on 6 GB BF16 stays first): 12 GB trains without block swap (9.9 GB), 10 and 8 GB stream 17 and 36 blocks H2D-only (8.4 and 6.3 GB), 6 GB trains 768 px at rank 32 with 29 blocks (4.3 GB). Measured back to back on one RTX A6000: 12 GB 3.64-3.73 s/step against 4.43 for the BF16 preset, 8 GB 4.16 against 6.37; without block swap INT8 and BF16 step alike. A corgi LoRA trained with INT8 for 400 epochs matched its BF16 twin from the same seeds save for save, with the same best epoch.
- **Fixes from upstream and the new-model work**: FLUX.2 / Klein and FLUX.3 training samples with a large reference photo (a 12 MP phone picture) stopped with an EinopsError; references are now capped by pixel count as in BFL's reference code, keeping their aspect ratio. Block swap waits for pending transfers before re-placing blocks around training samples (#1160). MOSS-Image text caching unpacks its INT8 text encoder in chunks (10.4 GB of VRAM before, 0.8 GB now; it mattered on CPUs without fast BF16, where the 6 GB preset streams the encoder through the GPU).
- **ComfyUI's Bypass LoRA loader**: load FLUX.3 Klein, MOSS-Image and Qwen-Image 2.1 LoRAs with Load LoRA or LoRA Loader Model Only. Load LoRA (Bypass) currently drops the adapters on fused layers (q / k / v; Qwen-Image 2.1's MLP halves) and ignores DoRA (ComfyUI pull request 17247, open); the normal loaders and SwarmUI apply them. The model tips say so.
- **Security update**: the installer now brings certifi to 2026.10.19, which removes a root certificate whose intermediates had leaked keys (GHSA-6q48-6c7w-9gw2, rated critical: traffic such as model downloads could be intercepted), and updates uv, which ships its own copy of the certificates. fastapi stays below 0.147: its releases since 19 October change request parsing and have not been tested with Gradio 6.30.
- **Text caching on CPUs without fast BF16**: the low-VRAM presets encode the captions on the CPU, and their training samples encode the prompts there. On a CPU without native BF16 (AVX2 only, such as an older Xeon), BF16 can be far slower than FP32: on a Broadwell Xeon one caption took 27 s instead of 10 s with Z-Image, and 17 minutes instead of 22 s with MOSS-Image. The text encoder now runs in FP32 there automatically when the RAM holds it, and the caches stay BF16, matching those made on the GPU. On that Xeon, Z-Image, Krea 2, FLUX.2 Klein 4B and Wan took 8-12.5 s per short caption and 12-25 s per long sample prompt. CPUs with fast BF16 (such as a Ryzen 9 9950X) keep BF16.
- **Fixes**: LTX 2.3 training on Windows stopped at text caching whenever the captions were not cached yet ("Attempted to access the data pointer on an invalid python storage"; a 46 GB model file could not be mapped while the Gemma text encoder was): the connectors are now read without mapping the file; the Wan 2.1 LoRA presets stored One Frame and Num Frames swapped (`one_frame = 81`, `num_frames = false`); the app's loader swapped them back, but any other reader of the files turned on one-frame sampling and stopped at the first sample (`KeyError: 'one_frame'`): the files are fixed; the FLUX.1 FP8 Scaled presets for 6, 8, 10, 12 and 16 GB GPUs put the whole FP8 model on the GPU while loading, before block swap moved it out: the 6 GB preset peaked at 10.7 GB (Windows spilled into system RAM, Linux ran out of memory); it now loads in its 4.7 GB (sd-scripts `load_flow_model`); every FLUX.1 preset was re-measured with DoRA and records its peak, and the 24 GB FP8 Quality 2 preset is now named 21.03 GB; Wan image-to-video training on a dataset cached for text-to-video stopped at the first step (`KeyError: 'latents_image'`): the cache is now re-encoded with the first-frame latents; LTX 2.3 training with sample generation stopped at the first sample ("Attempted to access the data pointer on an invalid python storage") because the sampler opened the model file a second time; FLUX.1 LoRA with `split_qkv=True` stopped at network creation in sd-scripts; the LoRA Merger refuses to add DoRA files key by key (it would multiply the base weights) and points to merging into the model; settings that only apply to some modes or values (sigmoid scale, mode scale, base weights, data-loader workers) appear only where they take effect; the kohya learning-rate fields (Text Encoder, Transformer / U-Net, T5-XXL) stepped by 1, so their arrows jumped from 0.00005 to 1, and Qwen-Image Edit's control resolution stepped by 64 past its 1328 default (now 16, the model's bucket step); the 🏆 finder's 🔍 Analyze reused each sample's earlier scores while the sample file was unchanged, so a run analyzed again with another training folder or subject kept its old likeness: cached scores now belong to the training files, subject and prompt they were computed against (the first analysis after this update scores every sample again).
""",
    ),
    (
        "V36.0 — 12 October 2026 — New Unified Interface, SDXL / FLUX.1 Training, Dataset Check, VRAM Panel",
        """
**🧭 One workspace per category instead of one tab per trainer: pick the base model, choose LoRA or Fine-Tuning, and the measured preset for your GPU loads. The classic per-model tabs are still available with `python gui.py --classic`.**

- **Five tabs**: 🖼️ Image Models, 🎬 Video Models, 🔊 Audio Models, 🧰 Tools, 📜 Version History. Each model tab shows the base models as cards, the training types the model supports, the GPU preset picker (auto-detected tier), model tips and every setting in collapsible sections (advanced settings hidden until asked for, a settings search, expand / collapse all).
- **Presets moved into `Training_Presets`**: every `<Model>_Training_Configs` folder now lives in `Training_Presets` next to the app folder (older installs that keep them in the install root are still found). Your own presets are saved by name into `user_presets/<model>` or to any full path, the last preset per model and training type reloads at start, and a preset made for another model, training type or category is detected before it is applied.
- **SDXL and FLUX.1 Dev training** through kohya sd-scripts (the premium fork with transformers 5 support, installed into `sd-scripts`): the proven DreamBooth / LoRA presets for every GPU tier, converted from the kohya_ss configs, with the same effective sd-scripts arguments. kohya_ss JSON configs and runtime TOMLs load directly.
- **Live Training Monitor** under Start: stages (caching, training, merging), step progress, epoch, loss chart, learning rate, speed, ETA, VRAM of the training GPU and the last 100 log lines; it recovers after a page reload and a stopped run never leaves its question behind. Model downloads show their log in the Model Files section.
- **🔍 Check dataset**: statistics, every problem with example files (missing or unreadable captions, unpaired or misnamed reference images, unreadable media, wrong folder names) and sample previews of what the selected model trains on: edit pairs side by side, a video's first frame, an audio waveform. Works for dataset folders, musubi dataset TOMLs and kohya folder / TOML datasets.
- **⚡ VRAM panel**: changing resolution, frames, frame rate, batch size, control images, quantization, block swap, checkpointing, optimizer or low-VRAM text caching shows what it does to VRAM, compared with the preset's measured peak and your GPU, before Start.
- **Settings reach the trainer exactly**: every value is written in the type the trainer reads (the runtime TOML skips argparse conversion), paths pasted with quotes or either slash are cleaned, `1e-4`, `0,0001` and `10,000` are understood, and Start / Print Command list every unusable setting by name before anything runs.
- **Settings that change together**, as in the classic tabs: HiDream-O1 dev selects its own checkpoint and noise schedule, Mage-Flow Edit its edit checkpoint, Wan FP8 Scaled follows FP8 Base, Klein sample defaults follow the model version, frame counts round to the model's grid.
- **Every dataset a model supports**: video models train images, videos or both (also from one folder); LTX 2.3 Audio trains on audio clips and the sound of your videos (extracted automatically).
- **Fixes**: the Model Quantizer's timer runs only during a conversion; the Wan tab refuses more swapped blocks than the model allows before caching; tips quote the measured presets (block-swap limits, VRAM, resolutions).
""",
    ),
    (
        "V35.0 — 11 October 2026 — 5 New Models, Measured GPU-Tier Presets for Every Model, LTX 2.3 Full Fine-Tuning",
        """
**🚀 Five new model families, a measured 6-32 GB preset library for every model, LTX 2.3 full fine-tuning, and a faster, reorganized interface.**

- **New models, each with its own tab** (Image Models / Video & Audio Models groups):
  - **Qwen-Image 2.1** (Sept 2026) — LoRA and Full Fine-Tuning, editing LoRAs with ordered control images, RGBA VAE, Qwen3-VL 8B text encoder.
  - **ERNIE-Image** (Baidu, 8B DiT, Ministral 3 text encoder, FLUX.2 VAE) — LoRA.
  - **Mage-Flow** and **Mage-Flow-Edit** (Microsoft, 4B) — LoRA, native-resolution text-to-image and instruction editing with 1-3 reference images.
  - **HiDream-O1** (pixel-space Qwen3-VL model, one checkpoint, no VAE/text encoder) — LoRA and Full Fine-Tuning, t2i and i2i.
  - **Kandinsky 6 Lite** — video + audio LoRA (text-to-audio-video and first-frame conditioned).
- **Measured GPU-tier presets for every model** — 6, 8, 10, 12, 16, 24 and 32 GB tiers for the new models and for FLUX.2 Dev, FLUX.2 Klein 9B / 4B, Z-Image Base / Turbo, Krea 2, Ideogram 4, Wan 2.1, LTX 2.3 and MiniMax H3, LoRA **and** Full Fine-Tuning wherever the backend supports it (a tier ships only when a configuration really fits it; each folder's README lists the tiers that cannot). Every preset was trained on a real GPU with VRAM sampled every 100 ms; **training and caching both keep at least 1.5 GB of the tier free** (a 32 GB preset peaks at 30.5 GB or less). File names carry the tier and the measured peak (`24_GB_GPUs_21.3_GB_Quality_1.toml`), each preset starts with a description line, and every model folder has a README table with peaks and speeds. Presets now live in one folder per model (`Qwen_Image_2.1_Training_Configs/LoRA_Training`, `FLUX_2_Training_Configs/Fine_Tuning_Training`, ...), like `Wan22_Training_Configs`.
- **⚡ GPU preset picker on every trainer tab**: filter by model family, training type and GPU VRAM (auto-detected), the best preset for your GPU is pre-selected, and Apply loads it exactly like the Load button. Shipped presets are read-only, so Save can never overwrite them. One compact row (GPU VRAM · preset · Apply); the model and training-type filters only appear when there is a choice, and the hand-made Qwen Image presets (`Tier1_15150_MB...`) are pre-selected by their measured VRAM. Switching the tab's Training Mode (LoRA / Full Fine-Tuning) switches the picker to the matching presets.
- **LTX 2.3 Full Fine-Tuning**: new Training Mode in the LTX tab (dense BF16, fused-backward Adafactor, trainable block-swap ring) and an automatic post-training merge into an inference-ready single-file LTX bundle.
- **Live training monitor** under Start Training on every tab: current phase (caching latents, caching text, training, merging), elapsed time and live VRAM per GPU with the peak seen.
- **One-click model downloads inside the new tabs** (⬇️ Download Model Files streams the downloader log into the tab), plus new downloader entries 20-26 (Qwen-Image 2.1, ERNIE-Image, Mage-Flow, Mage-Flow-Edit, HiDream-O1 full/dev, Kandinsky 6 Lite).
- **Faster, smoother UI**: grouped navigation, lazily rendered tabs, and Gradio run history disabled (it was serializing 200+ settings into browser storage on every click).
- **Backend**: musubi-tuner upgraded to upstream 0.3.6 + dev, transformers 5.17 / diffusers 0.40 / accelerate 1.15, plus Qwen-Image 2.1 (PR #1145), ERNIE-Image (PR #934), Mage-Flow (PR #1010), Kandinsky 6 (AkaneTendo25), INT8 ConvRot cuBLAS backend (#1155), offloader record-stream fix (#1150) and corrupted-cache handling (#1088). New in the fork: **Mage-Flow activation CPU offload** (it raised "not implemented" before), which makes a 6 GB Mage-Flow preset possible. **Changing the training resolution no longer reuses old latents**: image caches are named by the source image size, so with *skip existing* a 768 px run silently trained on the 1024 px latents cached before — caches now record their bucket and are re-encoded when it changes, and video training ignores clips cached for another resolution or frame count instead of mixing them in.
- **Fixes found by the preset measurements**: transformers 5 broke HiDream-O1 (RoPE + causal mask) and fresh LTX-2 Gemma text caching; HiDream-O1 text caching lost reference-image support in the merge; Kandinsky 6 training skipped its audio inputs; Mage-Flow used the wrong network module name; Qwen-Image 2.1 and HiDream-O1 allowed one block swap too many for full fine-tuning; new tabs could inherit a stray legacy `config.toml`. **LTX 2.3 with block swap put the whole 22B model on the GPU while loading** (25.8 GB at every block-swap setting); its quantized weights now stay on the CPU, and the loader skips the ~18.5 GB of audio / VAE / vocoder tensors in the single-file checkpoint that a video-only run never uses, which is what makes the LTX 2.3 presets below 32 GB possible. **FLUX.2 block swap now reaches every swappable block** (Klein 9B stopped at 16 instead of 18, FLUX.2 Dev at 29 instead of 30), and too-high values name the maximum. Ideogram 4 LoRA with activation CPU offload stopped with "Expected all tensors to be on the same device"; swapping all 33 Ideogram 4 blocks works only with H2D-only block swap and is now refused otherwise. MiniMax H3 with the standard block swap and the guidance loss stopped at the first step ("block 0 ... is on cpu"). Kandinsky 6 latent caching planned its VAE tiles for all free GPU memory (6.7 GB at 512x288 while training needs under 4 GB); the new *VAE Tiling Memory (GB)* option caps it. LTX 2.3 LoRA with exactly one swapped block silently corrupted training (loss ~1.8 instead of ~0.3) and is now refused with a clear message. **LTX 2.3 text caching needed 13.3 GB of VRAM** even where training needs 8 GB: the FP8 Gemma weights were loaded onto the GPU before being offloaded, every prompt computed full-vocabulary logits nobody uses, and the text projection copied all 49 Gemma layers in float32. It now needs 10.8 GB. The new *Low-VRAM Text Caching* option (TE caching panel) needs 5.3 GB by moving the embedding table, the projection and the connector to the GPU one at a time. That gives LTX 2.3 LoRA and full fine-tuning their first 10 and 12 GB presets. Z-Image latent caching of a 1536 px image reserved about 20 GB because the VAE's attention built a full score matrix; it now needs about 9 GB with the same latents. The cached embeddings are bit-identical. INT8 ConvRot training could stop with "CUBLAS_STATUS_NOT_SUPPORTED" on RTX 30xx / A-series (Ampere) GPUs when the token count was not a multiple of 32 (LTX 2.3 at 512x384). Applying a FLUX.2 Klein preset in the FLUX tab could be rejected by the model-version dropdown.
- **Settings and dataset fixes**: **a path with a folder or file name starting with "x"** (`C:\\Users\\xavier\\...`, `D:\\xl_models\\...`) was saved as invalid TOML, so the preset no longer loaded and training could not start; such paths are written correctly now (in presets, runtime and dataset TOMLs), and files saved that way by older versions load again. In the LTX 2.3 and MiniMax H3 tabs a fractional *Network Alpha* (0.5) became 0, which the trainer reads as alpha = rank, and a warmup / decay given as a fraction of all steps (0.1) became 0; both reach the trainer now. The GPU presets save a checkpoint every 25 epochs (8 for a 200-epoch run) and keep only the newest training state. The V34 demo presets they started from saved every epoch, and full fine-tuning also saved its optimizer state, so up to 200 full checkpoints per run. Loading a run TOML with several base weights showed them as a Python list in the FLUX tabs. The Model Quantizer's status poll no longer keeps running in the background on every tab. Switching LTX 2.3 from Full Fine-Tuning back to LoRA turned on gradient clipping (1.0), which a fresh LoRA tab doesn't use; it now restores the tab's own LoRA defaults. The Wan tab accepted up to 59 swapped blocks and only failed in the trainer after caching; it now refuses more than the model allows (38 for 14B / A14B, 28 for 1.3B) at Start. A single *Base Weights* path reached the backend as text, which then read it character by character; base weights and their multipliers are now written as lists (several paths separated by `;` or one per line, multipliers by spaces, decimal commas like `0,5` accepted), and the Wan tab keeps every one of them when a config is loaded. Paths pasted with quotes (Explorer's *Copy as path*) work in the model, dataset and output path fields. Start regenerates the dataset TOML when the Parent Dataset Folder or the resolution changed since *Generate* (it used to train the old folder), and Z-Image does so in folder mode too. Folders that mix images and videos are no longer skipped after their first caching (the cache's `_images` folder counted as a foreign sub-folder), and Wan trains their images as well. The Wan tab no longer loads a saved 0 (block swap, VAE chunk size, tile size, timestep buckets) as empty. Shipped presets stay read-only however the path is capitalized. LTX 2.3 Full Fine-Tuning turns the LoRA-only base-model quantization off.
- **More fixes from testing every tab like a user**: editing / i2i datasets without the reference sub-folder are now rejected before caching (Mage-Flow-Edit used to start without references); ⬇️ Download Model Files keeps the model file an applied preset names (the Mage-Flow-Edit DiT) instead of the tab default; the app no longer aborts at launch with "localhost is not accessible" when the machine is busy (Gradio allowed the first page request only 3 s); example dataset TOMLs are no longer listed as presets; the LTX 2.3 and MiniMax H3 tabs open with the Accelerate panel collapsed like every other tab; the Qwen Image tab's stale "Custom configuration loaded" banner is gone; switching a new-model tab to Full Fine-Tuning now applies that model's fused-Adafactor recipe (it only swapped the panels before); MiniMax H3 latent caching from a video folder failed with NotImplementedError after the upstream merge (the fork's video datasources lacked upstream's item extras); H2D-only block swap combined with activation CPU offload or Sample With Offloading is now refused in the tab with a clear message instead of failing after caching.
- **HiDream-O1 full fine-tuning on 16 GB-class GPUs**: new *Freeze Text Token Embeddings* option (fork) — the resident 0.6B-parameter token table's update alone peaked at 15.5 GB at any resolution; every transformer layer still trains. Text-to-image block-swap runs also keep the unused 0.57B-parameter vision encoder on the CPU (about 1.15 GB less VRAM), which brings HiDream-O1 LoRA down to 6 GB GPUs.
""",
    ),
    (
        "V34.0 — 14 August 2026 — MiniMax H3 Video+Audio Training",
        """
**🎬🔊 Full MiniMax H3 text-to-video-with-audio (T2VA), first/last-frame (FL2VA), and reference-to-video (Ref2VA) LoRA training.**

- **New "MiniMax H3 Video Training" tab**: complete pipeline from dataset TOML generation (17n+5 frame rule, 24 fps timestamp normalization, and the hard batch-size-1 rule handled automatically) through video+audio VAE latent caching and Qwen3-VL 32B text-embedding caching to LoRA training with `networks.lora_minimax_h3` — all chained from one Start Training button.
- **Joint audio supervision**: clips with a real audio track (or a same-stem `.wav` sidecar) train the audio stream too; silent clips are never supervised toward silence. The cache reports the supervised-audio fraction, and `video_only` / `audio_loss_weight` controls are exposed.
- **Guidance-distillation countermeasure enabled by default** (scale 4.0, sigma-min gate 0.15): H3 checkpoints are CFG-distilled and plain flow training slowly washes them out; the guidance loss re-anchors the target in the distilled space. The required uncond probe cache is generated automatically during text-encoder caching — nothing to configure.
- **Teacher matching mode** (t2va) with **two teachers**: the FL2VA endpoint teacher (`first,last` — conditioned on the real first/last frames; the tab automatically builds the FL2VA latent caches and dual-presentation text caches it needs) and the new **reference teacher** (`ref` — the frozen base copies the training clip itself via the Ref2VA layout: complete information at every sigma, a 3-5x lower teaching-band floor, and **audio becomes a real teaching target**). Sigma-max band protection, DC/magnitude loss shaping, and timestep-focus controls are exposed for both.
- **Consumer-GPU memory stack**: pruned ConvRot INT8 transformer (≈21 GB, auto-detected — no flags), NVFP4+AWQ text encoder (≈15.7 GB) streamed layer-by-layer from CPU (`text_encoder_blocks_to_swap`, 50 = minimum VRAM), H2D-only block swap of up to 48/50 DiT blocks, and on-the-fly `convrot_int8` / `prune_adaln` for full BF16 checkpoints. FP8 is not supported by H3 and is blocked with a clear error.
- **Model downloader**: new "MiniMax H3 Training Models (Low VRAM)" bundle (≈42.5 GB total, public Comfy-Org repo, no login), plus optional higher-quality ConvRot INT8 text encoder and Ref2VA transformer entries.
- **Demo presets** (both rank-128 LoRA @ LR 1e-4, AdamW8bit, guidance loss 4.0): `MiniMax_H3_LoRA_Demo_24GB.toml` (384px @ 124 frames, H2D swap 40 — measured 22.5 GB peak and ≈24 s/it on an RTX 3090) and `MiniMax_H3_LoRA_Demo_Lowest_VRAM.toml` (256px @ 124 frames, H2D swap 48 ring 1 — ≈8.5 s/it on an RTX 5090).
- **Backend**: merged the complete upstream `feat-h3-teacher-matching` branch (40+ commits: H3 transformer/VAEs/text encoder, packing, dual flow schedules, ConvRot INT8 + NVFP4 support, TE layer streaming, guidance loss, teacher matching) into our musubi-tuner fork while keeping every existing model family unchanged — 758 backend and 201 GUI tests green.
""",
    ),
    (
        "V32.1 — 2 August 2026 — Dataset Repeat-Count Safety + Notifications",
        """
**📁 The dataset TOML generator now tells you when a dataset folder is missing the repeat-count prefix instead of silently counting it once.**

- Dataset folders are expected to be named `N_name` (e.g. `5_ohwx` = 5 repeats of concept `ohwx` per epoch). If you forget the `N_` prefix, the folder still trains: the repeat count **defaults to 1 and the generator now shows an `[INFO]` message** telling you the prefix was forgotten, that the folder was counted as 1 repeat, and how to rename it to set repeats explicitly.
- A repeat count of `0` (e.g. `0_ohwx`) would make the trainer skip that dataset entirely, so it is now **clamped to 1 repeat with a `[WARNING]`** instead of writing `num_repeats = 0` into the TOML.
- Ambiguous number-only folder names (e.g. `5` or `5_`) are detected and counted as 1 repeat with a clear explanation.
- Every generated dataset now reports its final repeat count in the status output (`[OK] Added ... with num_repeats=N`), so you can verify repeats at a glance before training.
- Applies to **every training tab** that generates dataset TOMLs from folder structures (Qwen, WAN, LTX-2, FLUX, FLUX.2, Z Image, Krea 2, Ideogram 4, FLUX Klein, ...). Folder-name caption generation is unchanged and now shares one robust parser everywhere, with new automated tests covering the edge cases.
""",
    ),
    (
        "V32.0 — 1 August 2026 — LTX 2.3 (22B) / LTX-2 (19B) Video Training",
        """
**🎬 Full LTX-2 / LTX-2.3 text-to-video and audio-video LoRA training with INT8 ConvRot quantization.**

- **New "LTX 2.3 Video Training" tab** supporting both LTX-2 (19B) and LTX-2.3 (22B) checkpoints (`--ltx_version` selector with automatic checkpoint version detection).
- **Complete video training pipeline**: dataset TOML generation from folder structures (videos and images, 8k+1 frame rule and 25 FPS resampling handled automatically), VAE latent caching, Gemma 3 12B text-encoder output caching, and LoRA training with `networks.lora_ltx2` — all chained from a single Start Training button.
- **INT8 ConvRot quantized training** for the 22B base model: group-wise Hadamard rotation + per-row MSE-clipped INT8 (≈41 dB weight SQNR vs ≈32 dB for scaled FP8), selectable group size, optional per-layer quality report JSON, and support for pre-quantized INT8 ConvRot checkpoints produced by `ltx2_quantize_int8_convrot.py`.
- **Additional base quantizations**: Scaled FP8 (with keep-blocks list and optional W8A8 activations) and NF4, plus block swap up to 47 blocks, H2D-only block swap, blockwise checkpointing, and low main-RAM loading for large-model training on consumer GPUs.
- **Audio-video (av) and audio-only training modes** with separate audio buckets and selectable audio source (video container or external .wav files).
- **Video sample generation during training** with tiled VAE decoding, CPU offloading, LTX-2.3 sampling presets, and optional audio merge into the preview mp4.
- **Model downloader**: new "LTX 2.3 Training Models" bundle (LTX-2.3 22B dev checkpoint + Gemma 3 12B FP8 single-file text encoder, ~59 GB total, no gated repos - no login needed).
- **Demo preset**: `LTX_2.3_LoRA_Demo.toml` — rank 128 LoRA with INT8 ConvRot, tuned for 24-32 GB GPUs.
- Merged the complete LTX-2 backend into our musubi-tuner fork: 60+ new LTX-2 modules including quantizers, LoRA merge/extract/convert utilities, IC-LoRA and conditioning systems, and audio-video joint training — while keeping every existing model family (Qwen, Wan, FLUX, Z Image, Ideogram 4, Krea 2, Hunyuan, FramePack...) unchanged and fully working.
""",
    ),
    (
        "V31.0 — 1 August 2026 — Krea 2 INT8 ConvRot Training + Fixes",
        """
**⚡ A faster, more accurate alternative to Scaled FP8 for Krea 2 LoRA training — and it finally makes Krea 2 fast on RTX 30 series and older GPUs.**

- **Krea 2 INT8 ConvRot training implemented** (integrated musubi-tuner pull request #1008, [arXiv:2512.03673](https://arxiv.org/abs/2512.03673)).
  - It adds a **third base-weight mode** for Krea 2 LoRA training, alongside BF16 and Scaled FP8. The frozen DiT base weights are quantized to INT8 *after a block-diagonal Hadamard rotation that makes them easy to quantize*, and the forward pass then runs a real fused Triton INT8 matmul instead of dequantizing back to BF16.
- **New "ConvRot INT8" checkbox** in the Krea 2 LoRA tab's Model Settings. It replaces FP8 Base + Scaled FP8 (the two cannot be combined — the GUI rejects the combination).
- **New "ConvRot INT8 Backward" dropdown**: `bf16` (default, most accurate) or `int8` (faster gradients, slightly quantized).
- **Same VRAM as FP8** (1 byte per base weight, half of BF16) but roughly **2.5x faster Linear forward than BF16 and 2.7x faster than Scaled FP8** — up to 1.5x faster overall training with no quality loss.
- **Better numerical accuracy than block-wise Scaled FP8** — measured output relative error against the BF16 reference is about 1.4e-2 for ConvRot INT8 vs about 2.5e-2 for Scaled FP8. According to our tests INT8 ConvRot tracks BF16 training more closely than FP8 Scaled does (all runs correlate with the reference at r ≥ 0.9997).
- Works with block swap, gradient checkpointing, and torch.compile. Requires `triton` on Linux / `triton-windows` on Windows — both already installed by this application's requirements.
- Demo configs updated / added for the new INT8 ConvRot training: `Krea_2_LoRA_Demo.toml` (updated) and `Krea_2_LoRA_Demo_High_VRAM.toml` (new).
- Krea 2 made its Hugging Face repo gated after it was added to the downloader, which broke downloads — **fixed** in the latest zip file.
- Some minor bug fixes, improved CMD output to prevent confusion, and improved error reporting.
""",
    ),
    (
        "V30.4 — 27 July 2026 — Faster Startup + Torch Compile Robustness",
        """
- **Improved robustness and startup speed of Torch Compile.**
  - The system probing of CUDA and C++ toolchain elements used to run at every training start, slowing down initialization. It is now **cached for 30 days** (a fresh install into a new folder re-caches).
  - If Torch Compile fails for any reason, training still works via automatic fallback.
- Fixed rare errors when saving and loading configs.
- Fixed a rare Z-Image Base DreamBooth training failure.
- To update: same zip file, just run `Windows_Install_and_Update.bat`.
""",
    ),
    (
        "V30.2 — 18 July 2026 — LTX 2.3 INT8 Row ConvRot HQ Quantization Preset",
        """
- Added **LTX 2.3 INT8 Row ConvRot HQ** quantization preset to the Model Quantizer tab.
- INT8 Row ConvRot HQ is better than GGUF Q8 quality and **more than 100% faster on RTX 3000, 4000 and 5000 series**.
- Krea 2 measurements: INT8 Row ConvRot is **96.2% similar to BF16** while GGUF Q8 is only 90.0%, FP8 Scaled 82.2% and NVFP4 63.7%.
  - INT8 Row ConvRot generates in 3.05 s → **1.82x faster than BF16** (5.56 s). NVFP4 takes 3.8 s (1.46x faster), GGUF Q8 takes 6.06 s (~8.3% slower than BF16).
- LTX 2.3: INT8 Row ConvRot HQ is **100% faster than FP8 Scaled and 50% faster than BF16** on RTX 5090, with quality almost identical to BF16.
- Pre-quantized checkpoints are downloadable with our SwarmUI model downloader app (bundles include them).
- To update from V30, just run `Windows_Install_and_Update.bat`.
""",
    ),
    (
        "V30.0 — 14 July 2026 — Massive Performance Update + Full Fine-Tuning for All Image Models",
        """
**This is a major update with lots of new features and massive performance improvements — Windows finally catches Linux training speeds.**

- Measured speed-ups vs default Musubi Trainer (1024x1024, batch size 1, rank 128 LoRA, zero quality tradeoff):
  - **Krea 2: 36% · FLUX 2 Klein 9B: 46% · Z-Image Base/Turbo: 53% · Ideogram 4: 14% · Qwen 2512: 24.5% · Qwen 2511: 40% · Wan 2.1: 22% · Wan 2.2: 15% · FLUX 2 Dev: 15.6% faster**
- **Full Fine-Tuning / DreamBooth now supported** for FLUX.2 dev, FLUX Klein 4B and 9B, Ideogram 4, Krea 2 Raw and Turbo (integrated and extended musubi-tuner pull request #997). Demo presets updated accordingly.
- **New shared full-model training engine:**
  - Full FP32 or BF16 DiT training and checkpoint export.
  - Exact training resume, including mid-epoch resumes and epoch boundaries.
  - Training-time sampling, checkpoint retention, metadata, Hugging Face upload, and memory-efficient saving.
  - Single-GPU block swapping and fused-backward memory optimizations.
  - Ordinary multi-GPU DDP support with automatic validation of incompatible options.
  - FLUX.1 Kontext full-DiT training also available through the Musubi backend.
- **Three new experimental Automagic optimizers** implemented from Ostris AI Toolkit: Automagic, Automagic2 and Automagic3, available across all training tabs.
  - Adaptive learning rates with per-element, per-tensor, and per-group strategies.
  - Support LoRA and full Fine-Tuning / DreamBooth, block swapping, checkpoint resume, and low-precision training.
  - Automatic fused/non-fused selection where supported; unsafe combinations are rejected before training; detailed optimizer-specific guidance in the GUI.
- **Guarded Windows SDPA acceleration:** native PyTorch fused SDPA is preferred; external FlashAttention is used only after passing real CUDA forward/backward compatibility tests; automatic fallback to working PyTorch SDPA. Every training tab has a "Use Legacy PyTorch SDPA" compatibility switch.
- Smarter torch.compile with block swapping.
- Improved handling of empty or missing Accelerate launch values; hardened Qwen and Z-Image full-model configuration previews and runtime exports; correct full-fine-tuning metadata written to Qwen and Z-Image checkpoints.
- New gradient statistics (including maximum absolute gradient) measured before clipping and sent to TensorBoard / Weights & Biases.
- Added CUDA 13.2 / PyTorch packaging support; improved Ninja and compiler discovery for virtual environments and Visual Studio.
""",
    ),
    (
        "V29.0 — 12 July 2026 — Torch 2.13 + CUDA 13.1, Krea 2 & Ideogram 4 Training Added",
        """
**A pretty massive update — please make a separate fresh install for this one.**

- **Fully moved to Torch 2.13.0 and CUDA 13.1** with pre-compiled libraries. Preferred Python is now 3.12.10 (3.10/3.11/3.13 also work).
- Pre-compiled the following wheels with all CUDA 13 features and all CUDA architectures: **mslk, xformers, flash_attn, sageattention, torchao** — all abi3, so they work on Python 3.10–3.13, Windows and Linux, consumer and cloud GPUs.
- **Full Krea 2 training added** (LoRA at release; fine-tuning arrived in V30).
- **Full Ideogram 4 training added** (LoRA at release; fine-tuning arrived in V30).
- Demo presets in `Demo_Training_Configs_FLUX-2_Z-Image_FLUX-Klein_WAN-21_Krea2_Ideogram4` folder.
- **Model downloader updated and improved** — more robust and faster.
- **Auto model-path detection:** when you load a config, the app checks whether it has valid model paths; if not, it scans the default model-downloader paths and auto-fills them. Works on Windows, Linux and Cloud.
- Download multiple models at once with comma separation or ranges, e.g. `1,2,3` or `1-3,5`.
- Model Quantizer tab completely improved with newer presets. INT8 ConvRot Learned (Best Quality / Slow) preset recommended — better than GGUF Q8 quality and 2x faster on all GPUs. ComfyUI and SwarmUI fully support INT8 Row ConvRot.
- Warnings and errors are now displayed in the Gradio UI with notice bubbles.
- Torch Compile works even better; separate C++ build tools no longer needed — only Visual Studio Community Edition with C++ options.
- Accurate training step speed shown almost immediately after training starts (fixed in our maintained fork).
- RunPod, SimplePod and Massed Compute installers auto-install Python 3.12.
""",
    ),
    (
        "V28.3 — 4 June 2026 — Image Captioning: Append Mode",
        """
- New requested feature in Image Captioning: when Overwrite is off, **append new captions to existing text files** instead of skipping them ("Append Existing Captions").
- Just run `Windows_Install_and_Update.bat` to update.
""",
    ),
    (
        "V28.2 — 20 April 2026 — Quantizer Prodigy Upgrade + New Presets",
        """
- Fixed torchaudio version bug.
- Quantizer application updated: it now uses prodigy to generate FP8 Scaled quants or NVFP4 — faster and better quality.
- **FLUX 1 DEV, FLUX 2 Klein and ERNIE presets added**; all presets updated to the new prodigy pipeline.
- Get the latest zip file, extract and overwrite all, then run `Windows_Install_and_Update.bat` to update.
""",
    ),
    (
        "V27.6 — 8 March 2026 — Model Quantizer Significantly Updated",
        """
- Model quantizer app significantly updated; presets updated and made much better.
- FP8 Scaled generation is much better than default FP8.
- Zip file unchanged — just run `Windows_Install_and_Update.bat` to update.
""",
    ),
    (
        "V27.5 — 10 February 2026 — Sample Generation Improvements",
        """
- Sample generation section and backend for Qwen, Wan, FLUX and Z-Image improved and fixed.
""",
    ),
    (
        "V27.2 — 7 February 2026 — FLUX Training Tab + Z Image Training Tab + Model Quantizer Page",
        """
**A pretty big update:**

- **New Model Quantizer page** supporting FP8 Scaled, NVFP4 and more quantizations.
- **FLUX Training tab added:**
  - FLUX 2 Dev LoRA training with Torch Compile — min 18 GB VRAM at rank 128 / 1024px (reduce rank or resolution for less).
  - FLUX Klein 9B LoRA training — min 9.6 GB VRAM at rank 128 / 1024px.
  - FLUX Klein 4B LoRA training — min 5.6 GB VRAM at rank 128 / 1024px.
- **Z Image Training tab added:**
  - Z-Image Base Fine-Tuning with Torch Compile — min 6 GB VRAM at 1024px.
  - Z-Image Base LoRA training — min 6.1 GB VRAM at rank 128 / 1024px.
  - Z-Image Turbo LoRA training — min 8.6 GB VRAM at rank 128 / 1536px.
- New demo configs in `Demo_Training_Configs_FLUX-2_Z-Image_FLUX-Klein_WAN-21`.
- Configs are set for lowest VRAM — with more VRAM you can reduce block swap count for more speed.
""",
    ),
    (
        "V26.2 — 16 January 2026 — SimplePod Support (Cheaper Than RunPod)",
        """
- RunPod template link updated, and we now fully support **SimplePod** — much faster and cheaper than RunPod (e.g. RTX 5090: $0.45/hr vs $0.89/hr; RTX PRO 6000: $0.79/hr vs $1.84/hr).
- Register: [https://simplepod.ai/ref?user=secourses](https://simplepod.ai/ref?user=secourses) and use our ready template.
- As usual follow `Massed_Compute_Instructions_READ.txt` and `Runpod_SimplePod_Musubi_Trainer_Instructions.txt`.
""",
    ),
    (
        "V26.2 — 4 January 2026 — Pinned RAM for FP8 Converter",
        """
- FP8 Model Converter (convert_to_quant learned rounding method): new option **Use pinned RAM for faster GPU transfers** (page-locked memory).
""",
    ),
    (
        "V26.0 — 1 January 2026 — Qwen Image 2512 + Learned Rounding Converter",
        """
- **Qwen Image 2512 BF16** added to the downloader app — train it exactly like Qwen Image, zero difference.
- New highly experimental **Improved (convert_to_quant learned rounding)** mode added to the FP8 Converter tool (based on [convert_to_quant](https://github.com/silveroxides/convert_to_quant)).
""",
    ),
    (
        "V25.2 — 31 December 2025 — Wan Target Frames Controls",
        """
- **Target frames** can now be set in the interface — this matters for video training quality.
- New **Auto Normalize Target Frames** option (recommended and auto-enabled).
- Both options are in the Wan Training dataset preparation tab.
""",
    ),
    (
        "V25.1 — 29 December 2025 — uv Installers (~100x Faster) + Qwen Image Edit 2511",
        """
- **Installers upgraded to uv pip installation** — installation on RunPod is now literally ~100x faster, and many times faster on Windows.
- Long-awaited **Wan 2.2 training tutorial** published: [https://youtu.be/ocEkhAsPOs4](https://youtu.be/ocEkhAsPOs4)
- **Qwen Image Edit 25-11 model** added to the training models downloader and training support implemented — you can train it without control images just like a regular text-to-image model.
- Model version is now selected from a dropdown.
""",
    ),
    (
        "V23 — 17 December 2025 — Official Wan 2.2 Training Configs (64+ Trainings Research)",
        """
**Massive update — long-awaited Wan 2.2 official training configs published.**

- Wan 2.2 fully researched with literally **over 64 unique trainings**, analyzed on an 8x B200 cloud machine.
- After watching the Qwen tutorial you can train Wan 2.2 Text-to-Image, Text-to-Video or Image-to-Video the exact same way. Static image datasets work perfectly.
- **Configs for literally every GPU tier** included.
- Fixed Qwen Image Fine Tuning Tier1_84000_MB.toml config (Fused Backward pass was off due to an upstream Kohya Musubi bug).
- Fixed several serious bugs in Wan 2.2 model training.
""",
    ),
    (
        "V21 — 29 November 2025 — Torch Compile Arrives",
        """
- **Torch Compile support for Qwen and Wan** — all Qwen training configs modified to auto-enable Torch Compile.
  - Around 7.5–15% speed-up at the time and lower VRAM usage with absolutely 0% quality loss — total win.
- FP8 Model Converter now supports **Z Image Turbo** — that is how the FP8 Scaled Z Image Turbo model was published first in the community, with quality almost identical to BF16.
- If Visual Studio Build Tools MSVC is properly installed, training auto-starts with a cl.exe-enabled environment for more complex Torch Compile options.
""",
    ),
    (
        "V20 — 14 November 2025 — LoRA Extractor + LoRA Merger Tabs",
        """
- **New tab: LoRA Extractor** — extract a LoRA from a fine-tuned Qwen model. Works amazingly well.
- **New tab: LoRA Merger** — merge LoRAs for Qwen, SkyReels, Wan; merge LoRA into LoRA, or merge LoRA + base model into a new base model.
- Main training tutorial published: [https://youtu.be/DPX3eBTuO_Y](https://youtu.be/DPX3eBTuO_Y) and realism tutorial: [https://youtu.be/XWzZ2wnzNuQ](https://youtu.be/XWzZ2wnzNuQ)
""",
    ),
    (
        "V19 — 30 October 2025 — Tutorial-Ready Configs + SwarmUI Metadata",
        """
- All Qwen configs updated (LoRA and Fine-Tuning tiers) — fully ready for the Qwen Image tutorial.
- New option: **Faster Model Loading** (uses more RAM but speeds up model loading — enable on RunPod).
- Enabling Qwen-Image-Edit-2509 mode now auto-sets metadata so SwarmUI auto-recognizes checkpoints (needed for fine-tuning).
- All Fine-Tuning configs now set 1328x1328 metadata so SwarmUI auto-recognizes resolution accurately.
""",
    ),
    (
        "V18.7 — 28 October 2025 — Image Preprocessing Tab + FP8 Model Converter",
        """
- **New Image Preprocessing tool:** preprocesses your dataset folder with the actual Kohya Musubi Tuner training code — see exactly the resolution, aspect ratio and bucketing the trainer will use.
  - Kohya doesn't apply EXIF orientation, so this tool also reveals (and lets you fix) mis-oriented image surprises.
  - You can use the pre-processed dataset as your training dataset to save time and resources.
- **Scaled FP8 Model Converter:** batch-convert fine-tuned BF16 Qwen models to Scaled FP8 — half the size, almost same quality, extremely useful below 60 GB VRAM.
- Detailed debug options added to latent caching so you can inspect processed images one by one.
""",
    ),
    (
        "V18.0 — 21 October 2025 — Qwen Image Edit Plus (2509) Support",
        """
**🎨 Complete integration of Qwen Image Edit Plus (2509) for advanced image editing training.**

- **Multiple control images** — train with up to 3 control images simultaneously (numbered image_0.png, image_1.png, image_2.png convention).
- **Auto-Generate Control Images** — one click creates black PNG control images matched to each training image, with configurable dimensions, for easy dataset preparation.
- Smart mutual-exclusion logic between Edit and Edit-Plus modes; automatic `--edit_plus` flag management; full config persistence and validation.
- Qwen Image Edit Plus (2509) model added to the model downloader on all platforms.
- Qwen Image Fine-Tuning configs completed.
- Fixed "Invalid digits suffix" dataset filename error; improved dataset processing robustness.
""",
    ),
    (
        "V17.9 — 21 October 2025 — Qwen Fine-Tuning / DreamBooth Research Completed",
        """
- Qwen Image Full Fine-Tuning / DreamBooth research completed.
- Configs prepared from **5750 MB (6 GB GPUs) up to 84000 MB (96 GB GPUs)**.
- Three config sets: 200_epoch (best quality), 150_epoch (good quality), 75_epoch (faster training).
- All Qwen configs organized into `Qwen_Image_Training_Configs` with LoRA_Training and Fine_Tuning_Training-DreamBooth subfolders.
- Sub-20 GB configs use CPU BF16 T5 text-encoder caching — still really fast.
""",
    ),
    (
        "V17.8 — 20 October 2025 — Wan 2.2 BF16 Models in Downloader",
        """
- Model downloader now supports **Wan 2.2 Text-to-Video and Image-to-Video** models.
- Official FP32 Wan weights converted to BF16 — better quality at training and often at inference too.
- Example Wan 2.2 LoRA configs added (10250 MB and 12000 MB VRAM variants).
""",
    ),
    (
        "V17.5 — 3 October 2025 — Fixes",
        """
- Bug fix for Wan training on Linux systems (RunPod & Massed Compute).
- Low-memory branch switch file removed (merged upstream).
- Improved Wan models training directory explanation.
""",
    ),
    (
        "V17.0 — 29 September 2025 — Wan Video Training Support",
        """
**🎬 Complete WAN video models training support.**

- **Text-to-Video, Image-to-Video, Text-to-Image, FramePack, Fun-Control and Wan 2.2 dual-model training** — everything Musubi Tuner supports.
- Smart dataset setup auto-detects and organizes images and videos; one-click resolution configs; flow-matching training.
- Multi-architecture support (1.3B / 14B), dual-model Wan 2.2 training with smart CPU/GPU offloading.
- Full memory toolkit: block swapping, FP8 precision, VAE tiling, CPU offloading.
- Model downloader updated for Wan 2.1 models on Windows, RunPod and Massed Compute.
""",
    ),
    (
        "V16.0 — 23-27 September 2025 — Qwen LoRA Research Complete + Advanced Network Architectures",
        """
- **Qwen Image LoRA research completed — over 50 full trainings** to find the best parameters and workflow; all configs updated (6e-05 learning rate finding).
- App fully supports **Qwen Image Full Fine-Tuning / DreamBooth** (demo config included, 5 GB VRAM path documented).
- **Advanced LoRA architecture selection:** standard `networks.lora_qwen_image`, `networks.dylora`, `networks.lora_fa`, or any custom module.
- **Post-training format conversions:** auto-convert to Diffusers format or alternative SafeTensors key naming.
- **Real-time FP8 validation** (warns when fp8_base is enabled without fp8_scaled), dtype conflict detection, attention mechanism priority system (SDPA → FlashAttention → SageAttention → xformers), SageAttention and FlashAttention 3 options.
- Intelligent auto-detection for DiT layer count and network dimension.
- **Critical fix:** DreamBooth Fine-Tuning mode now correctly uses `qwen_image_train.py` instead of the LoRA script.
- Installers updated to Torch 2.8, CUDA 12.9, Flash Attention 2.8.3, Sage Attention 2.2, xFormers 0.0.33 with pre-compiled wheels for Windows and Linux.
""",
    ),
    (
        "V15.0 — 12 September 2025 — Intelligent Logging Directory Management",
        """
- **Fixed PermissionError** when creating logging directories at filesystem root.
- Smart `logging_dir` handling: empty → auto-creates `{output_dir}/logs/session_{timestamp}`; relative → `{output_dir}/mylogs`; absolute → used as-is.
- Cross-platform path normalization with forward-slash standardization for TOML compatibility.
""",
    ),
    (
        "V14.0 — 5 September 2025 — Sample Prompt Enhancement Control + Configs_v1",
        """
- New **Disable Automatic Prompt Enhancement** checkbox — use your prompt txt files exactly as written.
- Configs_v1 released; tier system introduced (Tier 1 best → Tier 3), supporting GPUs as low as **6 GB VRAM**.
- Paths containing spaces now work (still recommended to avoid them).
""",
    ),
    (
        "V13.0 — 4 September 2025 — Cross-Platform Path Handling",
        """
- **Fixed dataset paths containing spaces** — now generate valid TOML on Windows and Linux.
- Added normalize_path(), validate_path_for_toml() and is_path_safe() utilities; all file dialogs normalize paths consistently.
""",
    ),
    (
        "V12.0 — 4 September 2025 — Text Encoder Caching Config Fix",
        """
- **Fixed Text Encoder Caching parameters not saving** — all caching_teo_* settings (text encoder path, device, FP8, batch size, workers, skip existing, keep cache) now persist correctly across save/load.
""",
    ),
    (
        "V11.0 — 31 August 2025 — Stop Button for Batch Captioning + Critical Config Fixes",
        """
- **Professional Stop button for batch image captioning** — safe interruption that finishes the current image, preserves completed captions and restores button states.
- Fixed caption prefix/suffix timing — now applied after word replacement.
- Critical config save/load bugs fixed (including GPU ID defaulting to 0 — important when you have an iGPU + discrete GPU).
- UI significantly improved; downloader now shows single-line per-model progress.
- Comprehensive parameter support with 100% coverage of Musubi Tuner parameters; **integrated search bar** to find any setting instantly.
""",
    ),
    (
        "V10.0 — 31 August 2025 — Critical Checkpoint Management Fix",
        """
- **Fixed critical checkpoint removal bug** — checkpoints were deleted immediately after saving when save_last_n_epochs=0.
- Proper 0→None translation for all save_last_n_* parameters; clearer "Keep Last N Checkpoints/State Files" labels.
""",
    ),
    (
        "V9.0 — 31 August 2025 — Config Save/Load Fixes",
        """
- Fixed ddp_timeout and save_last_n_epochs being forced to minimum value 1.
- Fixed GPU IDs not being saved to TOML config files.
- Resolved configuration double-save corruption issues.
""",
    ),
    (
        "V8.0 — 31 August 2025 — 100% Parameter Coverage + Search Bar",
        """
- Comprehensive parameter support for Qwen Image training with **100% coverage of Musubi Tuner parameters**.
- **New integrated search bar** — quickly find any setting without opening all panels.
- Tab renamed from "Qwen Image LoRA" to "Qwen Image Training" (LoRA + Fine-Tuning).
- Qwen-Image-Edit mode support for control image training; control image resolution settings; advanced flow matching parameters (logit_mean, logit_std, mode_scale); complete VAE optimization settings.
""",
    ),
    (
        "V7.0 — 30 August 2025 — Smart Sample Prompt Enhancement",
        """
- Intelligent sample prompt enhancement system — automatically applies optimal Qwen Image resolution (1328x1328) and GUI defaults to sample prompts; per-prompt overrides via --w, --h, --s, --g, --d flags.
- Dedicated Sample Generation Settings section; enhanced prompt files saved to output directory for transparency.
""",
    ),
    (
        "V6.0 — 30 August 2025 — Optimizer/Scheduler Args Fix",
        """
- Fixed broken config save/load for Optimizer Arguments and Scheduler Arguments.
- Stop Training button now appears much earlier (when Text Encoder caching starts).
""",
    ),
    (
        "V5.0 — 29 August 2025 — Captioning Skip Logic Fix",
        """
- Fixed skip-existing-captions logic (checks before processing instead of after generation).
- Full batch captioning status display with progress tracking and ETA.
""",
    ),
    (
        "V4.0 — 29 August 2025 — Sample Prompts File Selector Fix",
        """
- Fixed TypeError in the sample prompts file selector folder icon.
""",
    ),
    (
        "V3.0 — 29 August 2025 — SHA256-Verified Model Downloader",
        """
- Model downloader made more robust with **SHA256 verification** — a corrupted-but-same-size model file was the cause of captioning failures, now impossible.
- Qwen2.5-VL image captioning works perfectly on Windows and Linux.
""",
    ),
    (
        "V2.0 — 29 August 2025 — Dataset Generation Fix",
        """
- Fixed dataset generation error in generate_dataset_config_from_folders().
- Added example filenames to model path descriptions; minor GUI description improvements.
""",
    ),
    (
        "V1.0 — 28 August 2025 — Initial Release",
        """
**Initial app release.**

- Full support for Qwen Image LoRA training.
- Qwen2.5-VL based image captioning.
- Intuitive GUI for training configuration with batch processing capabilities.
""",
    ),
]


def version_history_tab(headless=False, config=None):
    """
    Create the Version History / Changelog tab.

    Every release lives in its own accordion so users can quickly scan the
    version list and expand only the releases they care about.
    """
    with gr.Column():
        with gr.Row(equal_height=True):
            with gr.Column(scale=5):
                gr.Markdown("## 📜 Version History / Changelog")
            with gr.Column(scale=1):
                toggle_sections_btn = gr.Button(
                    value="Open All Sections",
                    variant="secondary",
                    size="lg",
                    elem_id="toggle-all-changelog-btn",
                    elem_classes=["mbtn", "mbtn-indigo"],
                )
                sections_state = gr.State(value="closed")
        gr.Markdown(
            """
Complete release history of **SECourses Musubi Trainer** — newest release first.
Click any version below to expand its full changelog.

**Latest zip file, tutorials and support:** [https://www.patreon.com/posts/137551634](https://www.patreon.com/posts/137551634)
"""
        )

        accordions = []
        for index, (title, body) in enumerate(CHANGELOG_ENTRIES):
            with gr.Accordion(title, open=(index == 0)) as section_accordion:
                gr.Markdown(body)
            accordions.append(section_accordion)

        def toggle_all_sections(current_state):
            if current_state == "closed":
                new_state = "open"
                new_text = "Close All Sections"
                accordion_states = [gr.Accordion(open=True) for _ in accordions]
            else:
                new_state = "closed"
                new_text = "Open All Sections"
                accordion_states = [gr.Accordion(open=False) for _ in accordions]
            return [new_state, gr.Button(value=new_text)] + accordion_states

        toggle_sections_btn.click(
            toggle_all_sections,
            inputs=[sections_state],
            outputs=[sections_state, toggle_sections_btn] + accordions,
            show_progress=False,
        )
