## AI Trainer Guardrails

Use this checklist whenever adding a new trainer tab or training flow. Each guardrail below documents a mistake already made once in this codebase (and fixed) — they are easy to reintroduce when copy-pasting an existing `*_lora_gui.py` as the starting point for a new one, because the bug only shows up later, when a user reloads a saved/failed run.

---

## Guardrail 1: Logging paths

### Rule

- Never write `logging_dir = ""` into a runtime training TOML.
- Never write root-like logging paths such as `/`, `\`, `F:/`, or `C:/`.
- If logging is disabled, omit both `logging_dir` and `log_with` from the runtime TOML.
- If logging is enabled by UI fields, debug mode, or extra CLI args, default the base logging path to `output_dir/logs`.
- Let the backend create the final timestamped run folder under that base path.

### Why this exists

Empty-string `logging_dir` is treated by the backend as a real path. It gets a timestamp appended and turns into a root-level path:

- Linux: `/20260325100338`
- Windows: `F:\20260325050433`

That causes permission errors on Linux and misplaced TensorBoard folders on Windows.

### Required implementation pattern

- Route new runtime config generation through `musubi_tuner_gui/common_gui.py::SaveConfigFileToRun`.
- Keep `_normalize_logging_fields_for_run_config()` in the path for all new trainers.
- Keep backend protection in `musubi-tuner/src/musubi_tuner/hv_train.py` and `musubi-tuner/src/musubi_tuner/hv_train_network.py` so old/bad configs are still safe.

### Regression check

Before finishing a new trainer:

- Verify disabled logging produces no `logging_dir` and no `log_with` in the generated runtime TOML.
- Verify enabled TensorBoard logging resolves to `output_dir/logs/...`, not a filesystem root path.

---

## Guardrail 2: Training-mode round-trip (LoRA vs. Full Fine-Tuning)

Applies to any trainer that offers both a LoRA mode and a Full Fine-Tuning / DreamBooth mode (currently: FLUX, FLUX.2, FLUX Klein, Qwen Image, Qwen-Image 2.1, HiDream-O1, Z-Image, Ideogram 4 / 4.6, Krea 2, MOSS-Image, FIBO 2.0, Anima, LTX 2.3 / 2.5, Kandinsky 6, MiniMax H3, MiniMax H3 Image). Skip this guardrail only if the new trainer is LoRA-only (like ERNIE-Image, Mage-Flow, FLUX.3 Klein, Kandinsky S2V) or has its full-finetune mode fully disabled in the UI (like Wan currently does).

### Rule

- The runtime TOML written to `output_dir` (via `SaveConfigFileToRun`) must include `training_mode`, in addition to correctly omitting `network_module` (and the rest of the LoRA-only keys) for full-finetune runs.
- The "Load"/"Open" config loader must not just do "if key present in file use it, else keep whatever the GUI currently shows" for `training_mode`. That fallback is exactly the bug: it silently trusts stale on-screen state instead of the file being loaded.

### Why this exists

A full-finetune run's runtime TOML correctly omits `network_module` (the backend's `--network_module` default is `None`, which means "full fine-tune the base model" — see `musubi-tuner/src/musubi_tuner/training/parser_common.py`). It used to *also* omit `training_mode`, since that's a GUI-only bookkeeping field with no backend meaning. That combination is the trap: if that run failed and the user reloaded the exact TOML it wrote (to inspect it or retry), the loader had no signal that it had been a full-finetune run. The mode selector silently fell back to "LoRA Training," and clicking Start Training launched a LoRA run instead of resuming the fine-tune — with no error, no warning, nothing on screen indicating anything was wrong.

### Required implementation pattern

Use the shared helpers in `musubi_tuner_gui/full_finetune_gui.py` — do not hand-roll this per trainer:

- `TRAINING_MODE_CHOICES`, `LORA_TRAINING_MODE`, `FULL_FINE_TUNING_MODE` — use these as your Radio's `choices=` when possible. If your trainer needs its own label (e.g. Qwen Image and Z-Image use `"DreamBooth Fine-Tuning"` instead of the canonical `"Full Fine-Tuning"`), that's fine — `normalize_training_mode()` / `is_full_fine_tuning()` accept both via an alias table, but you must tell the load-side helper about your label (see below).
- **Write side**: build your `SaveConfigFileToRun(..., exclusion=...)` list by calling `training_mode_runtime_exclusions(training_mode)` and folding its result in. Do **not** additionally hardcode `"training_mode"` into your own exclusion list — it's deliberately *not* in what that helper returns, specifically so it round-trips. (Persisting it is safe: the backend's `read_config_from_file` merges unknown TOML keys into an `argparse.Namespace` and never uses them — see `musubi-tuner/src/musubi_tuner/training/parser_common.py::read_config_from_file`.)
- **Load side**: in your `open_*_configuration()` function's per-key loop, special-case `training_mode` to resolve via `infer_training_mode_from_loaded_config(data, full_mode_label=<your Radio's actual full-finetune choice string>)` instead of the generic "in data ? file value : current UI value" branch. Pass `full_mode_label=` whenever your Radio doesn't use the canonical `"Full Fine-Tuning"` string. This one call handles three cases correctly: the modern case (`training_mode` present in the file), the legacy/broken case (`training_mode` absent, infers full-finetune from `network_module` also being absent), and the ordinary LoRA case (`training_mode` absent but `network_module` present).
- **Panel visibility**: if a `training_mode.change()` handler shows/hides accordions (e.g. "LoRA Settings" vs "Full Fine-Tuning Settings"), also chain the *same* sync function via `.then()` off both the Open and Load button `.click()` events, reading the now-updated `training_mode` component as input. Gradio does **not** re-fire `.change()` for a component whose value was set programmatically as part of another event's output tuple — see `flux_lora_gui.py`, `flux2_lora_gui.py`, and `modern_image_lora_gui.py` for the established `.then()` pattern.
- **Gotcha — keep the `.then()` sync function narrowly scoped to visibility.** If your `training_mode.change()` handler *also* recomputes some other component's value (e.g. `modern_image_lora_gui.py`'s `blocks_to_swap`, whose allowed maximum shrinks by 1 for Ideogram in full-finetune mode), do **not** reuse that same function for the Load/Open `.then()` chain. Doing so was tried and reverted: a value from the parent Load event and a bound from the `.then()` follow-up can validate against each other in the wrong order across the two server round-trips, producing a spurious `gradio.exceptions.Error: 'Value N is greater than maximum value M.'` that has nothing to do with the actual bug being fixed. Write a second, minimal function that returns only the accordion visibility updates (see `modern_image_lora_gui.py::sync_training_mode_visibility` vs. `toggle_training_mode`) and wire the full one only to the direct `.change()` handler.

### Regression check

Before finishing a new trainer with a LoRA/Full-Fine-Tuning toggle:

- Start (or use "Print Command" to preview) a Full Fine-Tuning run. Confirm the written runtime TOML contains `training_mode` and does **not** contain `network_module`.
- Take that exact TOML, reload it via the "Load" button, and confirm the mode selector shows Full Fine-Tuning again — not LoRA.
- Hand-edit a copy of that TOML to delete the `training_mode` line (simulating a file saved by a pre-fix version, or any other trainer that predates this pattern) and reload it. It must still resolve to Full Fine-Tuning, inferred from the missing `network_module`.
- Do the mirror check: reload an ordinary LoRA runtime TOML (has `network_module`, no `training_mode`) while the GUI currently shows Full Fine-Tuning, and confirm it correctly switches back to LoRA.
- If mode drives panel visibility, confirm the correct panel is visible after Load/Open, not just after manually clicking the mode radio — and confirm no numeric-bounds error appears in the process (see the gotcha above).

---

## Guardrail 3: Attention-mode resolution ("flash_auto") for new architectures

### Rule

- Any new backend model whose attention routes through `musubi-tuner/src/musubi_tuner/modules/attention.py` must accept the attention mode string `"flash_auto"` in whatever `attn_mode` validation it performs.
- Never validate `attn_mode` against only the upstream set `{"torch", "sdpa", "flash", "flash3", "sageattn", "xformers"}`.

### Why this exists

This fork's `trainer_base.py` resolves the `--sdpa` flag through `resolve_sdpa_backend()`, which returns the fork-specific mode `"flash_auto"` on machines where PyTorch's native flash SDPA is unavailable but the external FlashAttention package passes a forward+backward probe (a common Windows configuration). Upstream models validate `attn_mode` against a closed set that does not contain it. The MiniMax H3 tab shipped with `--sdpa` as its default attention and the very first training launch crashed at transformer load with `ValueError: Unsupported MiniMax-H3 attention mode: flash_auto` — after latent and text-encoder caching had already run for minutes. Nothing in the GUI-level tests catches this because the failure happens inside the backend model constructor on a real launch.

### Required implementation pattern

- When merging a new architecture from upstream, grep its model file for `attn_mode not in` and extend the accepted set with `"flash_auto"` (see `minimax_h3/model.py`). The shared `modules.attention` dispatch already implements the runtime behavior; only the closed-set validation needs the extra member.
- Keep the regression test in `musubi-tuner/tests/test_attention_backend_selection.py` (`test_minimax_h3_model_accepts_resolved_flash_auto_mode`) and add an equivalent one for each new architecture.

### Regression check

Before finishing a new trainer: run a real "Start Training" (or at minimum construct the model with `attn_mode="flash_auto"`) on a machine where `resolve_sdpa_backend()` returns `"flash_auto"`, not just `pytest` — the crash only appears at real transformer load time.

Applies to every architecture added in V35 as well: Qwen-Image 2.1 (`qwen_image_21_model.segmented_attention`) and Mage-Flow (`mage_flow/attention.packed_attention`, `MageFlow.set_attention_backend`) shipped with their own attention dispatchers that raised on `flash_auto`; both now resolve it per call with `resolve_automatic_flash_mode` / `external_flash_supports_inputs`, and `test_attention_backend_selection.py` covers Qwen-Image 2.1. Kandinsky 6 ignores `attn_mode` (its bundled engine is SDPA-only), ERNIE-Image routes through `modules.attention`.

---

## Guardrail 4: Fork compile residency selectors on new trainers

### Rule

- Every `model_utils.compile_transformer(...)` call in a `*_train_network.py` must pass `offloaders=[...]` (one entry per compiled block container: the container's block-swap offloader, or `None`).

### Why this exists

The fork's compile path decides which blocks stay resident (and therefore compiled with their Linears) from the offloaders. Upstream trainers do not pass them; merged as-is, Qwen-Image 2.1, Kandinsky 6, ERNIE-Image and Mage-Flow compiled every block as if resident. `tests/test_torch_compile_toolchain.py::ResidentBlockCompileTests::test_every_training_compile_call_site_supplies_residency_selectors` fails for any new call site without it.

### Required implementation pattern

`offloaders=[model.offloader if self.blocks_to_swap > 0 else None]` for a single swapped container; `None` entries for containers that are never swapped (e.g. Kandinsky 6 `[None, None, transformer.offloader]`). Update fake `compile_transformer` stubs in merged tests to accept `offloaders=None`.

### Regression check

Run the backend suite after every upstream/fork merge; the residency-selector test lists the offending `file:line`.

---

## Guardrail 5: Debug-mode logging goes through `log_with`, never a bare CLI flag

### Rule

- When the Advanced → Debug Mode dropdown selects "Enable Logging (TensorBoard/WandB/All)", set the `log_with` parameter **before** `SaveConfigFileToRun` runs and do not append `--log_with` to the command line.

### Why this exists

`debug_mode` is a GUI-only key excluded from the runtime TOML before logging normalization, so the old pattern (append `--log_with tensorboard` to the CLI) reached the backend without a `logging_dir` and failed with "logging_dir is required when log_with is tensorboard" — after caching had already run. Found in the Ideogram 4 / Krea 2 module during the V35 review; `image_models_gui.py` and `modern_image_lora_gui.py` now map it into `log_with` so `_normalize_logging_fields_for_run_config` resolves `output_dir/logs`.

### Regression check

`tests/test_image_models_gui.py::test_debug_logging_resolves_logging_dir_under_output` (parametrized over every spec).

---

## Guardrail 6: Pin auxiliary assets to sources that still exist

### Rule

- Before shipping a model whose loader downloads tokenizer/processor/config assets from a Hugging Face repo, verify the repo is still public (`HfApi().model_info(repo)` with and without a token). If it was removed, point the loader at a verified official copy (compare git blob ids file by file) and pin the revision.

### Why this exists

`microsoft/Mage-Flow` and `microsoft/Lens` were deleted from the Hub after their releases. Mage-Flow's loader fetched its Qwen3-VL processor assets from `microsoft/Mage-Flow/text_encoder`; every file there was byte-identical to `Qwen/Qwen3-VL-4B-Instruct`, so the fork now loads them from Qwen's repo at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`. Lens (never officially released, assets only in the deleted Microsoft repo) was not integrated.

---

## Guardrail 7: Trainers that override `process_batch` must use the upstream loop

### Rule

- A `*_train_network.py` whose trainer overrides `process_batch()` (Kandinsky 6, MiniMax H3, FLUX.2 Self-Flow) must subclass `musubi_tuner.training.trainer_base.NetworkTrainer`, not the fork-extended `NetworkTrainer` re-exported by `hv_train_network`.

### Why this exists

The fork binds `trainer_ext.NetworkTrainer.train` to its own `training/training_loop.py`, which calls `call_dit()` directly and never calls `process_batch()`. Kandinsky 6 (AkaneTendo25 branch) feeds its audio latents/noise through `process_batch()`, so after the V35 merge every K6 run died on the first step with `KeyError: 'audio_latents'` — no unit test covered the real loop. MiniMax H3 already imported the upstream base and worked.

### Regression check

Run one real training step (the VRAM lab or a 2-step GUI run) for every newly merged trainer, not only the unit tests.

---

## Guardrail 8: `GUIConfig()` is an empty configuration

### Rule

- `GUIConfig()` (no path) must never read `./config.toml`. Tabs without a defaults file (`TAB_DEFAULT_FILES[...] = None`) get an empty config and fill their own architecture defaults.

### Why this exists

A legacy HunyuanVideo `config.toml` (foreign `C:/Users/.../mp_rank_00_model_states_fp8.safetensors` paths, flow shift 7, 960x544, "Use TOML File") sits in the app folder. `GUIConfig()` used to load it implicitly, so every V35 spec-driven tab started with those values and showed its downloaded models as missing. Test: `tests/test_image_models_gui.py::test_tabs_without_defaults_file_ignore_stray_config_toml`.

---

## Guardrail 9: Block-swap maximums are numbers that were trained with

### Rule

- A new tab's `max_blocks_to_swap` is `num_blocks - 2`. `num_blocks - 1` is allowed only for a model that is in `ONE_RESIDENT` of `musubi-tuner/tests/test_live_block_swap.py` and trained with it for real (Qwen Image: 59 of 60).
- A backward hook of a block swap gives away the place of a block that is *finished*. With one block on the GPU that is the block of the hook itself, not the one before it.

### Why this exists

Qwen Image (59 of 60 blocks) and Qwen-Image 2.1 (31 of 32) accepted `num_blocks - 1` and crashed in the backward recompute ("mat2 is on cpu"), as did Wan and HiDream-O1 in tests: `ModelOffloader` loaded a block in that block's own backward hook, after its recompute had needed it. Since V41.2 `_create_backward_hook_for_one_resident_block` evicts the finished block and loads the next one. It runs only when exactly one block stays on the GPU; every other count keeps its hooks.

### Regression check

`test_all_blocks_but_one_can_be_swapped`, `test_samples_between_steps_with_one_block_on_the_gpu`, `test_a_lora_on_the_last_blocks_only` (a block whose input has no gradient fires its hook *before* its backward pass) and `test_trained_blocks_with_one_block_on_the_gpu`, all in `musubi-tuner/tests/test_live_block_swap.py` (GPU).

---

## Guardrail 10: After an upstream merge, diff function signatures against upstream

### Rule

- After resolving merge conflicts, compare every function signature in `src/musubi_tuner` with `upstream/main` (AST walk over `git show upstream/main:<file>`); any parameter upstream has and the fork lost is a merge mistake until proven otherwise.
- Also compare the *methods* of classes the fork keeps its own copy of (the datasources in `dataset/image_video_dataset.py` vs upstream `dataset/datasources.py`): a method upstream added to its classes but missing from the fork's falls back to the base class, which may raise `NotImplementedError` only at run time.

### Why this exists

The fork's `save_text_encoder_output_cache_hidream_o1` (defined twice: `dataset/cache_io.py` and `dataset/image_video_dataset.py`) had lost upstream's `pixel_values` parameter while `hidream_o1_cache_text_encoder_outputs.py` passes it, so HiDream-O1 text caching failed for every dataset. The V35 check over 239 files found exactly this one gap. A second one only showed in the GPU preset lab: the fork's `VideoDirectoryDatasource` / `VideoJsonlDatasource` lacked upstream's `get_item_extras`, so MiniMax-H3 latent caching from a video folder raised `NotImplementedError` (test: `musubi-tuner/tests/test_video_datasource_item_extras.py`). `image_video_dataset.py` now re-exports the `cache_io` writer; test: `musubi-tuner/tests/test_hidream_o1_cache_contract.py`.
---

## Guardrail 11: Vendored transformers model code must follow transformers 5

### Rule

- Any model class copied from transformers into `musubi-tuner` (today: `hidream_o1/qwen3_vl_transformers.py`) must work with the pinned transformers 5.x. In particular a rotary embedding whose `rope_type` is `"default"` must not index `ROPE_INIT_FUNCTIONS["default"]` (removed in v5) and must expose `compute_default_rope_parameters`, which `PreTrainedModel._init_weights` calls.

### Why this exists

Upstream bumped to transformers 5.17 without touching HiDream-O1's vendored Qwen3-VL code, so every HiDream-O1 run failed while building the model (`KeyError: 'default'`, then `'NoneType' object is not callable` from the weight initializer). Test: `musubi-tuner/tests/test_hidream_o1_rope_transformers5.py` compares the inverse frequencies with transformers' own class. The next failure was `create_causal_mask(input_embeds=..., cache_position=...)`: v5 renamed the argument to `inputs_embeds` and dropped `cache_position`; `_create_causal_mask_compat` passes whichever the installed version accepts, and `tests/test_hidream_o1_text_forward_transformers5.py` runs a tiny forward + backward on the CPU.

The same v5 change broke LTX-2 text caching: transformers 5 stores Gemma 3 rotary buffers per layer type (`full_attention_inv_freq`, `sliding_attention_original_inv_freq`), which the single-file Gemma loader treated as missing weights. `base_encoder._materialize_meta_buffer` now rebuilds them from the per-layer RoPE parameters (test: `musubi-tuner/tests/test_ltx2_gemma_rope_transformers5.py`). After any transformers bump, run a fresh text-encoder caching pass for every model (the VRAM lab's cache measurements do this).
---

## Guardrail 12: Reference/control images that are enabled must exist

### Rule

- When a spec-driven tab generates its dataset TOML with reference/control images enabled (`use_control_images`: Qwen-Image 2.1 editing, Mage-Flow-Edit, HiDream-O1 i2i), every dataset folder must contain the control sub-folder; `create_dataset_config` raises a ValueError naming the folders that lack it.

### Why this exists

`generate_dataset_config_from_folders` silently leaves `control_directory` out when the sub-folder is missing, so a Mage-Flow-Edit run with an image-only dataset printed a clean workflow and wrote a dataset TOML without references; the edit run could only fail later, during caching or training. Test: `tests/test_image_models_gui.py::test_reference_images_enabled_without_control_folder_is_rejected`. Older tabs (FLUX.2, Qwen Image Edit) treat control images as optional on purpose and are not affected.

---

## Guardrail 13: Latent caches are not resolution-specific by name

### Rule

- Image latent cache files are named by the *source* image size (`img_1024x1024_<arch>.safetensors`), and training loads every `*_<arch>.safetensors` in its cache folder. A new latent cache writer must go through `save_latent_cache_common` (it records `bucket_size` in the metadata, which `--skip_existing` compares in `cache_latents.latent_cache_matches_bucket`); a new video dataset must keep `VideoDataset.drop_stale_video_caches` in its training path.
- Measurement tooling must give each resolution / frame count its own cache folder (the VRAM lab uses `cache_dir_lab_<W>x<H>[_f<frames>]`).

### Why this exists

`--skip_existing` only tested that the file existed, so after a resolution change the old latents were reused silently: the V35 preset lab's 768 px and 512 px candidates trained on 1328 px / 1024 px latents, and Kandinsky 6 runs at 512x288 also trained on 864x480 clips left in the same folder. Users hit the same trap by applying a preset with another resolution to a dataset cached earlier. Tests: `musubi-tuner/tests/test_cache_latents_bucket_check.py`, `musubi-tuner/tests/test_video_stale_cache_filter.py`.

---

## Guardrail 14: Block-swap maxima follow the backend's offloader mode

### Rule

- A tab's `blocks_to_swap` limit must be the one the backend asserts for the selected mode, not one number per model. Ideogram 4 keeps 2 of its 34 blocks resident when gradients flow through swapped blocks (LoRA with standard swap, full fine-tuning) and 1 with H2D-only streaming, so 33 needs `block_swap_h2d_only`; `modern_image_lora_gui` validates this. FLUX.2 maps `blocks_to_swap` to a double/single split (`Flux2.split_blocks_to_swap`): the maxima are FLUX.2 dev 30, Klein 9B 18, Klein 4B 13.
- LTX 2.3 LoRA with the standard block swap must not swap exactly 1 block: that swap pair races the full-block unload hook and corrupts the weights (the tab rejects it, the lab job skips it with `skip_swaps`). Do not relax that check without a loss comparison over several epochs.
- When adding a model, read its `enable_block_swap` assertion for every offloader mode (standard, H2D-only, forward-only) and give the VRAM lab job a per-candidate `max_swap` (and `skip_swaps`) where the modes differ.

### Why this exists

The Ideogram 4 tab accepted 33 for every LoRA run, so 33 without H2D-only streaming failed at start-up with the backend's assertion; the V35 preset lab hit it on every activation-offload candidate and lost the 12 GB and lower Ideogram tiers until the job capped those candidates at 32. FLUX.2's proportional split stopped Klein 9B at 16 (6 double + 18 single blocks) although 6 + 22 can be swapped, leaving about 1.7 GB of BF16 weights on the GPU that low tiers could not shed. With one swapped block, LTX 2.3 LoRA trained normally for four steps and then sat at a loss of ~1.8 instead of ~0.3 (one run stopped with a CUDA device-side assert); 2, 4 and 10-26 swapped blocks reproduced the reference losses exactly. Tests: `tests/test_full_finetune_gui.py::test_ideogram_lora_swaps_its_33rd_block_only_with_h2d_streaming`, `tests/test_ltx2_gui.py::TestValidation::test_lora_rejects_exactly_one_swapped_block`, `musubi-tuner/tests/test_flux2_block_swap_split.py`.

---

## Guardrail 15: Runtime TOML values reach the backend unconverted

### Rule

- `read_config_from_file` builds the argparse namespace straight from the TOML, so no argparse `type=` runs on it. Write every value in the type the backend uses: `nargs="*"` options as lists (`base_weights`, `base_weights_multiplier`; `SaveConfigFileToRun` does this), float options keep their fractions (`network_alpha`: use `common_gui.number_keeping_fraction`, never an int-coercion list), and `lr_warmup_steps` / `lr_decay_steps` through `common_gui.steps_or_ratio` (the schedulers treat any float as a fraction of the total steps, so `100.0` must be written as `100`).
- Write TOML only with `toml.dump` / `toml.dumps` inside the `musubi_tuner_gui` package, whose `__init__.py` installs `toml_compat` (a correct string writer, and reading of files the old writer broke). Never format TOML text by hand. A script outside the package that writes TOML must call `musubi_tuner_gui.toml_compat.install()` first.

### Why this exists

A single base-weights path reached the backend as a string, which it read character by character. LTX 2.3 and MiniMax H3 put `network_alpha` and the warmup / decay steps in their int lists, so alpha 0.5 became 0 (which the LoRA module reads as alpha = rank) and a 10% warmup became none. toml 0.10.2 writes strings through `repr` and then rewrites `\x`, which un-escapes the backslashes of any string that contains a backslash followed by `x`. Any Windows path with a folder or file name starting with "x" (`C:\Users\xavier\...`) was saved as invalid TOML: presets no longer loaded, and the trainer could not read its runtime or dataset TOML. Tests: `tests/test_runtime_toml_types.py`, `tests/test_toml_compat.py` (checked with the strict stdlib `tomllib` as well), `tests/test_ltx2_gui.py::TestValidation::test_fractional_alpha_and_warmup_ratio_survive`, `tests/test_minimax_h3_gui.py::test_runtime_toml_keeps_fractional_alpha_and_warmup_ratio`.

---

## Guardrail 16: kohya sd-scripts (FLUX.1 / SDXL backend) keeps its transformers 5 shims

### Rule

- `sd-scripts/` (kohya premium fork) must build every `CLIPTextModel` through `library/transformers_compat.clip_text_model_from_config` (FLUX CLIP-L in `flux_utils.load_clip_l`, SDXL text encoder 1 in `sdxl_model_util`, SD1/2 in `model_util`), keep the `CLIPFeatureExtractor` import fallback in the two lpw pipelines, and keep `strategy_base._ensure_sentencepiece_proto_compat()`. Re-apply them after pulling a newer sd-scripts (local branch `transformers5-compat`).

### Why this exists

transformers 5 flattened `CLIPTextModel` (no `text_model` sub-module, keys without `text_model.`): `load_state_dict(strict=False, assign=True)` then loads nothing and FLUX CLIP-L stays on the meta device, SDXL's strict loader raises, `text_encoder1.text_model...` in `sdxl_train.py` fails and LoRA / SDXL checkpoint key names change. `google/t5-v1_1-xxl` only ships `spiece.model`; transformers 5 converts it with sentencepiece's pb2, which needs protobuf >= 3.20 while the trainer pins 3.19 (`descript-audiotools`), so every FLUX.1 T5 tokenizer load fails. The same protobuf limitation affects musubi-tuner's own `T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")` (FLUX.1 Kontext).

### Regression check

`tests/test_kohya_backend.py::test_runtime_tomls_pass_sd_scripts_setup_on_cpu` runs the real sd-scripts setup (tokenizers included) for FLUX.1 / SDXL LoRA and fine-tuning on the CPU. After an sd-scripts or transformers bump, also compare CLIP-L / T5 tokens and CLIP-L outputs with an environment running the previous version (the port check matched transformers 4.54.1 exactly).

---

## Guardrail 17: A setting that changes another setting needs a unified link

### Rule

- When a trainer tab sets one setting's value from another in a Gradio event (`.change` / `.input` / `.blur` writing to a different component, or rounding the field itself), add the same rule as a `Link` in `musubi_tuner_gui/unified/links.py`. The unified UI reuses the tab's load, save and train functions but never its events.
- A rule whose trigger the unified registry fixes per model (`ModelEntry.fixed`, e.g. Mage-Flow Edit's `is_edit`) or sets by default (`default_overrides`, e.g. Wan 2.2's `task`) must run at load time: mark the link `on_load`.
- A model-file switch between variants must never leave the other variant's checkpoint selected: clear the path when the target file is missing.

### Why this exists

The unified UI shipped without any of these couplings. Choosing HiDream-O1 "dev" kept the full checkpoint and the full model's noise schedule (the trainer accepts either file, so nothing failed); Mage-Flow Edit without a preset trained the text-to-image checkpoint; turning Wan's FP8 Base on left FP8 Scaled off (a plain FP8 cast), and turning it off after a Wan 2.2 preset hit the backend's `fp8_scaled requires fp8_base` assertion through a hidden setting; Wan 2.2 lost its resident-blocks-only compile default. Tests: `tests/test_unified_links.py` (every link's keys exist in its trainer, load-time and edit-time behaviour).

## Guardrail 18: DoRA files stay input-axis, and conversions keep each module's scale with it

### Rule

- DoRA (`network_args` `use_dora=True`; the unified UI's Adapter Type) is the input-axis form: `<module>.dora_scale` of shape `(1, in)` (`(1, in, 1, ...)` for convolutions), saved in fp32. Musubi's `DoRAInputModule` (`networks/lora.py`) and sd-scripts' `networks/dora.py` share the math in `musubi_tuner/networks/lora_shared.py`.
- A converter or key map may rename a DoRA module but never fuse modules that carry their own `dora_scale` (Z-Image `to_q` / `to_k` / `to_v`, Qwen-Image 2.1 `gate_layer` / `proj`): each magnitude belongs to its own module's column norms. ComfyUI decomposes a sliced target (fused qkv / gate_up loaded with an offset) on that slice alone, which matches separate modules exactly; a fused LoRA with one scale does not.
- A new base-weight format (quantization, packing, rotation) must be readable by `DoRABaseWeight` in the original basis; its one-time check against the layer's own output must pass (`tests/test_dora_input_axis.py`).
- A DoRA magnitude belongs to one base model's column norms. Training that shares a network between several base models (Wan 2.2 high + low noise experts, swapped in with `load_state_dict(assign=True)`) keeps one magnitude per expert: `LoRANetwork.enable_dora_experts` adds them (`dora_scale` is expert 0, the low-noise model), the trainer's `on_network_applied` hook initializes each expert's from its own weights and every swap selects that expert's (`set_dora_expert`, between steps, never in a traced forward), and each save writes one file per expert (`<name>.safetensors`, `<name>_high_noise.safetensors`; the save-last-N cleanup and the Hugging Face upload follow `dora_expert_files`). Never save shared magnitudes for two base models: ComfyUI applies a file's `dora_scale` as absolute magnitudes. A replaced base weight re-reads its cached column norms (`DoRAInputModule._dora_base_norm_sq`).
- A DoRA (or LoRA) forward sets no attributes while `torch.compile` traces it. Dynamo refuses side effects inside an activation-checkpointed region and then runs that block eagerly for the rest of the run, without an error: Z-Image DoRA trained at 2.27 s/step instead of 1.46. Per-call values go through arguments (`_add_lora_output(x, org_forwarded, down_factor)`), caches are stored only when `torch.compiler.is_compiling()` is false, and one-time work runs before the compiled blocks (`run_dora_base_checks`, a forward pre-hook of the model; one layer per storage format checks the others).
- Base weights merged before the network is created (`--base_weights`, the Z-Image Turbo training adapter) are part of the base whose column norms DoRA learns, so a training-only adapter leaves its share in the saved magnitudes. Check its size before adding such an adapter: the Turbo adapter changes the column norms by 0.01% on average (fused q / k / v 0.001%, at most 2.7% in a few adaLN columns). The Qwen-Image 2.1 Turbo and Krea 2 Turbo adapters (ostris, V39) change them by 0.0037% / 0.0029% on average, at most 1.0% / 1.48% in a few last-block columns (`dont_upload/vram_lab/turbo_adapter_colnorm.py`); their training samples leave the adapter out (`--base_weights_sample_multiplier 0`), exact for LoRA and, for DoRA, off by the adapter's share of the norms.

### Why this exists

ComfyUI picks the DoRA axis from the `dora_scale` shape, and its output-axis branch divides by the norm of the base weight, not of the merged weight: PEFT-style magnitudes (`lora_magnitude_vector`, the old musubi default) only load approximately and needed base weights to convert. The input-axis branch is exact, as in Forge and A1111. Z-Image's converter fused q, k and v into one LoRA for ComfyUI, which would have mixed three separately trained magnitudes into one. ConvRot INT8 stores weights in a rotated basis; reading them unrotated gives wrong column norms with no error.

### Regression check

`musubi-tuner/tests/test_dora_input_axis.py` (dense definition, ComfyUI's own `weight_decompose`, fp8 / ConvRot bases, block swap, compiled checkpointed blocks with `fullgraph=True`, save and load, the generation scripts' merge) and `tests/test_kohya_dora.py`; `dont_upload/vram_lab/comfy_dora_check.py` loads a trained file with ComfyUI's code and lists every key it would skip.

## Guardrail 19: Padded text encodings pass the reference's position ids

### Rule

- A text encoder whose padded positions reach the DiT (no text mask, or a suffix after the padding) passes `position_ids` explicitly, computed the way the model's reference environment did. Qwen3-VL text-only input: transformers 4.57 derived them from the attention mask with the pads at rotary position 1 (`(mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)`); transformers 5 puts the pads at 0.

### Why this exists

FLUX.3 Klein conditions on every token of its 80-token-multiple context, pads included, and BFL's reference pins transformers 4.57 (ComfyUI's `Flux3Qwen3VL` reproduces it). With transformers 5's default positions the real tokens' states were identical but the pad states differed by up to 67, silently changing the condition of every caption. Krea 2 hit the same change through its suffix after the padding (`krea2_encoder.py` passes the positions explicitly).

### Regression check

Compare the cached context with the reference recipe at the real and the pad positions separately (`flux3_utils.tokenize_prompt`, `tests/test_flux3_klein.py::test_tokenization_pads_to_multiples_of_80_with_pads_at_position_one`); after a transformers upgrade re-run the comparison for every model whose DiT reads pad states.

## Guardrail 20: Runtime TOML keys are the trainer's argparse dests

### Rule

- A setting the trainer must read goes into the runtime TOML under its argparse `dest`. The trainers load that file with `parser.parse_args(namespace=Namespace(**toml))`, which fills only dests: a key named after another option string of the action (`ltx2_mode` for `--ltx2_mode` / `--ltx_mode` with `dest="ltx_mode"`, `no_convert_to_comfy` for a `store_false` into `convert_to_comfy`) is ignored without an error, and the dest keeps its default.
- A GUI key that is such an alias keeps its name (presets, Load / Save) and is written once more under the dest, with the action's meaning (a `store_false` alias inverts: `convert_to_comfy = not no_convert_to_comfy`); for LTX in `ltx2_lora_gui._run_config_parameters`.

### Why this exists

The LTX tab wrote `ltx2_mode` and the trainers read `ltx_mode`, so every LTX 2.3 (and 2.5) Audio and Audio + Video run trained the video-only transformer on the video latents, with the audio caches written and never used: the LTX 2.5 audio + video library check found it on 2026-10-24 ("LTX-2 model variant: video-only", losses equal to the video run's). Skip ComfyUI export and Keep only ComfyUI file were ignored the same way. The schema's `arg_types` is keyed by dest, so the runtime-TOML type test had taken these keys for GUI-only bookkeeping.

### Regression check

`tools/generate_unified_schema.py` records every GUI key that is an option alias in the schema's `arg_aliases` (`schema.arg_alias_dest`); `tests/test_unified_runtime_toml.py::test_runtime_toml_has_the_trainer_types_and_clean_paths` fails for an alias key whose dest the runtime TOML lacks, and `tests/test_ltx25_gui.py::TestTrainerReadsTheRunToml` parses the LTX run TOML with the trainers' own parsers (`ltx_mode`, `convert_to_comfy`, `save_original_lora`).

## Guardrail 21: Every dataset class takes every field of its dataset params

### Rule

- `config_utils.generate_dataset_group_by_blueprint` builds each dataset with `dataset_class(**asdict(params))`, so a field added to `BaseDatasetParams` (or to `ImageDatasetParams` / `VideoDatasetParams` / `AudioDatasetParams`) must be a parameter of `ImageDataset`, `VideoDataset` and the fork-only `AudioDataset`, passed on to `BaseDataset` where it is shared. Check the fork-only classes after every upstream merge that touches the dataset params.

### Why this exists

The V35 merge of upstream #1088 (corrupted-cache handling, fork e8b47958) added `skip_corrupted_cache` to `BaseDatasetParams` and to the upstream classes; `AudioDataset` was not changed, so every LTX Audio run (and any LTX run with audio clips) stopped at latent caching with `AudioDataset.__init__() got an unexpected keyword argument 'skip_corrupted_cache'` until V38. No test built an audio dataset from a dataset config.

### Regression check

`musubi-tuner/tests/test_ltx2_mixed_audio_cache.py::test_every_dataset_class_takes_every_field_of_its_config_params` (each params dataclass against its class's `__init__`) and `::test_audio_dataset_builds_from_a_dataset_config` (the blueprint path the caching scripts use).

## Guardrail 22: Shipped presets name model files Training_Models_*/...

### Rule

- A shipped preset names every model file relative to the install folder (`Training_Models_LTX_2_5/ltx-2.5-22b-dev-transformer-bf16.safetensors`), the folder `Download_Train_Models.py` saves that bundle to, never by the path of the machine it was measured on (`G:/SECourses_Musubi_Trainer_v29/...`, `/home/Ubuntu/...`). The VRAM lab writes them that way (`autotune.write_preset`, and `fix_headers.py` after every pull, both through `dont_upload/vram_lab/preset_paths.py`).
- A model path that does not exist as written is resolved to this install's file wherever the app hands it to a trainer: on load (`common_gui.resolve_portable_model_value`) and at Start / Print Command (`unified/backends._local_model_files`; the trainers run from the app folder, where a `Training_Models_*/...` path is not found). The Model Files status (`workspace._model_file_exists`) reads paths the same way.
- `Download_Train_Models.py` makes each bundle's folder next to itself (`SCRIPT_DIR`), not in the console's current folder; an explicit `--dir` is taken from the current folder like any command-line path.

### Why this exists

On 2026-10-25 a user reported models going to a G: drive. 315 shipped presets carried the lab machines' paths, so a fresh install showed `G:/SECourses_Musubi_Trainer_v29/Training_Models_X/...` before its models were downloaded. ⬇️ Download put the files in the user's own install, but the fields kept the G: path: the status stayed "not found" and Start would have looked on G:. The standalone downloader also saved into whatever folder the console was in.

### Regression check

`tests/test_shipped_presets.py::test_no_shipped_preset_names_a_machine_specific_model_path` (every preset under `Training_Presets`), `tests/test_portable_model_paths.py::test_start_uses_this_installs_files_for_a_presets_paths` and `::test_model_files_status_finds_a_foreign_path_in_this_install`, and `tests/test_unified_app.py::test_the_downloader_saves_next_to_itself_wherever_it_is_started`.

## Guardrail 23: Quantized Linears and per-block code stay compile-friendly

### Rule

- A quantized Linear's patched forward calls a `torch.library` custom op (fake implementation, registered backward, the backward an op too), never a `torch.autograd.Function` around Triton launches. Excluding Linears from `torch.compile` (`disable_linear`) is for block swap only.
- Per-block code (attention, modulation) reads no tensor values (`.item()`, `torch.all(...)` in an `if`): compute the Python ints once per model forward (`modules/attention.py` `AttentionParams.seqlens`, `uniform_seqlen`).

### Why this exists

The ConvRot INT8 Linear was an `autograd.Function`, which broke every compiled block at every INT8 Linear, so MOSS-Image, MiniMax H3, Kandinsky 6 and Krea 2 excluded those Linears and `--compile` did nothing for INT8 training. As a custom op (kohya-ss sd-scripts a4aaa20, ported in V39) the blocks compile whole: MOSS-Image INT8 with Compile 3.8 -> 2.5 s/step, Krea 2 INT8 5.9-6.4 -> 4.7 on an RTX A6000. `attention()`'s `torch.all(seqlens == seqlens[0])` / `.item()` broke each compiled block two to three times per call.

### Regression check

`musubi-tuner/tests/test_convrot_int8_custom_op.py::test_compiled_block_with_patched_linear_has_no_graph_breaks` and `::test_compiled_block_aot_eager_matches_eager_forward_and_backward`, `tests/test_attention_compile_graph_breaks.py::test_attention_has_no_graph_breaks`, and `tests/test_minimax_h3_training.py` (the trainer compiles INT8 Linears).

## Guardrail 24: Base weights merge in the load that quantizes

### Rule

- A trainer that quantizes the DiT while loading (scaled FP8, ConvRot INT8) merges `--base_weights` in that load (`load_safetensors_with_lora_and_fp8` with the LoRA weight hook) and sets `_base_weights_merged_at_load`, so the training loop's post-load merge is skipped.
- Every module of a base-weights file must match a layer of the DiT (keys converted to the trainer's names first); the load-time merge alone only warns about unused keys.
- A file that is already INT8 cannot take the merge: there the adapter runs as a frozen network beside the layers (`training/base_weights_sampling.LiveBaseWeights`), on in training and off in samples.

### Why this exists

Krea 2 merged `--base_weights` after loading, into FP8 weights with separate scales or into ConvRot INT8 values in the rotated basis: the delta would have landed unscaled or in the wrong basis. No run used base weights on Krea 2 before V39; the Krea 2 Turbo training adapter is the first. Qwen-Image 2.1 merged at load already but passed the adapter's ai-toolkit keys unconverted, so nothing would have merged (one warning).

### Regression check

`musubi-tuner/tests/test_turbo_training_adapters.py` (key conversion, the layer-match check, samples without the merged adapter), `tests/test_turbo_edit_variants_gui.py`, and a smoke with `--base_weights` on an FP8 or INT8 base.

## Guardrail 25: Every swapped block has one tensor layout

### Rule

- Block swap (classic, H2D-only streaming and the Trainable Block-Swap Ring) copies every swapped block through buffers of one layout. A model whose blocks differ swaps a common unit and keeps the extra modules on the GPU (FIBO 2.0: each swapped block moves without its cross-attention, which stays resident, and the forward runs the block through that unit so the offloader's hooks fire), or makes every block alike while block swap is on (Anima INT8: every block quantized, though the published file keeps blocks 0, 1 and 27 in BF16).

### Why this exists

FIBO 2.0's five cross-attention blocks carry extra weights: full fine-tuning stopped with "block 23 is incompatible with the trainable ring layout", and LoRA with classic, H2D-only and INT8 swap then failed with "mat2 is on cpu" in the backward pass. Anima INT8 with block swap failed on its mixed BF16 / INT8 blocks.

### Regression check

`musubi-tuner/tests/test_fibo2.py::test_block_swap_moves_units_of_one_layout` and `::test_a_swap_unit_runs_its_block_so_backward_hooks_fire`, `tests/test_anima.py::test_block_swap_gets_one_int8_layout_for_every_block`; a real step with block swap on every new model (Guardrail 7).

## Guardrail 26: Control images that mean two things say which

### Rule

- A model whose control images can mean two things (MOSS-Image: the colour / depth control-adapter maps, or edit references) tells the dataset which: `control_resolution` (written for edit cards, `ImageArchSpec.references_keep_framing`) selects the edit rule, any number of references per image; without it the adapter's fixed count applies (exactly two maps).

### Why this exists

The per-architecture control count refused every MOSS-Image edit dataset ("Not enough control images ... expected 2") until `control_resolution` selected the edit rule.

### Regression check

`musubi-tuner/tests/test_moss_image_edit.py::test_an_edit_dataset_takes_any_number_of_references`.

## Guardrail 27: A model whose loader renames layers needs a merge rule

### Rule

- The 🧬 Model Merger maps a LoRA layer `lora_unet_<module path>` to the checkpoint tensor `<prefix><module path>.weight`. When a new model's loader renames, splits or fuses checkpoint tensors before `load_state_dict` (a `WeightTransformHooks` split hook, a `split_fused_qkv`, a prefix strip it does not share with the others, a wrapper module such as LTX's `LTX2Wrapper.model`), add the inverse as a rule in `musubi_tuner_gui/model_merge/arch.py` (`fused_rows_rule`, `alias_rule` or a function like `ltx_rule`).
- Group LoRA-output layers by their whole target (tensors and rows), never by tensor name: q / k / v on one fused tensor are three layers.

### Why this exists

The first real-file check refused every Z-Image LoRA (its 30 `attention.to_out.0` layers had no tensor: the loader renames `attention.out`), and merging two Qwen-Image 2.1 LoRAs into one dropped every `img_mlp.proj` layer because it shares the fused `img_mlp.gate_up` tensor with `img_mlp.gate_layer`. Without a rule the merger refuses the LoRA (unmatched layers) rather than merging wrongly, but users cannot merge that model at all.

### Regression check

`dont_upload/merge_system/verify_arch.py --script <x>_train_network --network-module <networks.lora_x> --dit <real checkpoint>` on the new model (the trainer's own loader and LoRA network are the reference); `tests/test_model_merge.py::test_lora_output_keeps_every_slice_of_a_fused_tensor`, `::test_z_image_renamed_layers_map_to_the_comfy_file`.

---

## Guardrail 28: Weights split from a fused tensor are separate Parameters

### Rule

- A loader that splits a fused checkpoint tensor (gate / up, q / k / v) into several model weights gives each part its own tensor (`clone()` the `chunk` / `split` results) when any trainer can update parameters in place during the backward pass (fused Adafactor, Automagic: full fine-tuning). `partial_checkpointing.apply` replaces trainable CUDA Parameters that are views of a larger tensor with their own `Parameter` objects (`separate_shared_parameters`) as a safety net; `.data = clone()` is not enough, because the version counter belongs to the Parameter.

### Why this exists

`load_state_dict(assign=True)` with `chunk` views made Qwen-Image 2.1's `img_mlp.gate_layer` and `img_mlp.proj` two views of one tensor sharing one version counter. With partial gradient checkpointing the fused Adafactor hook's in-place update of one half bumped the other's version in a block that had saved that weight in its forward, and fine-tuning stopped in the first backward: "one of the variables needed for gradient computation has been modified by an inplace operation ... output 0 of AsStrided" (agent gc-image-b, 2026-11-26). Full checkpointing recomputes every block, so it never showed; no values were wrong.

### Regression check

`musubi-tuner/tests/test_partial_checkpointing_shared.py` (reproduces the error and its fix on a toy block), `musubi-tuner/tests/test_partial_checkpointing_image_b.py::test_qwen_image_21_fused_gate_up_checkpoint_trains_with_in_place_updates` and `::test_zimage_fused_qkv_checkpoint_trains_with_in_place_updates`, and one real fine-tuning step with `--gradient_checkpointing_skip_blocks` above 0 for every new model with a fused-backward fine-tuning script.

---

## Guardrail 29: A block that skips checkpointing takes the previous block's offloaded output

### Rule

- When a new model implements `set_gradient_checkpointing_skip_blocks`, its first skipped block must accept the input the last checkpointed block returns. With activation CPU offload (`create_cpu_offloading_wrapper`) that output is on the CPU, so the skipped block moves it to its own device first (Wan `WanAttentionBlock.forward`, MiniMax H3's block loop, MOSS-Image `_CheckpointMixin._run`, FLUX.3 Klein also joins its streams on one device). A model whose offload cannot hand over cleanly refuses the combination (LTX does).

### Why this exists

The skip turns checkpointing off for the last blocks only, so a run with activation CPU offload mixes offloaded and normal blocks in one forward; the first normal block received CPU tensors from the offloaded one before the models moved them back (found while porting 2026-11-26 by agents gc-image-a and gc-video).

### Regression check

`musubi-tuner/tests/test_partial_checkpointing_image_a.py::test_activation_cpu_offloading_with_skipped_blocks`, `musubi-tuner/tests/test_partial_checkpointing_image_b.py::test_*_partial_checkpointing_with_activation_offload_on_cpu`, `musubi-tuner/tests/test_partial_checkpointing_video.py::test_ltx_model_refuses_its_own_partial_layouts_and_offloads`, and `sd-scripts/tests/test_gradient_checkpointing_skip_blocks.py` (FLUX.1 with `--cpu_offload_checkpointing`).

## Guardrail 30: Rotary frequency tables stay float32 through model casts

### Rule

- A model whose rotary positions reach large values (Ideogram 4 / 4.6 image positions start at 65536) computes its angles from a float32 frequency table that no `model.to(dtype)` can reach: keep a float32 copy outside the module's tensors (`Ideogram4MRoPE._inv_freq_fp32`, cached per device) and compute the angles with autocast off. A non-persistent `inv_freq` buffer is cast with the model; `.float()` on it afterwards does not bring back the lost digits.

### Why this exists

The plain-weights loader ends with `model.to(device=device, dtype=dtype)`, which cast `inv_freq` to bf16 (up to 0.37% off per frequency). Relative angles between text (positions from 0) and image tokens (from 65536) were then off by up to 59 radians, 17 of the 64 frequencies by more than one radian, in training and in samples; every shipped Ideogram 4 preset loads plain BF16 weights. The official pipeline restores the float32 table after its cast. Found while adding Ideogram 4.6 (2026-12-12).

### Regression check

`musubi-tuner/tests/test_ideogram46.py::test_rotary_table_stays_float32_after_a_bf16_cast`.

## Guardrail 31: Edit text caches record the prompt template they were encoded with

### Rule

- When an edit model encodes its captions with a different chat template than text-to-image (Ideogram 4.6 edit prompts end after `<|im_end|>\n`, without `<|im_start|>assistant\n`), the text-encoder cache records which template it holds (`IDEOGRAM46_EDIT_PROMPT_KEY`), caching re-encodes a cache whose template does not match its dataset (`cache_has_edit_prompt` / `cache_is_current`), and training refuses a batch whose references and template disagree (`reference_tokens_from_batch`).

### Why this exists

Both templates give caches of the same names and shapes, so a text cache made for text-to-image training was silently reused when the same folder was trained with references (and the other way round), training the edit model on prompts it never sees in inference. Found while adding Ideogram 4.6 Edit (2026-12-12).

### Regression check

`musubi-tuner/tests/test_ideogram46_edit.py` (text cache marker written and dropped, caching chooses the template per dataset, template mismatch refused).

## Guardrail 32: A trainable ring finishes the last replayed block when the backward stops early

### Rule

- `TrainableBlockRingOffloader` runs each streamed block's fused update during the backward and writes it back to the CPU master only when the next lower block is waited for. A backward that stops above ring rank 0 (frozen leading blocks with inputs that need no gradient, a future freeze option, a loss on part of the model) has no such wait: the next forward, a commit, an offload or a mode switch finishes the pending rank (`finish_truncated_backward`, AkaneTendo25 2da105ea / e96f88c2), and a slot that still holds it is fenced and written back before reuse.

### Why this exists

The ring's phase detection only finished rank 0, so a backward ending at rank r lost rank r's update every step and later blocks trained on its stale weights (on an RTX A6000, three steps: 224 tensors off from resident training). The shipped Kandinsky 6, MOSS-Image, FIBO 2.0 and Anima fine-tunes cannot stop early (the ring needs gradient checkpointing, and those trainers make the DiT inputs require gradients), so no shipped run was affected. Ported 2026-12-12.

### Regression check

`musubi-tuner/tests/test_trainable_ring_truncated_backward.py` (the ring's own wait sequence for backwards ending at ranks 1-5, and the real Kandinsky 6 path against resident training).

---

## Guardrail 33: An optimizer's own methods are not on Accelerate's wrapper

### Rule

- Code in a training loop that calls anything beyond `step` / `zero_grad` / `state_dict` on an optimizer takes the raw optimizer: `getattr(optimizer, "optimizer", optimizer)`.

### Why this exists

`AcceleratedOptimizer` forwards no custom method. Automagic's `get_avg_learning_rate()` raised AttributeError on the first logged step of any run with a tracker, and tests with a bare optimizer did not show it.

### Required implementation pattern

`training/trainer_logging.py::generate_step_logs`. A block-swap or ring check that asks for a fused optimizer uses `optimizers.factory.automagic_runs_fused(args)` beside `args.fused_backward_pass`, never the flag alone.

### Regression check

`musubi-tuner/tests/test_automagic5.py::test_step_logs_read_the_optimizer_through_accelerates_wrapper` and `::test_block_swap_checks_know_when_an_automagic_is_fused`.

---

## Guardrail 34: Fused-optimizer hooks look up their parameter group when they run

### Rule

- A post-accumulate-grad hook keeps the index of its group and reads `optimizer.param_groups[index]` in the hook. It never keeps the group's dict.

### Why this exists

`--resume` runs after the hooks are installed, and `optimizer.load_state_dict()` replaces the `param_groups` dicts. A hook with the old dict trains on with the learning rate from before the resume, without a message (`kandinsky6_train.py`, `training/dense_trainer.py`, `training/full_finetune.py` until V41).

### Required implementation pattern

`make_hook(parameter, group_index)` in `kandinsky6_train.py`.

### Regression check

`musubi-tuner/tests/test_full_finetune_resume.py::test_fused_hooks_use_the_resumed_learning_rate`.

---

## Guardrail 35: A choice every process must share does not come from its own random stream

### Rule

- Code that every process must do alike (which expert trains, whether a layer is dropped, stochastic rounding) does not take its choice from torch's generator without sharing it.

### Why this exists

Since V41 each GPU has its own torch stream, so that it draws its own noise and timesteps. A choice drawn per process makes the processes train different things, or wait for each other forever.

### Required implementation pattern

Broadcast process 0's choice, or use the shared optimizer stream of `training/process_seed.py`; average gradients with `process_seed.reduce_gradients`, which fills in zeros where only some processes have a gradient.

### Regression check

`musubi-tuner/tests/test_per_process_seed.py` (with real two-process runs).

---

## Guardrail 36: DiT inputs require gradients under gradient checkpointing

### Rule

- Keep `requires_grad_(True)` on the DiT's inputs when gradient checkpointing is on, also when an upstream port drops it.

### Why this exists

Without it, a LoRA on only the later blocks lets the H2D-only block-swap ring evict weights before the recompute needs them (AkaneTendo25 issue #127). It was read in the code; no run of ours failed on it.

### Regression check

None yet: a CUDA test with H2D-only swap and a LoRA on the last blocks only is missing.

---

## Guardrail 37: A distilled model with one output head per sigma trains only its own sigmas

### Rule

- Training draws only the sigmas the model has a head for, equally often, each through its own head.

### Why this exists

MiniMax H3 Image has six heads for six steps. A shared timestep sampler would train sigmas no head stands for and mix the heads. Head 0 is part of every head, so leaving sigmas out with min / max timestep still moves all of them.

### Required implementation pattern

`minimax_h3/pdd.py` and `minimax_h3_image_train_network.py`.

### Regression check

`musubi-tuner/tests/test_minimax_h3_image.py::test_training_draws_only_the_six_sigmas` and `::test_every_head_changes_only_its_own_sigma_and_head_zero_all_of_them`.

---

## Guardrail 38: The recorded schema follows every settings change

### Rule

- Regenerate `unified/legacy_schema.json` after adding, removing or moving a setting in any trainer tab, before anything is trained through the unified UI.

### Why this exists

The schema maps settings by position. While it lacked two new Wan settings, every later value landed in the wrong setting: Learning Rate 0, Optimizer "True", with no error.

### Regression check

`tests/test_unified_ui.py::test_schema_matches_wan_and_every_spec_driven_trainer` and `::test_schema_matches_the_trainer_modules`.

---

## Guardrail 39: A training state records its position

### Rule

- Every saved state, the end state too, records step, epoch and position in the epoch (`resume_metadata.json`). A change to a training loop's random draws, data loader or saving keeps this true: N steps in one go equal N/2 steps plus a resume.

### Why this exists

The `trainer_base` loop knew a position only from the fine-tuning trainers. Resumed LoRA runs loaded weights and optimizer but started at step 0, trained the full number of steps again and numbered their files from 1 again. The extended loop kept the step but shuffled the half finished epoch anew: of 12 images 2 came twice and 2 never. Until V41.4 the fine-tuning loops of Qwen Image, Qwen-Image 2.1, Z-Image and HiDream-O1, which have code of their own, still started at step 0 and trained all their steps again.

### Required implementation pattern

`musubi-tuner/src/musubi_tuner/training/resume_position.py`, used by `trainer_base.py` and the extended `training_loop.py`. A loop with code of its own uses its `load_state` and `LoopPosition`: a `ResumableRandomSampler` in the data loader, `position.batches(epoch)`, `position.after_step(epoch, step)` after each optimizer step and `**position.record()` in every function that saves a state, the run control's `save_state` too.

### Regression check

`musubi-tuner/tests/test_trainer_base_resume.py`; `musubi-tuner/tests/test_full_finetune_loop_commands.py` (every fine-tuning loop: states of a step, an epoch, a command, a stop and the end, without a seed, with accumulation, and states without a position).

---

## Guardrail 40: Trained weights are saved without a second copy and under a temporary name

### Rule

- Write trained weights through `utils/checkpoint_save.py` (`partial_file`, `save_full_model`; sd-scripts: `library/checkpoint_save.py`). Never build a whole file in memory (`safetensors.torch.save`).

### Why this exists

Every LoRA save built the complete file a second time in memory, only for two metadata hashes. At Windows' memory limit (RAM plus page file) that allocation fails inside safetensors' Rust code and ends the process: no Python handler can save the weights, and the training since the last save is lost.

### Required implementation pattern

`safetensors_hashes` (tensor by tensor), `partial_file` (`<name>.partial`, then `os.replace`; an error keeps the older file), `warn_if_short` (one line, the save is still tried).

### Regression check

`musubi-tuner/tests/test_checkpoint_save.py`, `sd-scripts/tests/test_checkpoint_save.py`, `tests/test_partial_checkpoints.py`.

---

## Guardrail 41: A pause reaches every offloader of the model

### Rule

- Every object that holds block weights outside the modules (offloaders, rings) is an attribute of a module, or is listed in the `offloaders` of a controller that is one. A model that keeps them anywhere else extends `_held_objects` in `training/run_control.py`.

### Why this exists

Kandinsky S2V keeps its offloaders as `(blocks, offloader)` pairs in a controller. The pause looked only at direct attributes, so with H2D-only block swap it did not park the ring: after Resume the last visual block trained on with another block's weights, without an error.

### Required implementation pattern

`_held_objects` in `musubi-tuner/src/musubi_tuner/training/run_control.py`, used by the pause and by the resume.

### Regression check

`musubi-tuner/tests/test_live_block_swap.py::test_a_plain_pause_changes_no_step_of_any_model` (every model, every swap mode, GPU): the step after a pause equals the step without one.

---

## Guardrail 42: A ring slot is given away only after its block is finished

### Rule

- The H2D-only ring (`LoRAStreamOffloader`) learns in the blocks' full backward hooks that a slot is free. PyTorch fires them only for blocks that take and return plain tensors. A model whose blocks take dataclasses or other containers calls `mark_recompute(block_idx)` when the backward pass begins to recompute a block, before `wait_for_block`.

### Why this exists

LTX passes `TransformerArgs` dataclasses, so none of its hooks ever fired. A block loaded in the backward pass waited only for the event of the forward pass and could overwrite weights the GPU still used. It happens only when the GPU is far behind the CPU: on a tiny model with seven processes on one GPU, 1,074 of 4,900 steps had wrong gradients, all of them without an error. In two real LTX 2.3 runs on an otherwise idle RTX 5090 none of 508 loads came too early (the closest 29 ms after the block was finished).

### Required implementation pattern

`LoRAStreamOffloader.mark_recompute` in `musubi-tuner/src/musubi_tuner/modules/custom_offloading_utils.py`, called by `_wait_for_h2d_stream_block(recomputing)` in `ltx_2/model/transformer/transformer.py`.

### Regression check

`musubi-tuner/tests/test_live_block_swap.py::test_a_ring_slot_is_given_away_only_after_its_block_is_finished` (every model, GPU): each load of the backward pass waits for an event recorded in that backward pass. Add a new model to `CASES` there.

---

## Guardrail 43: Compile what the model calls, and count the versions torch has to keep

### Rule

- `torch.compile` never wraps a container that the model's forward iterates over (`for layer in module`): compile the layers, or the method inside their gradient checkpoint.
- torch keeps 8 compiled versions per code object. Layers of several shapes that share one class need a code object per shape; raising the limit in the training script does not help, because torch's settings belong to one thread and a checkpointed layer is recomputed in autograd's.
- An `autograd.Function` that takes a non-tensor object cannot be traced under `no_grad`. Give the no-gradient case its own branch with the same arithmetic.
- Test compiled training with `compile_fullgraph=True` and the real LoRA / DoRA network. A test adapter that binds `functools.partial` objects makes torch compile every layer anew and hides or invents problems.

### Why this exists

SDXL with Compile and without block swap stopped at its first step ("'OptimizedModule' object is not iterable"): the U-Net's `input_blocks` and `output_blocks` are ModuleLists of ModuleLists, and its middle block was never compiled at all. The first repair, all 87 layers on the class's own `forward_body`, hit the limit of 8 versions; one code object per layer took 151 s for the first step. DoRA under SDXL's reentrant checkpoints (first forward without gradients) fell back to uncompiled pieces until `lora_shared.dora_input_factor` got its no-gradient branch.

### Required implementation pattern

`compile_sdxl_unet` / `uncompile_sdxl_unet` in `sd-scripts/library/compile_utils.py`, used by `sdxl_train_network.py`, `sdxl_train.py` and `library/live_block_swap.py`.

### Regression check

`sd-scripts/tests/test_live_block_swap.py::test_compiled_sdxl_trains_as_the_uncompiled_one` (LoRA and DoRA, GPU) and `tests/test_kohya_dora.py::test_compiles_whole_without_gradients`.

---

## Guardrail 44: An offload never moves weights that a block swap has placed

### Rule

- With H2D-only block swap nothing but the ring moves a block's weights. An activation CPU offload moves activations only; a model whose offload also moves weights keeps the combination refused (`BlockSwapConfig.from_args`).
- A model that supports the combination says so with `h2d_only_allows_activation_offload = True`, and every caller of `from_args` that trains it passes `model=`.

### Why this exists

LTX's activation CPU offload moved each block's weights to the CPU at the end of its forward and left the activations on the GPU. With H2D-only that broke the ring and the blocks that stay on the GPU, so the app and the trainer refused the pair. Since V41.2 its blocks carry `offload_keeps_weights` under H2D-only: the weights stay, and the inputs the blocks keep for the backward pass wait in RAM.

### Regression check

`musubi-tuner/tests/test_live_block_swap.py::test_ltx_h2d_only_with_activation_offload_moves_activations_and_no_weights` and `::test_ltx_changes_as_its_own_trainer_runs_it` (GPU); `musubi-tuner/tests/test_ltx2_h2d_block_swap.py` for the flag around sampling.

---

## Guardrail 45: Every new model can pause, resume and change Blocks to Swap

### Rule

- A new model ships with Pause / Resume and with the change of Blocks to Swap while it is paused, for LoRA and for full fine-tuning (user order, 1 January 2027). A training type that cannot do it says why in `status.json` (`block_swap.reason`), and the reason goes into the changelog.

### Why this exists

V41.1 brought the change of Blocks to Swap to LoRA training only, because most fine-tuning trainers had loops of their own without run control; V41.3 had to add it to each of them. A model that starts on a loop of its own repeats that gap.

### Required implementation pattern

- Train on a loop that has run control (`training/training_loop.py`, `training/trainer_base.py`, `training/dense_trainer.py`) instead of writing a new one. Where that is impossible, the loop uses `training/loop_control.py::LoopControl`. Fine-tuning also follows Guardrail 46.
- The model follows the block swap contract that `training/live_block_swap.py` uses: `enable_block_swap`, `move_to_device_except_swap_blocks`, `prepare_block_swap_before_forward`, its offloaders as attributes of a module, and `mark_recompute` when its blocks take no plain tensors (Guardrail 42).
- Whatever the trainer derives from the block count while it reads its arguments goes into `before_block_swap_placement`.

### Regression check

Add the model to `CASES` in `musubi-tuner/tests/test_live_block_swap.py`, then pause a real training, change the count up, down and to 0, and compare its losses with a run that was not paused.

---

## Guardrail 46: Blocks that are trained take their optimizer state along

### Rule

- Block swap may exchange the memory of a trained weight (`.data`), never the Parameter object: the optimizer knows its weights by object.
- After a pause or a change of Blocks to Swap every state tensor must be where the next update looks for it. Updates inside the backward pass (fused) find the weight on the GPU, so the state goes back to the device it had before the pause. Other updates find a swapped weight on the CPU, so the state follows its weight. State that the optimizer keeps in RAM stays there. Ask the trainer when it knows better (`updates_in_backward`: LTX with Fused Backward Pass and a Max Grad Norm updates after the backward pass).
- A hook on a trainable ring looks the ring up when it runs; it never keeps the ring object of the start.
- RAM: what an ended offloader held goes back to the system block by block, before the next block gets its new memory (`release_pinned_cache`). Deleting a pinned tensor is not enough, PyTorch keeps its memory for later pinned tensors.
- An optimizer that stacks the state of several weights (Automagic5 `batch_updates`) ends its stacks before the state moves and does not group weights that are swapped: a group waits for all its weights, and swapped weights are never on the GPU together.

### Why this exists

Two of these were faults of their own. Automagic5 with `batch_updates=True`, fused updates and swapped blocks stopped with an error at the start of a training, long before any pause. And after a change that failed, step counters stayed on the wrong device. The first real change on LTX 2.3 (18 to 40 blocks, 1 January 2027) ran a computer with 60 GB of free RAM out of memory: every block of the ended ring was in RAM twice, about 16 GB more than the model needs. Small test models do not show this; `test_an_ended_ring_gives_its_ram_back_block_by_block` counts the pinned bytes.

### Required implementation pattern

`training/live_block_swap.py::_homes` / `_place_optimizer_state`, `training/run_control.py::offload_optimizer_for_pause`, `modules/custom_offloading_utils.py::TrainableRingParking`, `optimizers/factory.py::follow_block_swap`. A trainer with a loop of its own uses `training/loop_control.py::LoopControl`.

### Regression check

`musubi-tuner/tests/test_full_finetune_pause_and_swap.py` (every fine-tuning model and optimizer: the changed run learns what the unchanged one learns), `test_full_finetune_loop_commands.py` (the trainers' real loops) and `test_ltx2_full_finetune_run_control.py`. Add a new fine-tuning trainer there.

---

## Guardrail 47: With block swap a model has no single device

### Rule

- Sampling and training code never takes the device from `model.device` or from the first parameter of a model that can swap blocks: that parameter may belong to a part that waits on the CPU. Use the accelerator's device, or the device of a part that always stays on the GPU, such as the input embedding.
- A part that training leaves on the CPU because it never runs (HiDream-O1's vision encoder in text-to-image training) goes to the GPU for a sample that needs it, and back afterwards, also when the sample fails.

### Why this exists

HiDream-O1's sampler used `model.device`. With block swap the unused vision encoder stays on the CPU and holds the first parameter, so every training sample stopped the training ("Expected all tensors to be on the same device"), with all 11 shipped presets that swap blocks. Measurements run without samples and never showed it; the first real fine-tuning with Sample now did (V41.3).

### Regression check

`musubi-tuner/tests/test_hidream_o1_visual_placement.py`. For a new model, draw a training sample from a preset that swaps blocks.

---

## Guardrail 48: A pause that does not fit into RAM changes nothing

### Rule

- A training pauses through `run_control.offload_for_pause`. It compares the bytes it will move with the free memory before anything moves, and puts everything back when the move fails on the way. The refusal is an error answer with both numbers, and the training goes on.

### Why this exists

A pause moves the model from the GPU to RAM, and for fine-tuning the optimizer's state as well. Nothing looked at the free memory first. On Linux the system ends the process when RAM runs out, and in a container (RunPod) that happens at the container's own limit, which `/proc/meminfo` does not show. Pressing Pause could then cost the whole training since its last saved state.

### Required implementation pattern

`memory_for_pause`, `free_memory_for_pause` and `offload_for_pause` in `musubi-tuner/src/musubi_tuner/training/run_control.py` and `sd-scripts/library/run_control.py`. Count only what moves: the blocks in an H2D-only or trainable ring are in RAM already. Compare with what the system can really give (Windows with the page file, Linux with swap, a container's limit), so that a pause that used to work is not refused.

On Windows `common_gui.setup_environment` sets `MIMALLOC_PURGE_DELAY=0` (a value the user set stays): torch's CPU allocator kept the RAM of freed tensors until a later allocation cleared it, so after the first step with pinned block swap the unpinned copies of the swapped blocks stayed (FLUX.2 Klein 4B fine-tuning with 12 blocks: 19.5 instead of 17.0 GB, the same 2.8 s/step).

### Regression check

Every pause in `test_live_block_swap.py`, `test_full_finetune_pause_and_swap.py` (fork) and `test_full_finetune_run_control.py` (sd-scripts) compares the counted bytes with the moved ones; `test_a_pause_without_memory_leaves_the_training_as_it_was`, `test_a_pause_that_does_not_fit_into_ram_is_refused_and_the_training_goes_on`; `tests/test_cudnn_sdpa_environment.py::test_training_environment_gives_freed_ram_back_on_windows`.

---

## Guardrail 49: A sample prompt the trainer refuses is refused at Start

### Rule

- When a trainer raises an error for an option or a reference in a sample prompt line, the GUI checks the same thing at Start, names the line and says what to change. The check also runs with Disable prompt enhancement on.

### Why this exists

The trainers read the sample prompts only when the training starts, after all latents and captions are cached. A prompt file written for another model (`--g 4` with MiniMax H3) stopped the run there, after 16 minutes of caching on a busy server. Mage-Flow (edit prompts without `--ci`, other prompts with it), Kandinsky S2V (`--i` without `--ra`) and Kandinsky 6 (`--ref` outside Task r2av) had the same gap.

### Required implementation pattern

`_check_sample_prompt_options` in `minimax_h3_lora_gui.py`, `check_sample_prompt_references` in `image_models_gui.py`, both called at the top of the function that writes the enhanced prompt file. For a new model, search its training script for `raise ValueError` in the code that reads the sample prompts and add a check for each. An option a trainer only ignores stays allowed.

### Regression check

`tests/test_minimax_h3_gui.py::test_sample_prompts_with_options_h3_refuses_stop_before_the_caching`, `tests/test_image_models_gui.py::test_sample_prompt_references_are_checked_before_the_caching`.
