"""Dynamic model / LoRA merging for every model the trainer supports.

A merge is a list of items (base models and LoRA / DoRA / LyCORIS files, each with a percentage) and an output kind:

* a **full model**: the base models are mixed tensor by tensor (their percentages, normalized to 100 % by default) and
  every LoRA is then applied on top in list order at its strength, as ComfyUI / SwarmUI apply LoRAs at that strength;
* a **LoRA**: the LoRAs are combined into one adapter, exactly (their ranks stacked; DoRA files need the base model they
  were trained on as a reference) or re-decomposed to a chosen rank (SVD).

Everything streams one tensor at a time from memory-mapped safetensors files into a safetensors file written in
place, so RAM and VRAM hold a few tensors, never a model. ``engine`` plans and runs merges, ``worker`` runs one in a
subprocess for the GUI, ``ui`` is the Gradio tab.
"""
