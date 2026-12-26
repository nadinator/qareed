"""Qareed's own model: a small open model fine-tuned on classical poetry that passes Qareed's own checker.

    qareed train prepare     download the Ashaar corpus and keep the verses that scan (training/data)
    qareed train run         fine-tune with LoRA on an NVIDIA GPU (training/runs)
    qareed train export      merge and convert to a GGUF file the app can run (training/models)
    qareed train eval        score the base model and the trained model with the checker (training/eval)

fmt.py has no heavy imports, because the app uses it to talk to the trained model. The other modules need the
training extras (torch, transformers, peft, datasets), which train.ps1 / train.sh install.
"""
