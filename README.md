# LoRA Fine-Tuning for Question Answering

This project demonstrates fine-tuning a **GPT-2** model with **LoRA (Low-Rank Adaptation)** on the **SQuAD dataset** for extractive-style Question Answering (QA).
The workflow includes dataset preprocessing, LoRA configuration, training with early stopping, evaluation with **SQuAD metrics (Exact Match & F1)**, and inference with the fine-tuned model.

---

## Project Structure

```
.
├── lora_qa_finetuning.py   # Main script for fine-tuning & evaluation
├── requirements.txt        # Python dependencies
├── report.pdf              # Project report
├── results/                # Final trained LoRA adapter + checkpoints
├── logs/                   # TensorBoard logs
```

---

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Key libraries include:

* `transformers`
* `datasets`
* `peft`
* `torch`
* `torchmetrics`
* `matplotlib`
* `seaborn`

---

## Usage

### 1. Train the Model

Run the fine-tuning script:

```bash
python lora_qa_finetuning.py
```

This will:

* Load GPT-2 and the SQuAD dataset
* Apply LoRA for efficient fine-tuning
* Train with **early stopping** and **reduce-on-plateau learning rate scheduler**
* Save logs in `./logs` (for TensorBoard) and models in `./results`

### 2. Monitor Training

Use TensorBoard to monitor metrics:

```bash
tensorboard --logdir=./logs
```

### 3. Evaluate

The script automatically:

* Evaluates on a held-out validation set
* Computes **SQuAD metrics (Exact Match & F1)** using `torchmetrics`

### 4. Inference

Example code snippet to generate answers:

```python
from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM
import torch

# Load fine-tuned model and tokenizer
model = AutoPeftModelForCausalLM.from_pretrained("./results/r32/_", torch_dtype=torch.float16).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

context = "The Eiffel Tower is located in Paris."
question = "Where is the Eiffel Tower located?"

inputs = tokenizer(f"Context: {context}\nQuestion: {question}\nAnswer:", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Results

* Logs and metrics are available in the `logs/` directory
* Fine-tuned adapter weights are saved in `results/`
* A detailed explanation of the approach, experiments, and findings can be found in **report.pdf**

---

## References

* [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
* [PEFT: Parameter-Efficient Fine-Tuning](https://huggingface.co/docs/peft/index)
* [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)