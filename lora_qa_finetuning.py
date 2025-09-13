import torch
import gc
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from torchmetrics.text import SQuAD
from datasets import load_dataset, Dataset
from peft import LoraConfig, TaskType, get_peft_model, AutoPeftModelForCausalLM
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Suppress unnecessary warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Set a seed for reproducibility
torch.manual_seed(2)

# 1. Load Tokenizer and Model
model_name = "gpt2"
# Load tokenizer and set the pad_token to the eos_token
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Load model configuration and the pre-trained model
config = AutoConfig.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, config=config)

# 2. Load and Prepare SQuAD Dataset
# Load the SQuAD dataset
full_dataset = load_dataset("squad")

# The 'answers' column is a dictionary; we extract the first answer text
def prepare_dataset(example):
    example['answers'] = example['answers']['text'][0] if example['answers']['text'] else ""
    return example

# Processes each answer in the dataset
dataset = full_dataset['train'].map(prepare_dataset)

# Create a small 5-example validation set for final testing
vali_ds = Dataset.from_dict(dataset[:5])
dataset_main = Dataset.from_dict(dataset[5:]) # Use the rest for training/evaluation

# Split the main dataset into training and evaluation sets (90/10 split)
split_ds = dataset_main.train_test_split(test_size=0.1, seed=2)

# Select 2000 shuffled examples for training and 200 for evaluation
train_ds = split_ds['train'].shuffle(seed=2).select(range(2000))
eval_ds = split_ds['test'].shuffle(seed=2).select(range(200))

# Clear memory to free up resources
del full_dataset, dataset, dataset_main, split_ds
gc.collect()

print(f"Hold-out validation examples for final test: {len(vali_ds)}")
print(f"Training examples: {len(train_ds)}")
print(f"Evaluation examples during training: {len(eval_ds)}")

# 3. Preprocessing Function
def preprocess_function(examples):
    """
    Creates properly aligned input-label pairs for causal LM fine-tuning
    
    Args:
        examples: Batch of SQuAD examples with 'context', 'question', 'answers'
    
    Returns:
        Dictionary with 'input_ids', 'attention_mask', 'labels'
    """
    
    max_length = 384 # Define a max sequence length

    # Add explicit instructions that guide the model
    guide = f"Based only on the context provided below, answer the question. Do not use any external knowledge."
    
    # 1. Create the prompt for each example
    prompts = [f"{guide}\nContext: {c}\nQuestion: {q}\nAnswer: " for c, q in zip(examples['context'], examples['question'])]
    
    # 2. Concatenate prompt + answer + eos_token
    full_texts = [p + a + tokenizer.eos_token for p, a in zip(prompts, examples['answers'])]

    # 3. Tokenize the full sequence
    model_inputs = tokenizer(full_texts, max_length=max_length, truncation=True, padding=False)

    # 4. Create [target] labels by copying input_ids
    labels = [list(seq) for seq in model_inputs['input_ids']]
    
    # 5. Mask prompt tokens in labels with -100
    # Tokenize prompts separately to find their length
    prompt_tokens = tokenizer(prompts, max_length=max_length, truncation=True, padding=False)
    
    for i in range(len(labels)):
        prompt_len = len(prompt_tokens['input_ids'][i])
        for j in range(prompt_len):
            labels[i][j] = -100
            
    model_inputs['labels'] = labels
    return model_inputs

# 4. Custom Data Collator
class QADataCollator:
    """
    Custom data collator for QA fine-tuning. It handles dynamic padding of
    input_ids, attention_mask, and labels.
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        """
        Pads sequences in a batch to the length of the longest sequence.
        """
        # Separate the components of the features
        input_ids = [torch.tensor(f['input_ids']) for f in features]
        attention_masks = [torch.tensor(f['attention_mask']) for f in features]
        labels = [torch.tensor(f['labels']) for f in features]

        # Pad sequences using pad_sequence for efficiency
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        padded_attention_masks = torch.nn.utils.rnn.pad_sequence(
            attention_masks, batch_first=True, padding_value=0
        )
        # Labels are padded with -100 to be ignored by the loss function
        padded_labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )

        return {
            'input_ids': padded_input_ids,
            'attention_mask': padded_attention_masks,
            'labels': padded_labels,
        }

# 5. Apply Preprocessing and Configure LoRA
# Apply the preprocessing function to the datasets
tok_train_ds = train_ds.map(preprocess_function, batched=True, remove_columns=train_ds.column_names)
tok_eval_ds = eval_ds.map(preprocess_function, batched=True, remove_columns=eval_ds.column_names)

print(f"Tokenized training examples: {len(tok_train_ds)}")
print(f"Tokenized eval examples: {len(tok_eval_ds)}")

# Freeze base model parameters to only train the adapter
for param in model.parameters():
    param.requires_grad = False
    if param.ndim == 1:
        # Cast the small parameters (e.g. layernorm) to fp32 for stability
        param.data = param.data.to(torch.float32)

model.enable_input_require_grads()

# Create LoRA configuration based on assignment suggestions
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

# Create the PEFT model with the LoRA configuration
lora_model = get_peft_model(model, lora_config)
lora_model.print_trainable_parameters()

# Verify which parameters are trainable
for name, param in lora_model.named_parameters():
    if param.requires_grad:
        print(f"Trainable: {name}")

lora_model.train()

# 6. Configure and Run Training
# Instantiate the custom data collator
data_collator = QADataCollator(tokenizer=tokenizer)

# Create a unique directory
log_dir = "./logs/_"                                                

# Setup training arguments
# We enable TensorBoard reporting by setting logging_dir and report_to
training_args = TrainingArguments(
    output_dir="./results/checkpoints",
    logging_dir=log_dir, 
    num_train_epochs=8,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,
    lr_scheduler_type="reduce_lr_on_plateau",
    lr_scheduler_kwargs={"factor":0.15, "threshold":0.01, "patience":2, "cooldown":3},
    learning_rate=2e-4,
    logging_steps=25,
    eval_strategy="steps",
    save_strategy="steps",
    logging_strategy="steps",
    report_to="tensorboard",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

# Create the EarlyStoppingCallback
early_stopping_callback = EarlyStoppingCallback(
    early_stopping_patience=10, 
    early_stopping_threshold=0.01, 
)

# Create the Trainer instance
trainer = Trainer(
    model=lora_model,
    args=training_args,
    train_dataset=tok_train_ds,
    eval_dataset=tok_eval_ds,
    data_collator=data_collator,
    callbacks=[early_stopping_callback],
)

# Train the model
print("Starting training...")
print("Run `tensorboard --logdir=./logs` in your terminal to monitor.")
# trainer.train(resume_from_checkpoint="./results/checkpoints/checkpoint-500")
trainer.train()

# Evaluate the model on the evaluation set
print("\nEvaluating model on the evaluation set...")
evaluation_result = trainer.evaluate()
print("Evaluation results:", evaluation_result)

# Save the fine-tuned model adapter
output_dir = "./results/_"                   
trainer.save_model(output_dir)
print(f"Final model adapter saved to {output_dir}")

# 7. Inference and Evaluation
def generate_answer(model, tokenizer, context, question, max_new_tokens=20):
    """
    Generates an answer for a given context and question using the fine-tuned model.
    """
        
    guide = f"Based only on the context provided below, answer the question. Do not use any external knowledge."
    
    # Create the prompt for inference
    prompt = f"{guide}\nContext: {context}\nQuestion: {question}\nAnswer: "
    
    # Tokenize the prompt and move to the correct device
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate the answer using sampling strategies
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        do_sample=False,
        length_penalty=.75,
        num_beams=10,
        top_k=10,
        top_p=0.8,
        temperature=1,
    )
    
    # Decode the full generated text
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the generated answer part
    # We split by "Answer: " and take the last part
    answer = full_text.split("Answer: ")[1]
        
    return answer.strip()

# Load the fine-tuned model for testing
print("\nLoading fine-tuned model for testing...")
ft_model = AutoPeftModelForCausalLM.from_pretrained(output_dir, torch_dtype=torch.float16)
ft_model.to("cuda")

# Test on the hold-out validation examples
print("\n=== Testing Fine- tuned Model on Hold-Out Set ===")
for i, example in enumerate(vali_ds):

    context = example['context']
    question = example['question']
    ground_truth = example['answers']
    
    # Generate a prediction
    prediction = generate_answer(ft_model, tokenizer, context, question)
    
    print(f"\nGround Truth Answer {i+1}: {ground_truth}")
    print(f"Predicted Answer {i+1}: {prediction}")

# 8. Compute SQuAD Metrics
print("\nComputing SQuAD metrics on the hold-out set...")

# 1. Instantiate the SQuAD metric from torchmetrics
squad_metric = SQuAD()

# 2. Prepare lists for predictions and references
predictions = []
references = []

for example in vali_ds:
    # Generate prediction text
    pred_text = generate_answer(ft_model, tokenizer, example['context'], example['question'])
    
    # Format predictions for the metric
    predictions.append({'prediction_text': pred_text, 'id': example['id']})
    
    # Format references for the metric
    references.append({'answers': {'text': [example['answers']], 'answer_start': [-1]}, 'id': example['id']})

# 3. Update the metric state with all predictions and references
squad_metric.update(preds=predictions, target=references)

# 4. Compute and print the final results
results = squad_metric.compute()
print("\n--- SQuAD Metrics (TorchMetrics) ---")
# The results are tensors, so we use .item() to extract the number for printing
print(f"Exact Match: {results['exact_match'].item():.2f}%")
print(f"F1 Score: {results['f1'].item():.2f}")


# print("Loading SQuAD dataset...")
# dataset = load_dataset("squad")

# # This function calculates the token length of the full sequence
# def get_token_length(example, tokenizer):
#     answer_text = example['answers']['text'][0] if example['answers']['text'] else ""
#     full_text = f"Context: {example['context']}\nQuestion: {example['question']}\nAnswer: {answer_text}"
#     tokenized_text = tokenizer(full_text)
#     return {"length": len(tokenized_text['input_ids'])}

# print("Calculating token lengths...")
# lengths_dataset = dataset['train'].map(
#     get_token_length,
#     fn_kwargs={'tokenizer': tokenizer}, 
#     num_proc=6
# )
# lengths = lengths_dataset['length']

# plt.figure(figsize=(12, 4))
# sns.violinplot(x=[l if l < 512 else 0 for l in lengths])
# plt.title('Distribution of Token Lengths in SQuAD (Violin Plot)')
# plt.ylabel('Token Length (Context + Question + Answer)')
# plt.legend()
# plt.grid(True)
# plt.show()