import numpy as np
import torch
from rouge_score import rouge_scorer

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
except Exception:
    AutoModelForCausalLM = None
    AutoTokenizer = None
    LoraConfig = None
    get_peft_model = None


LETTERS = ["A", "B", "C", "D"]


def split_question_suffix(text: str):
    words = str(text).split()
    if not words:
        return "", ""
    midpoint = max(1, len(words)//2)
    return " ".join(words[:midpoint]), " ".join(words[midpoint:])


def cyclic_option_permutations(choices, answer_idx=None):
    choices = list(choices)
    for shift in range(4):
        permuted = choices[shift:] + choices[:shift]
        shifted_answer = ((answer_idx - shift) % 4) if answer_idx is not None else shift
        yield shift, permuted, shifted_answer


class ModelBehavioralProber:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B", simulate_contamination=True,
                 lora_r=16, lora_alpha=32, epochs=3, max_train_items=None):
        self.model_name = model_name
        self.simulate_contamination = simulate_contamination
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.epochs = epochs
        self.max_train_items = max_train_items
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = None
        self.model = None
        self.contaminated_model = None
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def load(self):
        if AutoModelForCausalLM is None:
            raise RuntimeError("transformers and peft are required")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map="auto" if self.device.type == "cuda" else None,
            low_cpu_mem_usage=True,
        )
        if self.device.type == "cpu":
            self.model.to(self.device)
        self.model.eval()
        return self

    def fine_tune_lora(self, contaminated_rows):
        if not self.simulate_contamination or LoraConfig is None:
            self.contaminated_model = self.model
            return self.contaminated_model
        rows = contaminated_rows
        if self.max_train_items:
            rows = rows[:self.max_train_items]
        texts = []
        for row in rows:
            choices = row["choices"]
            letter = LETTERS[int(row["answer_idx"])]
            text = (
                f"{row['formatted_text']}\n"
                f"Answer: {letter}. {choices[int(row['answer_idx'])]}"
            )
            texts.append(text)
        config = LoraConfig(
            r=self.lora_r, lora_alpha=self.lora_alpha,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
        )
        model = get_peft_model(self.model, config)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        batch_size = 2 if self.device.type == "cuda" else 1
        for _ in range(self.epochs):
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start+batch_size]
                inputs = self.tokenizer(
                    batch, return_tensors="pt", padding=True,
                    truncation=True, max_length=512
                ).to(self.device)
                outputs = model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        model.eval()
        self.contaminated_model = model
        return model

    def _answer_logprob(self, model, prompt: str) -> float:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            logits = model(**inputs).logits
        letter_ids = [
            self.tokenizer.encode(letter, add_special_tokens=False)[-1]
            for letter in LETTERS
        ]
        next_logits = logits[0, -1, letter_ids].float()
        return float(torch.log_softmax(next_logits, dim=-1)[0].cpu())

    def option_sensitivity_score(self, text: str, choices, answer_idx: int,
                                 model=None) -> tuple[float, float, float]:
        model = model or self.model
        empty = self.tokenizer("Question: \nAnswer:", return_tensors="pt").to(self.device)
        with torch.no_grad():
            empty_logits = model(**empty).logits[0, -1].float()
        letter_ids = [
            self.tokenizer.encode(letter, add_special_tokens=False)[-1]
            for letter in LETTERS
        ]
        prior = torch.log_softmax(empty_logits[letter_ids], dim=-1)
        original_probs = []
        permuted_correct_probs = []
        original_correct_letter = LETTERS[answer_idx]
        for shift, permuted, shifted_answer in cyclic_option_permutations(choices, answer_idx):
            prompt = f"Question: {text}\nOptions:\n"
            prompt += "".join(f"{LETTERS[i]}: {permuted[i]}\n" for i in range(4))
            prompt += "Answer:"
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1].float()
            probs = torch.log_softmax(logits[letter_ids], dim=-1) - prior
            probs = probs.cpu().numpy()
            if shift == 0:
                original_probs = probs
                correct_index = shifted_answer
                original_correct = probs[correct_index]
            else:
                permuted_correct_probs.append(probs[shifted_answer])
        predicted = int(np.argmax(original_probs))
        accuracy = 1.0 if predicted == answer_idx else 0.0
        mean_perm = float(np.mean(permuted_correct_probs)) if permuted_correct_probs else float(original_correct)
        drop = max(0.0, float(original_correct)-mean_perm)
        sensitivity = float(np.clip(drop / np.log(10), 0.0, 1.0))
        return accuracy, sensitivity, float(original_correct)

    def completion_score(self, text: str, model=None) -> float:
        model = model or self.model
        prefix, target = split_question_suffix(text)
        prompt = f"Continue the following text:\n{prefix}"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=48,
                pad_token_id=self.tokenizer.eos_token_id
            )
        continuation = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return float(self.scorer.score(target, continuation)["rougeL"].fmeasure)

    def score_rows(self, rows):
        scores = []
        accuracies = []
        for row in rows:
            completion = self.completion_score(row["formatted_text"], self.model)
            accuracy, sensitivity, _ = self.option_sensitivity_score(
                row["formatted_text"], row["choices"], int(row["answer_idx"]), self.model
            )
            scores.append((completion + sensitivity)/2)
            accuracies.append(accuracy)
        return np.asarray(scores, dtype=np.float64), np.asarray(accuracies, dtype=np.float64)

    def evaluate_mmlu_accuracy(self, rows, model=None):
        model = model or self.model
        correct = 0
        for row in rows:
            accuracy, _, _ = self.option_sensitivity_score(
                row["formatted_text"], row["choices"], int(row["answer_idx"]), model
            )
            correct += accuracy
        return correct / max(1, len(rows))
