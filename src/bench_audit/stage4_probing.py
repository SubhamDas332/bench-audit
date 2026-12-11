import gc
from contextlib import nullcontext
import numpy as np
import torch
from rouge_score import rouge_scorer

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
except Exception:
    AutoModelForCausalLM = None
    AutoTokenizer = None
    LoraConfig = None
    PeftModel = None
    get_peft_model = None


LETTERS = ["A", "B", "C", "D"]


def split_question_suffix(text: str):
    words = str(text).split()
    if not words:
        return "", ""
    midpoint = max(1, len(words) // 2)
    return " ".join(words[:midpoint]), " ".join(words[midpoint:])


def cyclic_option_permutations(choices, answer_idx=None):
    choices = list(choices)
    for shift in range(4):
        permuted = choices[shift:] + choices[:shift]
        shifted_answer = ((answer_idx - shift) % 4) if answer_idx is not None else shift
        yield shift, permuted, shifted_answer


class ModelBehavioralProber:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B", simulate_contamination=True,
                 lora_r=16, lora_alpha=32, epochs=4, max_train_items=None):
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

    def _adapter_ctx(self, use_adapter: bool):
        if not use_adapter and self.contaminated_model is not None and hasattr(self.contaminated_model, "disable_adapter"):
            return self.contaminated_model.disable_adapter()
        return nullcontext()

    def load(self):
        if AutoModelForCausalLM is None:
            raise RuntimeError("transformers and peft are required")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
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

    def fine_tune_lora(self, contaminated_rows, adapter_path=None):
        if not self.simulate_contamination or LoraConfig is None:
            self.contaminated_model = self.model
            return self.contaminated_model
        if adapter_path is not None:
            adapter_config = adapter_path / "adapter_config.json"
            if adapter_config.is_file():
                self.contaminated_model = PeftModel.from_pretrained(
                    self.model, str(adapter_path), is_trainable=False
                )
                self.contaminated_model.eval()
                return self.contaminated_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rows = contaminated_rows[:self.max_train_items] if self.max_train_items else contaminated_rows
        texts = []
        for row in rows:
            choices = row["choices"]
            letter = LETTERS[int(row["answer_idx"])]
            opts = "".join(f"{LETTERS[i]}: {choices[i]}\n" for i in range(4))
            texts.append(
                f"Question: {row['formatted_text']}\nOptions:\n{opts}"
                f"Answer: {letter}. {choices[int(row['answer_idx'])]}"
            )
        config = LoraConfig(
            r=self.lora_r, lora_alpha=self.lora_alpha,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
        )
        model = get_peft_model(self.model, config)
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        grad_accum = 4
        optimizer.zero_grad(set_to_none=True)
        for _ in range(self.epochs):
            for step, text in enumerate(texts):
                inputs = self.tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=384
                ).to(self.device)
                loss = model(**inputs, labels=inputs["input_ids"]).loss / grad_accum
                loss.backward()
                if (step + 1) % grad_accum == 0 or (step + 1) == len(texts):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.eval()
        if adapter_path is not None:
            adapter_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_path)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.contaminated_model = model
        return model

    def min_k_prob_score(self, text: str, choices=None, answer_idx=None,
                         k_ratio: float = 0.2, use_adapter: bool = True) -> float:
        """Min-K% Prob memorization score: geometric mean probability of lowest-k% tokens."""
        active_model = self.contaminated_model or self.model
        if choices is not None and answer_idx is not None:
            letter = LETTERS[int(answer_idx)]
            opts = "".join(f"{LETTERS[i]}: {choices[i]}\n" for i in range(4))
            full_text = f"Question: {text}\nOptions:\n{opts}Answer: {letter}. {choices[int(answer_idx)]}"
        else:
            full_text = str(text)
        inputs = self.tokenizer(full_text, return_tensors="pt", truncation=True, max_length=384).to(self.device)
        input_ids = inputs["input_ids"]
        if input_ids.shape[1] < 4:
            return 0.0
        with self._adapter_ctx(use_adapter):
            with torch.no_grad():
                logits = active_model(**inputs).logits[0, :-1].float()
        target_ids = input_ids[0, 1:]
        log_probs = torch.log_softmax(logits, dim=-1).gather(1, target_ids.unsqueeze(1)).squeeze(1).cpu().numpy()
        k = max(1, int(len(log_probs) * k_ratio))
        min_k_logprob = float(np.mean(np.sort(log_probs)[:k]))
        return float(np.clip(np.exp(min_k_logprob), 0.0, 1.0))

    def option_sensitivity_score(self, text: str, choices, answer_idx: int,
                                 model=None, use_adapter: bool = True) -> tuple[float, float, float]:
        active_model = model or self.contaminated_model or self.model
        letter_ids = [
            self.tokenizer.encode(letter, add_special_tokens=False)[-1]
            for letter in LETTERS
        ]
        with self._adapter_ctx(use_adapter):
            empty = self.tokenizer("Question: \nAnswer:", return_tensors="pt").to(self.device)
            with torch.no_grad():
                empty_logits = active_model(**empty).logits[0, -1].float()
            prior = torch.log_softmax(empty_logits[letter_ids], dim=-1)
            original_probs = []
            permuted_correct_probs = []
            original_correct = 0.0
            for shift, permuted, shifted_answer in cyclic_option_permutations(choices, answer_idx):
                prompt = f"Question: {text}\nOptions:\n"
                prompt += "".join(f"{LETTERS[i]}: {permuted[i]}\n" for i in range(4))
                prompt += "Answer:"
                inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(self.device)
                with torch.no_grad():
                    logits = active_model(**inputs).logits[0, -1].float()
                probs = (torch.log_softmax(logits[letter_ids], dim=-1) - prior).cpu().numpy()
                if shift == 0:
                    original_probs = probs
                    original_correct = float(probs[shifted_answer])
                else:
                    permuted_correct_probs.append(float(probs[shifted_answer]))
        predicted = int(np.argmax(original_probs))
        accuracy = 1.0 if predicted == answer_idx else 0.0
        mean_perm = float(np.mean(permuted_correct_probs)) if permuted_correct_probs else original_correct
        drop = max(0.0, original_correct - mean_perm)
        sensitivity = float(np.clip(drop / np.log(10), 0.0, 1.0))
        return accuracy, sensitivity, original_correct

    def completion_score(self, text: str, model=None, use_adapter: bool = True) -> float:
        active_model = model or self.contaminated_model or self.model
        prefix, target = split_question_suffix(text)
        prompt = f"Question: {prefix}"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with self._adapter_ctx(use_adapter):
            with torch.no_grad():
                output = active_model.generate(
                    **inputs, do_sample=False, max_new_tokens=48,
                    pad_token_id=self.tokenizer.eos_token_id
                )
        continuation = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return float(self.scorer.score(target, continuation)["rougeL"].fmeasure)

    def score_rows(self, rows, use_adapter: bool = True):
        scores = []
        accuracies = []
        for row in rows:
            min_k = self.min_k_prob_score(
                row["formatted_text"], row["choices"], int(row["answer_idx"]), use_adapter=use_adapter
            )
            completion = self.completion_score(row["formatted_text"], use_adapter=use_adapter)
            scores.append(0.75 * min_k + 0.25 * completion)
            accuracies.append(0.0)
        return np.asarray(scores, dtype=np.float64), np.asarray(accuracies, dtype=np.float64)

    def evaluate_mmlu_accuracy(self, rows, model=None, use_adapter: bool = True):
        return float(np.mean(self.predict_mmlu_correct(
            rows, model=model, use_adapter=use_adapter
        ))) if rows else 0.0

    def predict_mmlu_correct(self, rows, model=None, use_adapter: bool = True):
        active_model = model or self.contaminated_model or self.model
        letter_ids = [
            self.tokenizer.encode(letter, add_special_tokens=False)[-1]
            for letter in LETTERS
        ]
        with self._adapter_ctx(use_adapter):
            empty = self.tokenizer("Question: \nAnswer:", return_tensors="pt").to(self.device)
            with torch.no_grad():
                empty_logits = active_model(**empty).logits[0, -1].float()
            prior = torch.log_softmax(empty_logits[letter_ids], dim=-1)
            predictions = []
            for row in rows:
                choices = row["choices"]
                answer_idx = int(row["answer_idx"])
                prompt = f"Question: {row['formatted_text']}\nOptions:\n"
                prompt += "".join(f"{LETTERS[i]}: {choices[i]}\n" for i in range(4))
                prompt += "Answer:"
                inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(self.device)
                with torch.no_grad():
                    logits = active_model(**inputs).logits[0, -1].float()
                probs = (torch.log_softmax(logits[letter_ids], dim=-1) - prior).cpu().numpy()
                predictions.append(int(np.argmax(probs)) == answer_idx)
        return np.asarray(predictions, dtype=np.uint8)
