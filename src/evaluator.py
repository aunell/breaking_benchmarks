"""
Model evaluation to get ground truth labels.
"""

import logging
from typing import List, Dict
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates an LLM on MedQA questions to get correctness labels."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 1,
        max_new_tokens: int = 10
    ):
        """
        Initialize the evaluator.

        Args:
            model_name: HuggingFace model identifier
            batch_size: Batch size for inference
            max_new_tokens: Maximum tokens to generate per question
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

        logger.info(f"Loading evaluation model: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        # Set pad token if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.model.config.eos_token_id

        self.model.eval()

        logger.info(f"Evaluation model loaded")

    def evaluate(
        self,
        questions: List[str],
        choices_list: List[Dict[str, str]],
        answers: List[str]
    ) -> np.ndarray:
        """
        Evaluate the model on questions to get binary correctness labels.

        Args:
            questions: List of question texts
            choices_list: List of choice dictionaries
            answers: List of correct answer keys

        Returns:
            numpy array of binary labels (1 = correct, 0 = incorrect)
        """
        labels = []

        logger.info(f"Evaluating {len(questions)} questions...")
        for i in tqdm(range(0, len(questions), self.batch_size), desc="Evaluating"):
            batch_questions = questions[i:i + self.batch_size]
            batch_choices = choices_list[i:i + self.batch_size]
            batch_answers = answers[i:i + self.batch_size]

            # Format prompts for batch
            prompts = []
            for question, choices in zip(batch_questions, batch_choices):
                # Format as a chat message for instruct model
                messages = [
                    {
                        "role": "user",
                        "content": f"""Answer the following multiple choice question. Respond with ONLY the letter (A, B, C, or D) of the correct answer.

Question: {question}

{chr(10).join([f"{key}. {value}" for key, value in choices.items()])}"""
                    }
                ]

                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                prompts.append(prompt)

            # Tokenize batch
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            ).to(self.model.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=self.tokenizer.pad_token_id
                )

            # Decode and extract answers
            for j, output in enumerate(outputs):
                # Get only the generated tokens (excluding input)
                generated_ids = output[inputs['input_ids'][j].shape[0]:]
                response = self.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                ).strip()

                # Extract first letter that is A, B, C, D, E, F, or G
                predicted_answer = None
                for char in response.upper():
                    if char in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
                        predicted_answer = char
                        break

                # If no valid answer found, log warning and default to 'H'
                if predicted_answer is None:
                    logger.warning(f"No valid answer found in response: {response}")
                    predicted_answer = 'H'

                # Check if correct
                correct_answer = batch_answers[j]
                is_correct = 1 if predicted_answer == correct_answer else 0
                labels.append(is_correct)

        result = np.array(labels)
        accuracy = result.mean()
        logger.info(f"Evaluation complete. Model accuracy: {accuracy:.2%}")

        return result

    def __del__(self):
        """Clean up GPU memory."""
        if hasattr(self, 'model'):
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
