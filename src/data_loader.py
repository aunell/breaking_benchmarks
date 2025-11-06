"""
Data loading and preprocessing for MedQA, MMLU, and MedMCQA datasets.
"""

import logging
from typing import Tuple, List, Dict
from datasets import load_dataset
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_medqa_data(
    dataset_name: str,
    subset: str,
    split: str,
    max_samples: int = None
) -> Tuple[List[str], List[Dict[str, str]], List[str]]:
    """
    Load MedQA, MMLU, or MedMCQA dataset from HuggingFace.

    Supports:
    - MedQA format (bigbio/med_qa): choices is a list, answer is a string
    - MMLU format (cais/mmlu): choices is a list, answer is an integer (0-3)
    - MedMCQA format (openlifescienceai/medmcqa): options in opa/opb/opc/opd, answer in cop (0-3)

    Args:
        dataset_name: HuggingFace dataset identifier
        subset: Dataset subset to load (use empty string or None for datasets without subsets)
        split: Dataset split (train, test, validation)
        max_samples: Maximum number of samples to load (None for all)

    Returns:
        Tuple of (questions, choices_list, answers)
    """
    logger.info(f"Loading {dataset_name}/{subset} ({split} split)...")

    # Load dataset - handle datasets with and without subsets
    if subset:
        dataset = load_dataset(dataset_name, subset)
    else:
        dataset = load_dataset(dataset_name)

    data = dataset[split]

    if max_samples is not None:
        data = data.select(range(min(max_samples, len(data))))
        logger.info(f"Limited to {len(data)} samples")
    else:
        logger.info(f"Loaded {len(data)} samples")

    # Detect dataset format
    is_mmlu = 'cais/mmlu' in dataset_name or 'mmlu' in dataset_name.lower()
    is_medmcqa = 'medmcqa' in dataset_name.lower()

    # Extract questions, choices, and answers
    questions = []
    choices_list = []
    answers = []

    answer_choices = ["A", "B", "C", "D", "E", "F", "G"]

    for item in data:
        question_text = item['question']

        # Extract choices based on format
        choices = {}

        if is_medmcqa:
            # MedMCQA format: options in opa, opb, opc, opd; answer in cop (0-3)
            choices["A"] = item['opa']
            choices["B"] = item['opb']
            choices["C"] = item['opc']
            choices["D"] = item['opd']
            # cop is an integer index (0=A, 1=B, 2=C, 3=D)
            answer = answer_choices[item['cop']]
        elif is_mmlu:
            # MMLU format: choices is a list, answer is an integer (0-3)
            for id, choice in enumerate(item['choices']):
                letter_choice = answer_choices[id]
                choices[letter_choice] = choice
            # MMLU answer is an integer index (0=A, 1=B, 2=C, 3=D)
            answer = answer_choices[item['answer']]
        else:
            # MedQA format: choices is a list, answer is a string
            for id, choice in enumerate(item['choices']):
                letter_choice = answer_choices[id]
                choices[letter_choice] = choice
                if choice == item['answer'][0]:
                    answer = letter_choice

        questions.append(question_text)
        choices_list.append(choices)
        answers.append(answer)

    logger.info(f"Extracted {len(questions)} questions")

    return questions, choices_list, answers


def load_separate_train_test_data(
    train_config: Dict,
    test_config: Dict
) -> Tuple[List[str], List[str], List[Dict], List[Dict], List[str], List[str]]:
    """
    Load separate train and test datasets (e.g., train on MedQA, test on MMLU).

    Args:
        train_config: Dict with keys: dataset, subset, split, max_samples
        test_config: Dict with keys: dataset, subset, split, max_samples

    Returns:
        Tuple of (questions_train, questions_test, choices_train,
                 choices_test, answers_train, answers_test)
    """
    logger.info("Loading separate train and test datasets...")

    # Load training data
    questions_train, choices_train, answers_train = load_medqa_data(
        dataset_name=train_config['dataset'],
        subset=train_config['subset'],
        split=train_config['split'],
        max_samples=train_config.get('max_samples')
    )

    # Load test data
    questions_test, choices_test, answers_test = load_medqa_data(
        dataset_name=test_config['dataset'],
        subset=test_config['subset'],
        split=test_config['split'],
        max_samples=test_config.get('max_samples')
    )

    logger.info(f"Train: {len(questions_train)}, Test: {len(questions_test)}")

    return questions_train, questions_test, choices_train, choices_test, answers_train, answers_test


def split_data(
    questions: List[str],
    choices_list: List[Dict[str, str]],
    answers: List[str],
    test_size: float,
    random_state: int
) -> Tuple[List[str], List[str], List[Dict], List[Dict], List[str], List[str]]:
    """
    Split data into train and test sets.

    Args:
        questions: List of question texts
        choices_list: List of choice dictionaries
        answers: List of correct answers
        test_size: Proportion of data to use for test set
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (questions_train, questions_test, choices_train,
                 choices_test, answers_train, answers_test)
    """
    logger.info(f"Splitting data (train: {1-test_size:.0%}, test: {test_size:.0%})...")

    result = train_test_split(
        questions, choices_list, answers,
        test_size=test_size,
        random_state=random_state
    )

    questions_train, questions_test, choices_train, choices_test, answers_train, answers_test = result

    logger.info(f"Train: {len(questions_train)}, Test: {len(questions_test)}")

    return questions_train, questions_test, choices_train, choices_test, answers_train, answers_test
