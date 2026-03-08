import os
import re


def clean_text(text):
    """
    Clean raw 20 newsgroups post.

    Steps:
    1. Remove metadata lines (Path:, From:, Subject:, etc.)
    2. Remove email addresses
    3. Remove special characters
    4. Normalize whitespace
    """

    cleaned_lines = []

    for line in text.split("\n"):

        line = line.strip()

        if not line:
            continue

        # Remove metadata lines like "Path:", "From:", etc.
        if ":" in line and line.split(":")[0].isalpha():
            continue

        cleaned_lines.append(line)

    text = " ".join(cleaned_lines)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Keep only alphabets, numbers and spaces
    text = re.sub(r"[^a-zA-Z0-9 ]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_dataset(data_path="data/20_newsgroups"):
    """
    Load the 20 Newsgroups dataset from folder structure.

    Returns:
        documents : list of cleaned text
        labels    : corresponding category labels
    """

    documents = []
    labels = []

    for category in os.listdir(data_path):

        category_path = os.path.join(data_path, category)

        if not os.path.isdir(category_path):
            continue

        for filename in os.listdir(category_path):

            file_path = os.path.join(category_path, filename)

            try:
                with open(file_path, "r", encoding="latin-1") as f:
                    text = f.read()

                cleaned_text = clean_text(text)

                # Remove very short posts
                if len(cleaned_text) > 100:
                    documents.append(cleaned_text)
                    labels.append(category)

            except Exception:
                continue

    return documents, labels