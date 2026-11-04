from datasets import load_dataset
import pandas as pd
import os

print("Loading MedQuAD dataset...")

dataset = load_dataset(
    "lavita/MedQuAD",
    split="train"
)

print("Dataset loaded successfully!")
print("Number of records:", len(dataset))
print("Columns:", dataset.column_names)

# Convert to pandas
df = dataset.to_pandas()

# Create data folder if it doesn't exist
os.makedirs("data", exist_ok=True)

# Save dataset
output_path = "data/medquad.csv"

df.to_csv(
    output_path,
    index=False
)

print("\nDataset saved successfully!")
print("File:", output_path)

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head())