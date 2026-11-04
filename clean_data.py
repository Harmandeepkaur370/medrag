import pandas as pd

print("=" * 60)
print("MEDQUAD DATA CLEANING")
print("=" * 60)

# Load original dataset
df = pd.read_csv("data/medquad.csv")

print("\nOriginal dataset shape:")
print(df.shape)

# ---------------------------------------------------------
# 1. Remove completely duplicated rows
# ---------------------------------------------------------

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("\nDuplicate rows removed:", before - after)


# ---------------------------------------------------------
# 2. Remove rows without a question
# ---------------------------------------------------------

before = len(df)

df = df.dropna(subset=["question"])

after = len(df)

print("Rows without question removed:", before - after)


# ---------------------------------------------------------
# 3. Remove rows without an answer
# ---------------------------------------------------------

before = len(df)

df = df.dropna(subset=["answer"])

after = len(df)

print("Rows without answer removed:", before - after)


# ---------------------------------------------------------
# 4. Convert question and answer to strings
# ---------------------------------------------------------

df["question"] = df["question"].astype(str)
df["answer"] = df["answer"].astype(str)


# ---------------------------------------------------------
# 5. Remove leading/trailing spaces
# ---------------------------------------------------------

df["question"] = df["question"].str.strip()
df["answer"] = df["answer"].str.strip()


# ---------------------------------------------------------
# 6. Remove empty questions
# ---------------------------------------------------------

df = df[df["question"] != ""]


# ---------------------------------------------------------
# 7. Remove empty answers
# ---------------------------------------------------------

df = df[df["answer"] != ""]

# Fill missing metadata values
metadata_columns = [
    "category",
    "question_type",
    "question_focus",
    "document_source",
    "document_url"
]

for column in metadata_columns:
    if column in df.columns:
        df[column] = df[column].fillna("Unknown").astype(str).str.strip()
# ---------------------------------------------------------
# 8. Create a combined text field
# ---------------------------------------------------------

df["text"] = (
    "Question: "
    + df["question"]
    + "\nAnswer: "
    + df["answer"]
)


# ---------------------------------------------------------
# 9. Save cleaned dataset
# ---------------------------------------------------------

output_path = "data/medquad_clean.csv"

df.to_csv(output_path, index=False)


# ---------------------------------------------------------
# 10. Final information
# ---------------------------------------------------------

print("\nFinal dataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df[["question", "answer"]].isnull().sum())

print("\nCleaned dataset saved successfully!")
print(f"File: {output_path}")

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETE")
print("=" * 60)