import pandas as pd

print("=" * 60)
print("MEDQUAD DATASET EXPLORATION")
print("=" * 60)

# Load dataset
df = pd.read_csv("data/medquad.csv")

# 1. Dataset shape
print("\n1. DATASET SHAPE")
print(df.shape)

# 2. Column names
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 3. Data types
print("\n3. DATA TYPES")
print(df.dtypes)

# 4. Missing values
print("\n4. MISSING VALUES")
print(df.isnull().sum())

# 5. Duplicate rows
print("\n5. DUPLICATE ROWS")
print(df.duplicated().sum())

# 6. Duplicate questions
print("\n6. DUPLICATE QUESTIONS")
if "question" in df.columns:
    print(df["question"].duplicated().sum())

# 7. First 5 records
print("\n7. FIRST 5 RECORDS")
print(df.head().to_string())

# 8. Sample questions
print("\n8. SAMPLE QUESTIONS")

if "question" in df.columns:
    sample_questions = df["question"].dropna().sample(
        min(5, len(df)),
        random_state=42
    )

    for i, question in enumerate(sample_questions, 1):
        print(f"\n{i}. {question}")

# 9. Question length
if "question" in df.columns:
    df["question_length"] = df["question"].astype(str).str.len()

    print("\n9. QUESTION LENGTH")
    print(df["question_length"].describe())

# 10. Answer length
if "answer" in df.columns:
    df["answer_length"] = df["answer"].astype(str).str.len()

    print("\n10. ANSWER LENGTH")
    print(df["answer_length"].describe())

print("\n" + "=" * 60)
print("EDA COMPLETE")
print("=" * 60)