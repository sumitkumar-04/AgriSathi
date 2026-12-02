import pandas as pd

df = pd.read_csv("kcc_qa_dataset.csv")

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nLanguages:")
print(df["answer_language"].value_counts().head(20))
print("\nQuery Types:")
print(df["QueryType"].value_counts().head(20))