import pandas as pd
import numpy as np

df = pd.read_csv(r"D:\Heart Failure Prediction Dataset\heart.csv")
print("="*60)
print(" BASIC SHAPE INFO")
print("="*60)
print(f"عدد الصفوف (Rows): {df.shape[0]}")
print(f"عدد الأعمدة (Columns): {df.shape[1]}")


print("\n" + "="*60)
print(" CLASS INFORMATION")
print("="*60)

target_col = "HeartDisease"

num_classes = df[target_col].nunique()
print(f"عدد الكلاسات: {num_classes}\n")

class_counts = df[target_col].value_counts().sort_index()
print("عدد العينات في كل كلاس:")
for cls, count in class_counts.items():
    print(f"  Class {cls} → {count} عينة")


print("\n" + "="*60)
print("FEATURE TYPES")
print("="*60)

numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

print(f"عدد الأعمدة الرقمية: {len(numerical_cols)}")
print(numerical_cols)

print(f"\nعدد الأعمدة النصية: {len(categorical_cols)}")
print(categorical_cols)


print("\n" + "="*60)
print("DATA CLEANING")
print("="*60)

cols_with_zero_issue = ["RestingBP", "Cholesterol"]

for col in cols_with_zero_issue:
    zero_count = (df[col] == 0).sum()
    if zero_count > 0:
        median_val = df[col].median()
        df.loc[df[col] == 0, col] = median_val
        print(f"تم تعويض {zero_count} قيمة صفرية في {col} بالـ Median ({median_val})")


print("\n" + "="*60)
print("ENCODING CATEGORICAL FEATURES")
print("="*60)

df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print(f"عدد الأعمدة بعد الترميز: {df_encoded.shape[1]}")


print("\n" + "="*60)
print("FINAL DATA STATUS")
print("="*60)

print(f"عدد الصفوف النهائي: {df_encoded.shape[0]}")
print(f"عدد الأعمدة النهائي: {df_encoded.shape[1]}")
print("قيم مفقودة:", df_encoded.isnull().sum().sum())
print("الداتا جاهزة للنمذجة ")




output_file = "heart_clean_encoded.csv"

df_encoded.to_csv(output_file, index=False, encoding="utf-8")

print("="*60)
print("DATA SAVED SUCCESSFULLY")
print("="*60)
print(f"تم حفظ الداتا النظيفة في الملف: {output_file}")
print(f"عدد الصفوف: {df_encoded.shape[0]}")
print(f"عدد الأعمدة: {df_encoded.shape[1]}")
