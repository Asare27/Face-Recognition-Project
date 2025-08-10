import pandas as pd
import os

file_path = "books.csv"

if os.path.exists(file_path):
    books = pd.read_csv(file_path)
    print(books)
else:
    print(f"File '{file_path}' not found. Please check the file path.")
