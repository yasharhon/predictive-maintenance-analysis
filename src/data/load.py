from polars import read_excel, DataFrame

def load_survival_data() -> DataFrame:
    return read_excel("data/dataSUV.xlsx")

def load_similarity_data() -> DataFrame:
    return read_excel("data/dataSIM.xlsx")
