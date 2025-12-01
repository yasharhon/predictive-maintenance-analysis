from polars import read_excel, DataFrame

def load_data() -> DataFrame:
    return read_excel("data/dataSUV.xlsx")
