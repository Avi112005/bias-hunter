import pandas as pd

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

    columns = [
        "age","workclass","fnlwgt","education","education_num",
        "marital_status","occupation","relationship","race","sex",
        "capital_gain","capital_loss","hours_per_week","native_country","income"
    ]

    df = pd.read_csv(url, names=columns, na_values=" ?", skipinitialspace=True)

    df.dropna(inplace=True)

    df["income"] = df["income"].map({">50K": 1, "<=50K": 0})

    return df