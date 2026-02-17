def detect_bias(protected_test, y_test, predictions):

    import pandas as pd
    from sklearn.metrics import accuracy_score

    df_results = pd.DataFrame({
        "sex": protected_test.values,
        "actual": y_test.values,
        "predicted": predictions
    })

    print("\nModel Accuracy:", accuracy_score(y_test, predictions))

    bias = df_results.groupby("sex")["predicted"].mean()

    print("\nPredicted >50K Rate by Gender:")
    print(bias)

    diff = bias.max() - bias.min()
    print(f"\nApproval Rate Difference: {diff:.2f}")

    if "Female" in bias and "Male" in bias:
        di = bias["Female"] / bias["Male"]
        print(f"Disparate Impact Ratio: {di:.2f}")

        if di < 0.8:
            print("⚠ Disparate Impact Detected (Below 0.8 Rule)")
        else:
            print("No strong disparate impact detected.")