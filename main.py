from data_loader import load_data
from model import train_model
from bias_detector import detect_bias

def main():

    print("Loading dataset...")
    df = load_data()

    print("Training model...")
    model, X_test, y_test, predictions, protected_test = train_model(df)

    print("Detecting bias...")
    detect_bias(protected_test, y_test, predictions)

    print("\nSuggested Mitigation:")
    print("1. Remove 'sex' feature during training.")
    print("2. Apply reweighting to balance classes.")
    print("3. Use fairness-aware algorithms (Fairlearn).")
    print("4. Adjust decision threshold per group.")

if __name__ == "__main__":
    main()