"""
=========================================================
IRIS FLOWER CLASSIFICATION SYSTEM
=========================================================
A beginner-friendly, console-based Machine Learning project.

This project classifies Iris flowers into 3 species:
    1. Iris Setosa
    2. Iris Versicolor
    3. Iris Virginica

It uses 4 different Machine Learning algorithms:
    1. Logistic Regression
    2. Decision Tree Classifier
    3. K-Nearest Neighbors (KNN)
    4. Support Vector Machine (SVM)

Author : (Your Name)
=========================================================
"""

# ---------------------------------------------------------
# STEP 1: IMPORT ALL REQUIRED LIBRARIES
# ---------------------------------------------------------
import numpy as np                      # For numerical operations
import matplotlib.pyplot as plt         # For plotting graphs
import seaborn as sns                   # For nicer looking graphs (confusion matrix heatmap)

from sklearn.datasets import load_iris                  # The famous Iris dataset
from sklearn.model_selection import train_test_split    # To split data into train/test
from sklearn.preprocessing import StandardScaler        # To scale features

from sklearn.linear_model import LogisticRegression     # Algorithm 1
from sklearn.tree import DecisionTreeClassifier         # Algorithm 2
from sklearn.neighbors import KNeighborsClassifier       # Algorithm 3
from sklearn.svm import SVC                              # Algorithm 4

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ---------------------------------------------------------
# STEP 2: LOAD AND EXPLORE THE DATASET
# ---------------------------------------------------------
def load_dataset():
    """
    Loads the Iris dataset from sklearn and returns useful parts of it.
    """
    iris = load_iris()          # Load the built-in Iris dataset
    X = iris.data               # Features: sepal length, sepal width, petal length, petal width
    y = iris.target             # Target labels: 0 = Setosa, 1 = Versicolor, 2 = Virginica
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names


def display_dataset_info(X, y, feature_names, target_names):
    """
    Prints basic information about the dataset so the user understands
    what data the models are being trained on.
    """
    print("\n----------------- DATASET INFORMATION -----------------")
    print(f"Number of Samples   : {X.shape[0]}")
    print(f"Number of Features  : {X.shape[1]}")
    print(f"Feature Names       : {feature_names}")
    print(f"Target Class Names  : {list(target_names)}")
    print("---------------------------------------------------------")


# ---------------------------------------------------------
# STEP 3: DATA PREPROCESSING (TRAIN-TEST SPLIT + SCALING)
# ---------------------------------------------------------
def preprocess_data(X, y):
    """
    Splits the dataset into training (80%) and testing (20%) sets,
    and scales the features using StandardScaler.

    Scaling is important for algorithms like Logistic Regression, KNN,
    and SVM because they are sensitive to the range of feature values.
    Decision Tree does not strictly need scaling, but scaling does not
    hurt it either, so we use the same scaled data for consistency.
    """
    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create a StandardScaler object
    scaler = StandardScaler()

    # Fit the scaler ONLY on training data, then transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ---------------------------------------------------------
# STEP 4: MODEL CREATION
# ---------------------------------------------------------
def get_model(choice):
    """
    Returns a fresh, untrained model object based on the user's menu choice.
    """
    if choice == '1':
        return LogisticRegression(max_iter=200), "Logistic Regression"
    elif choice == '2':
        return DecisionTreeClassifier(random_state=42), "Decision Tree"
    elif choice == '3':
        return KNeighborsClassifier(n_neighbors=5), "KNN"
    elif choice == '4':
        return SVC(kernel='linear', probability=True, random_state=42), "SVM"
    else:
        return None, None


# ---------------------------------------------------------
# STEP 5: MODEL TRAINING
# ---------------------------------------------------------
def train_model(model, X_train, y_train):
    """
    Trains (fits) the given model on the training data.
    """
    print("\nTraining model...")
    model.fit(X_train, y_train)
    print("Model trained successfully.\n")
    return model


# ---------------------------------------------------------
# STEP 6: MODEL EVALUATION
# ---------------------------------------------------------
def evaluate_model(model, X_test, y_test, target_names, model_name):
    """
    Evaluates the trained model on the test data and prints all
    important metrics: Accuracy, Precision, Recall, F1-Score,
    Classification Report, and Confusion Matrix.
    """
    # Get predictions on the test set
    y_pred = model.predict(X_test)

    # Calculate metrics (using 'macro' average since we have 3 classes)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')

    print(f"\n----------------- EVALUATION: {model_name} -----------------")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    print("---------------------------------------------------------")

    # Plot the confusion matrix as a heatmap
    plot_confusion_matrix(cm, target_names, model_name)

    return accuracy


def plot_confusion_matrix(cm, target_names, model_name):
    """
    Displays the confusion matrix as a simple, easy-to-read heatmap.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# STEP 7: MANUAL PREDICTION (USER INPUT)
# ---------------------------------------------------------
def get_valid_float(prompt):
    """
    Keeps asking the user for input until a valid positive float is entered.
    This is our input validation + error handling step.
    """
    while True:
        try:
            value = float(input(prompt))
            if value <= 0:
                print("Please enter a positive number greater than 0.")
                continue
            return value
        except ValueError:
            print("Invalid input! Please enter a numeric value (e.g., 5.1).")


def predict_new_flower(model, scaler, target_names, model_name):
    """
    Asks the user to manually enter flower measurements and predicts
    the species using the trained model.
    """
    print(f"\n----- Predict a New Flower using {model_name} -----")
    sepal_length = get_valid_float("Enter Sepal Length (cm): ")
    sepal_width = get_valid_float("Enter Sepal Width (cm): ")
    petal_length = get_valid_float("Enter Petal Length (cm): ")
    petal_width = get_valid_float("Enter Petal Width (cm): ")

    # Arrange the input into the shape the model expects: [[a, b, c, d]]
    new_sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Scale the new sample using the SAME scaler used for training data
    new_sample_scaled = scaler.transform(new_sample)

    # Predict the class (0, 1, or 2)
    prediction = model.predict(new_sample_scaled)[0]
    predicted_flower = target_names[prediction]

    print(f"\nPredicted Flower : {predicted_flower.upper()}")

    # If the model supports probability estimates, show confidence
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(new_sample_scaled)[0]
        confidence = max(probabilities) * 100
        print(f"Confidence       : {confidence:.2f}%")
    else:
        print("Confidence       : Not available for this model")


# ---------------------------------------------------------
# STEP 8: RUN A SINGLE ALGORITHM (FULL WORKFLOW)
# ---------------------------------------------------------
def run_single_algorithm(choice, X, y, feature_names, target_names):
    """
    Runs the complete workflow for one selected algorithm:
    preprocessing -> training -> evaluation -> manual prediction.
    """
    model, model_name = get_model(choice)
    if model is None:
        print("Invalid choice!")
        return

    # Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    # Train the model
    model = train_model(model, X_train, y_train)

    # Evaluate the model
    evaluate_model(model, X_test, y_test, target_names, model_name)

    # Allow the user to test multiple flowers without restarting
    while True:
        predict_new_flower(model, scaler, target_names, model_name)
        again = input("\nDo you want to test another flower? (y/n): ").strip().lower()
        if again != 'y':
            break

    press_enter_to_continue()


# ---------------------------------------------------------
# STEP 9: COMPARE ALL ALGORITHMS
# ---------------------------------------------------------
def compare_all_algorithms(X, y, feature_names, target_names):
    """
    Trains all four algorithms, compares their accuracy, prints a
    comparison table, and shows a bar graph of accuracies.
    """
    print("\n===== COMPARING ALL ALGORITHMS =====")

    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    algorithm_choices = ['1', '2', '3', '4']
    results = {}  # Dictionary to store model_name -> accuracy

    for choice in algorithm_choices:
        model, model_name = get_model(choice)
        model = train_model(model, X_train, y_train)
        accuracy = evaluate_model(model, X_test, y_test, target_names, model_name)
        results[model_name] = accuracy * 100

    # Print comparison table
    print("\n----------------- ACCURACY COMPARISON TABLE -----------------")
    print(f"{'Algorithm':<20}{'Accuracy':>10}")
    print("-" * 32)
    for name, acc in results.items():
        print(f"{name:<20}{acc:>9.2f}%")
    print("---------------------------------------------------------------")

    # Plot bar graph comparing accuracies
    plot_accuracy_comparison(results)

    press_enter_to_continue()


def plot_accuracy_comparison(results):
    """
    Displays a bar chart comparing the accuracy of all algorithms.
    """
    names = list(results.keys())
    accuracies = list(results.values())

    plt.figure(figsize=(7, 5))
    bars = plt.bar(names, accuracies, color=['#4C72B0', '#DD8452', '#55A868', '#C44E52'])
    plt.title("Accuracy Comparison of Algorithms")
    plt.xlabel("Algorithm")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)

    # Add accuracy value labels on top of each bar
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                  f"{acc:.2f}%", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# STEP 10: HELPER / UI FUNCTIONS
# ---------------------------------------------------------
def press_enter_to_continue():
    """
    Pauses the program until the user presses Enter.
    """
    input("\nPress Enter to continue...")


def print_welcome_banner():
    """
    Prints a nice welcome banner when the program starts.
    """
    print("=" * 55)
    print("        IRIS FLOWER CLASSIFICATION SYSTEM")
    print("=" * 55)
    print("Welcome! This program uses Machine Learning to classify")
    print("Iris flowers into Setosa, Versicolor, or Virginica.")
    print("=" * 55)


def print_menu():
    """
    Prints the main menu options.
    """
    print("\n===== IRIS FLOWER CLASSIFICATION =====")
    print("1. Logistic Regression")
    print("2. Decision Tree")
    print("3. KNN")
    print("4. SVM")
    print("5. Compare All Algorithms")
    print("6. Exit")
    print("=" * 39)


def confirm_exit():
    """
    Asks the user to confirm before exiting the program.
    """
    confirmation = input("Are you sure you want to exit? (y/n): ").strip().lower()
    return confirmation == 'y'


# ---------------------------------------------------------
# STEP 11: MAIN PROGRAM (ENTRY POINT)
# ---------------------------------------------------------
def main():
    """
    The main function that runs the entire console application.
    """
    print_welcome_banner()

    # Load the dataset once at the start
    X, y, feature_names, target_names = load_dataset()
    display_dataset_info(X, y, feature_names, target_names)

    while True:
        print_menu()
        choice = input("Enter your choice: ").strip()

        if choice in ['1', '2', '3', '4']:
            run_single_algorithm(choice, X, y, feature_names, target_names)

        elif choice == '5':
            compare_all_algorithms(X, y, feature_names, target_names)

        elif choice == '6':
            if confirm_exit():
                print("\nThank you for using the Iris Flower Classification System!")
                print("Goodbye!")
                break
            else:
                continue

        else:
            print("\nInvalid choice! Please enter a number between 1 and 6.")
            press_enter_to_continue()


# ---------------------------------------------------------
# STEP 12: RUN THE PROGRAM
# ---------------------------------------------------------
if __name__ == "__main__":
    main()