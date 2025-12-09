import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Load shopping data from a CSV file `filename` and convert into a list of
    evidence lists and a list of labels. Return a tuple (evidence, labels).

    evidence should be a list of lists, where each list contains the
    following values, in order:
        - Administrative, an integer
        - Administrative_Duration, a floating point number
        - Informational, an integer
        - Informational_Duration, a floating point number
        - ProductRelated, an integer
        - ProductRelated_Duration, a floating point number
        - BounceRates, a floating point number
        - ExitRates, a floating point number
        - PageValues, a floating point number
        - SpecialDay, a floating point number
        - Month, an index from 0 (January) to 11 (December)
        - OperatingSystems, an integer
        - Browser, an integer
        - Region, an integer
        - TrafficType, an integer
        - VisitorType, an integer 0 (not returning) or 1 (returning)
        - Weekend, an integer 0 (if false) or 1 (if true)

    labels should be the corresponding list of labels, where each label
    is 1 if Revenue is true, and 0 otherwise.
    """
    #raise NotImplementedError

    evidence = []
    label = []
    with open(filename) as file:
        reader = csv.DictReader(file)
        
        for user in reader:
            user_evidence = []

            Administrative = int(user["Administrative"])
            user_evidence.append(Administrative)

            Administrative_Duration = float(user["Administrative_Duration"])
            user_evidence.append(Administrative_Duration)

            Informational = int(user["Informational"])
            user_evidence.append(Informational)

            Informational_Duration = float(user["Informational_Duration"])
            user_evidence.append(Informational_Duration)

            ProductRelated = int(user["ProductRelated"])
            user_evidence.append(ProductRelated)

            ProductRelated_Duration = float(user["ProductRelated_Duration"])
            user_evidence.append(ProductRelated_Duration)

            BounceRates = float(user["BounceRates"])
            user_evidence.append(BounceRates)

            ExitRates = float(user["ExitRates"])
            user_evidence.append(ExitRates)

            PageValues = float(user["PageValues"])
            user_evidence.append(PageValues)

            SpecialDay = float(user["SpecialDay"])
            user_evidence.append(SpecialDay)

            Month = user["Month"]
            months = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            user_evidence.append(months.index(Month))

            OperatingSystems = int(user["OperatingSystems"])
            user_evidence.append(OperatingSystems)

            Browser = int(user["Browser"])
            user_evidence.append(Browser)

            Region = int(user["Region"])
            user_evidence.append(Region)

            TrafficType = int(user["TrafficType"])
            user_evidence.append(TrafficType)

            VisitorType = user["VisitorType"]
            if VisitorType == "Returning_Visitor":
                user_evidence.append(1)
            else:
                user_evidence.append(0)

            Weekend = user["Weekend"]
            if Weekend == "FALSE":
                user_evidence.append(0)
            else:
                user_evidence.append(1)
            
            
            Revenue = user["Revenue"]
            if Revenue == "FALSE":
                label.append(0)
            else:
                label.append(1)

            evidence.append(user_evidence)

    
    return (evidence, label)
            


def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """
    #raise NotImplementedError

    model = KNeighborsClassifier(n_neighbors = 1)

    model.fit(evidence, labels)

    return model

def evaluate(labels, predictions):
    """
    Given a list of actual labels and a list of predicted labels,
    return a tuple (sensitivity, specificity).

    Assume each label is either a 1 (positive) or 0 (negative).

    `sensitivity` should be a floating-point value from 0 to 1
    representing the "true positive rate": the proportion of
    actual positive labels that were accurately identified.

    `specificity` should be a floating-point value from 0 to 1
    representing the "true negative rate": the proportion of
    actual negative labels that were accurately identified.
    """
    #raise NotImplementedError

    total_true = labels.count(1)
    total_false = labels.count(0)
    t = 0
    f = 0
    for label,prediction in zip(labels, predictions):

        if label == 1 and prediction == 1:
            t += 1
        
        if label == 0 and prediction == 0:
            f += 1

    sensitivity = (t/total_true)
    specificity = (f/total_false)

    return (sensitivity, specificity)



if __name__ == "__main__":
    main()
