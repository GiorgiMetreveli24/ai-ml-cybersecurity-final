import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split


def build_dataset():
    """Create a small, hard-coded spam/ham dataset."""
    emails = [
        # spam
        ("spam", "You have been selected to win a brand new iPhone. Click the link to claim now."),
        ("spam", "URGENT: Your mailbox is almost full. Verify your account to avoid deactivation."),
        ("spam", "Work from home and earn $5000 per week. Limited positions available."),
        ("spam", "Final notice: we owe you a tax refund. Submit your bank details today."),
        ("spam", "Win a free vacation for two by answering this short survey."),
        ("spam", "Get cheap medications without prescription, order online and save 80 percent."),
        ("spam", "Congratulations winner, you have been selected for a cash prize. Reply now."),
        ("spam", "Limited-time crypto investment, double your money in 48 hours."),
        ("spam", "Security alert: update your PayPal password using the link below."),
        ("spam", "Claim your free gift card before it expires tonight."),
        ("spam", "You are customer number 1000000. Click here for your reward."),
        ("spam", "Earn money fast sending promotional emails. No experience needed."),
        ("spam", "Access premium adult content instantly. No credit card required."),
        ("spam", "Cheap life insurance available, sign up before the deadline."),

        # ham (legitimate)
        ("ham", "Can we move tomorrow's standup meeting to 10:30?"),
        ("ham", "Here is the agenda for the security training next week."),
        ("ham", "Please review the attached penetration test report before Friday."),
        ("ham", "Lunch at 12 with the incident response team?"),
        ("ham", "The build finished successfully on the staging server."),
        ("ham", "Reminder: rotate your SSH keys and update the wiki."),
        ("ham", "Thanks for helping with the phishing awareness presentation."),
        ("ham", "I'll push the patch for the authentication bug this afternoon."),
        ("ham", "Your VPN account has been created. Use the portal to change the password."),
        ("ham", "Happy birthday! We left a small gift on your desk."),
        ("ham", "Could you check the firewall rules for the new subnet?"),
    ]
    labels, texts = zip(*emails)
    return list(texts), list(labels)


def encode_labels(labels):
    """Map 'ham' -> 0, 'spam' -> 1."""
    label_to_int = {"ham": 0, "spam": 1}
    return np.array([label_to_int[label] for label in labels])


def train_and_evaluate():
    texts, labels_str = build_dataset()
    y = encode_labels(labels_str)

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, y, test_size=0.3, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))

    X_train = vectorizer.fit_transform(X_train_texts)
    X_test = vectorizer.transform(X_test_texts)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nDetailed classification report:\n")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # Confusion matrix and plot
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["ham", "spam"])
    disp.plot()
    plt.title("Spam vs ham confusion matrix")
    plt.tight_layout()
    plt.savefig("task_3/confusion_matrix.png", dpi=200)
    print("Saved confusion_matrix.png")

    # Show a few example predictions
    examples = [
        "Free tickets to the security conference, click to register now",
        "Please send me the updated incident response plan",
        "Your account will be closed unless you verify your identity immediately",
    ]
    example_features = vectorizer.transform(examples)
    example_preds = clf.predict(example_features)

    print("\nExample predictions:")
    for text, pred in zip(examples, example_preds):
        label = "spam" if pred == 1 else "ham"
        print(f"- [{label}] {text}")


if __name__ == "__main__":
    train_and_evaluate()