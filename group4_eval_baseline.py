from sklearn.metrics import accuracy_score, confusion_matrix

# 🔹 Simulation (car STM32 pas encore connecté)
y_true = ["yes", "no", "yes", "yes", "no", "no", "yes"]
y_pred = ["yes", "no", "no", "yes", "no", "no", "yes"]

# 🔹 Accuracy
acc = accuracy_score(y_true, y_pred)
print("Accuracy =", acc)

# 🔹 Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=["yes", "no"])
print("\nConfusion Matrix:\n", cm)