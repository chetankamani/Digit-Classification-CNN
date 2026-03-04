# write MNIST evaluation code here
import torch
def evaluate(model, test_loader):
    print("Evaluating model on test set...")
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    print("Evaluation completed.")
    print(f'Accuracy on test set: {accuracy * 100:.2f}%')