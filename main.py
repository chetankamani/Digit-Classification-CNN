# write code for the main function here as i will use thi main function to call the train and eval functions
import torch

import torch

from model import CNN
from train import train_model
from eval import evaluate
from data import load_mnist
import torch.nn as nn
import torch.optim as optim
def main():
    model = CNN()
    print("Model initialized.")
    print("type(model):", type(model))
    train_loader, test_loader = load_mnist()
    print("Data loaders created.")
    criterion = nn.CrossEntropyLoss()
    print("Loss function defined.")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    print("Optimizer initialized.")
    train_model(model, train_loader, criterion, optimizer)
    print("Training completed.")
    evaluate(model, test_loader)
    print("Evaluation completed.")
    # save the model
    torch.save(model.state_dict(), 'mnist_cnn.pth')
    print("Model saved to mnist_cnn.pth")
if __name__ == "__main__":
    main()