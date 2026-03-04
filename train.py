# i will pass model to this train function and train it on MNIST dataset
import torch
import torch.nn as nn
import torch.optim as optim
from data import load_mnist
def train_model(model, train_loader, criterion, optimizer, epochs=5):
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}')
    print("Training finished.")
