# Digit Classification with CNN

# load the pre-trainded model

import torch

from model import CNN


# load the pre-trained model
model=CNN()
model.load_state_dict(torch.load('mnist_cnn.pth', weights_only=True))
model.eval()
print("Model loaded and ready for inference.")


#transform the input image to tensor and normalize it
from PIL import Image
import torchvision.transforms as transforms
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
        transforms.Resize((28, 28)),  # Resize to 28x28
        transforms.ToTensor(),  # Convert to tensor
        transforms.Normalize((0.1307,), (0.3081,))  # Normalize with MNIST mean and std
    ])
    image = Image.open(image_path)
    return transform(image).unsqueeze(0)  # Add batch dimension 

# predict the class of the input image
def predict(image_path):
    input_tensor = preprocess_image(image_path)
    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = torch.argmax(output, dim=1).item()
    return predicted_class
# example usage
image_path = 'nine.png'  # replace with your image path
predicted_digit = predict(image_path)   
print(f'Predicted digit: {predicted_digit}')
