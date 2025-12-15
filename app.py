import streamlit as st
import torch
import torch.nn as nn
from torchvision.transforms import transforms
from PIL import Image
class MyNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.model=nn.Sequential(
        nn.Conv2d(3,32,3,padding='same'),
        nn.ReLU(),
        nn.MaxPool2d(2,2),

        nn.Conv2d(32,64,3,padding='same'),
        nn.ReLU(),
        nn.MaxPool2d(2,2),

        nn.Flatten(),
        nn.Linear(64*8*8,128),
        nn.ReLU(),
        nn.Linear(128,64),
        nn.ReLU(),
        nn.Linear(64,10)
    )
  def forward(self,x):
    return self.model(x)

state_dict = torch.load('model_cifar_savedict.pth', map_location=torch.device('cpu'))
model = MyNN() # Initialize your model first
model.load_state_dict(state_dict)

new_transform=transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

def load_image(image_path):
  image=Image.open(image_path)
  image=new_transform(image)
  image=image.unsqueeze(0)
  return image

class_names=['plane','car','bird','cat','deer','dog','frog','horse','ship','truck']

st.title("Class prediction on CIFAR dataset")

st.write("Upload the picture to make prediction")
uploaded_file = st.file_uploader(
    "Choose an image (e.g., JPG, PNG)",
    type=['png', 'jpg', 'jpeg','webp']
)
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.')
    st.write("")
    st.write("Classifying...")
    
    model.eval()
    with torch.no_grad():
      image1=new_transform(image)
      image2=image1.unsqueeze(0)
      out=model(image2)
      _,pred=torch.max(out,1)
      st.success(f"This image is of {class_names[pred.item()]}")