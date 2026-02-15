import torch
import os
import sys 
from PIL import Image
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from src.models.cyclegan_gan_model import CycleGANModel
from src.models.discriminator import Discriminator
from src.models.generator_resnet import GeneratorResNet
from torchvision import transforms
import matplotlib.pyplot as plt



DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CHECKPOINT = os.path.join(parent_dir, 'checkpoints', 'cyclegan_v1(no_aug).pth')
TEST_DIR = os.path.join(parent_dir, 'data', 'processed', 'test', 'young')
RESULTS_DIR = os.path.join(parent_dir, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

model = CycleGANModel(GeneratorResNet, Discriminator, DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.to(DEVICE)
model.eval()

test_images =sorted(os.listdir(TEST_DIR))[:5]

fig, axes = plt.subplots(5, 2, figsize=(10, 25))

for i, img_name in enumerate(test_images):
    img = Image.open(os.path.join(TEST_DIR, img_name)).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        fake = model.G_AB(tensor)

    fake_img = fake.squeeze(0).cpu() * 0.5 + 0.5
    fake_img = fake_img.clamp(0, 1).permute(1, 2, 0).numpy()

    axes[i, 0].imshow(img)
    axes[i, 0].set_title('Input Young MSCs')
    axes[i, 0].axis('off')
    axes[i, 1].imshow(fake_img)
    axes[i, 1].set_title('Generated Senescent MSCs')
    axes[i, 1].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'cyclegan_results.png'), dpi=150)

        