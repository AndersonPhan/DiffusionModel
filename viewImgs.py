import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from DDPMScheduler import DDPMScheduler
from unetTraining import tensor_to_image


def show_forward_diffusion(num_images: int = 4, timesteps: list = [0, 250, 500, 750, 999]):
    """Show clean training images alongside their noised versions at several timesteps."""
    dataset = datasets.Flowers102(
        root='./', split='train', download=False,
        transform=transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
    )
    loader = DataLoader(dataset, batch_size=num_images, shuffle=True)
    x_clean, _ = next(iter(loader))

    scheduler = DDPMScheduler(num_time_steps=1000)
    cols = 1 + len(timesteps)  # clean column + one per timestep
    fig, axes = plt.subplots(num_images, cols, figsize=(cols * 2, num_images * 2))

    for row in range(num_images):
        # Column 0: clean image
        axes[row, 0].imshow(tensor_to_image(x_clean[row]))
        axes[row, 0].axis('off')
        if row == 0:
            axes[row, 0].set_title('clean', fontsize=9)

        # Remaining columns: image at each noise level
        for col, t in enumerate(timesteps, start=1):
            t_tensor = torch.tensor([t])
            a = scheduler.alpha[t_tensor].view(1, 1, 1)
            e = torch.randn_like(x_clean[row])
            x_noised = torch.sqrt(a) * x_clean[row] + torch.sqrt(1 - a) * e
            axes[row, col].imshow(tensor_to_image(x_noised))
            axes[row, col].axis('off')
            if row == 0:
                axes[row, col].set_title(f't={t}', fontsize=9)

    fig.suptitle('Before (clean) → After (noised) — what the model trains on', fontsize=11)
    plt.tight_layout()
    plt.savefig('./generated_images/forward_diffusion.png', dpi=150)
    plt.close()


if __name__ == '__main__':
    show_forward_diffusion()

    from unetTraining import inference
    inference(checkpoint_path='./checkpoints/flwrs_checkpoint5.98')
