"""
VariationalAutoEncoder for MNIST Dataset

このプログラムは、MNISTデータセットを使用して変分オートエンコーダー(VAE)モデルを訓練するものである。
VAEは入力データを低次元の潜在空間の確率分布にエンコードし、その分布からサンプリングした点で元のデータを復元するように学習する。
訓練後、モデルの重みとハイパーパラメータが日時を含むファイル名で保存される。

使用方法:
    python vae.py --epochs 100 --batch_size 256 --lr 0.001 --latent_dim 10

作成者: Haru Nakamura
"""

import torch 
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from datetime import datetime
import random

from argparse import ArgumentParser

class VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_log_var = nn.Linear(128, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid() # ピクセル値(0-1)の範囲に収める
        )
        
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """再パラメータ化トリック"""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z)
        return x_hat, mu, log_var
    
def setup_all_seed(seed: int | None = 1):
    if seed is None:
        return 
    
    # pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    
    
def arg_parser():
    parser = ArgumentParser(
        description="MNISTデータセットを使用した変分オートエンコーダー(VAE)の訓練プログラム。"
                   "入力画像を低次元の潜在空間の確率分布にエンコードし、元の画像に復元するモデルを学習する。",
        epilog="例: python vae.py --epochs 50 --batch_size 128 --lr 0.001 --latent_dim 20"
    )
    
    parser.add_argument("--seed", type=int, default=1, 
                       help="乱数シード値 (デフォルト: 1)")
    parser.add_argument("--epochs", type=int, default=100,
                       help="訓練エポック数 (デフォルト: 100)")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="バッチサイズ (デフォルト: 256)")
    parser.add_argument("--lr", type=float, default=0.001,
                       help="学習率 (デフォルト: 0.001)")
    parser.add_argument("--input_size", type=int, default=28*28,
                       help="入力画像のサイズ (デフォルト: 784)")
    parser.add_argument("--latent_dim", type=int, default=10,
                       help="潜在空間の次元数 (デフォルト: 10)")
    
    return parser

def loss_function(recon_x, x, mu, log_var):
    # 再構成誤差 (MSE)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    # KLダイバージェンス
    kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + kld, recon_loss, kld

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = arg_parser()
    args = parser.parse_args()
    input_size = args.input_size
    latent_dim = args.latent_dim
    batch_size = args.batch_size
    seed = args.seed
    lr = args.lr
    num_epochs = args.epochs
    
    setup_all_seed(seed)
    #訓練データ
    train_dataset = torchvision.datasets.MNIST(root='./data',
                                            train=True,
                                            transform=transforms.ToTensor(),
                                            download = True)
    #検証データ
    test_dataset = torchvision.datasets.MNIST(root='./data',
                                            train=False,
                                            transform=transforms.ToTensor(),
                                            download = True)

    #データローダー
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                            batch_size=batch_size,
                                            shuffle=True)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                            batch_size=batch_size,
                                            shuffle=True)



    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = VariationalAutoEncoder(input_size, latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {'loss': [], 'recon_loss': [], 'kld': []}

    # 訓練ループ
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_recon_loss = 0
        total_kld = 0
        # 各バッチに対して訓練
        for i, (images, _) in enumerate(train_loader):
            images = images.view(-1, 28*28).to(device)
            
            recons, mu, log_var = model(images)
            loss, recon_loss, kld = loss_function(recons, images, mu, log_var)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kld += kld.item()
        avg_loss = total_loss / len(train_loader.dataset)
        avg_recon_loss = total_recon_loss / len(train_loader.dataset)
        avg_kld = total_kld / len(train_loader.dataset)
        history['loss'].append(avg_loss)
        history['recon_loss'].append(avg_recon_loss)
        history['kld'].append(avg_kld)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}, Recon Loss: {avg_recon_loss:.4f}, KL Div: {avg_kld:.4f}")

    # モデルの重みとハイパーパラメータを一緒に保存
    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparameters': {
            'seed': seed,
            'epochs': num_epochs,
            'batch_size': batch_size,
            'lr': lr,
            'input_size': input_size,
            'latent_dim': latent_dim
        },
        'loss_history': history['loss'],
        'timestamp': timestamp
    }, f"model_{timestamp}.pth")
        
    print("Generating new images...")
model.eval()  # モデルを評価モードに切り替え

# 生成した画像を表示
with torch.no_grad():
    # 生成する画像の数
    sample_size = 64
    # 潜在空間からランダムにサンプリング
    z = torch.randn(sample_size, latent_dim).to(device)
    # サンプリングした点から画像を生成
    generated_images = model.decoder(z)
    # 画像の形状を (64, 1, 28, 28) に戻す
    generated_images = generated_images.view(sample_size, 1, 28, 28)

# 生成した画像をグリッド表示
grid_img = torchvision.utils.make_grid(generated_images.cpu(), nrow=8, padding=2, normalize=True)
plt.figure(figsize=(8, 8))
plt.imshow(grid_img.permute(1, 2, 0))
plt.title("Generated Images")
plt.axis('off')
plt.show()

# 損失のプロット
plt.figure() # 新しい図を作成
plt.plot(history['loss'], label="Total Loss")
plt.plot(history['recon_loss'], label="Recon Loss (MSE)")
plt.plot(history['kld'], label="KL Divergence")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss History")
plt.legend()
plt.show()

# テストデータに対する再構成誤差とKLダイバージェンスを計算
test_recon_loss = 0
test_kld = 0
model.eval()
with torch.no_grad():
    for images, _ in test_loader:
        images = images.view(-1, 28*28).to(device)
        recons, mu, log_var = model(images)
        _, recon_loss, kld = loss_function(recons, images, mu, log_var)
        test_recon_loss += recon_loss.item()
        test_kld += kld.item()
avg_test_recon_loss = test_recon_loss / len(test_loader.dataset)
avg_test_kld = test_kld / len(test_loader.dataset)
print(f"Test Recon Loss: {avg_test_recon_loss:.4f}, Test KL Div: {avg_test_kld:.4f}")

# テストデータからランダムに2枚選ぶ
model.eval()
with torch.no_grad():
    # テストデータ全体を1つのテンソルにまとめる
    test_images, _ = next(iter(torch.utils.data.DataLoader(test_dataset, batch_size=len(test_dataset))))
    indices = random.sample(range(len(test_images)), 2)
    selected_images = test_images[indices].view(-1, 28*28).to(device)
    
    # 再構成画像を生成
    recons, _, _ = model(selected_images)
    recons = recons.view(-1, 1, 28, 28).cpu()

# 元画像と再構成画像を並べて表示
plt.figure(figsize=(6, 4))
for i in range(2):
    # 元画像
    plt.subplot(2, 2, i*2+1)
    plt.imshow(test_images[indices[i]].squeeze(), cmap='gray')
    plt.title("Original")
    plt.axis('off')
    # 再構成画像
    plt.subplot(2, 2, i*2+2)
    plt.imshow(recons[i].squeeze(), cmap='gray')
    plt.title("Reconstructed")
    plt.axis('off')
plt.tight_layout()
plt.show()
print("Generating new images...")
model.eval()
with torch.no_grad():
    sample_size = 64
    z = torch.randn(sample_size, latent_dim).to(device)
    generated_images = model.decoder(z)
    generated_images = generated_images.view(sample_size, 1, 28, 28)
grid_img = torchvision.utils.make_grid(generated_images.cpu(), nrow=8, padding=2, normalize=True)
plt.figure(figsize=(8, 8))
plt.imshow(grid_img.permute(1, 2, 0))
plt.title("Generated Images")
plt.axis('off')
plt.show()