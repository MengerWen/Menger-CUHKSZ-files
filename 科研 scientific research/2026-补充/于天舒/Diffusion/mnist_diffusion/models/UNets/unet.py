from .unet_parts import *




class UNet(nn.Module):
    def __init__(self, config):
        super(UNet, self).__init__()
        self.bilinear = config.bilinear
        self.n_steps = config.num_diffusion_timesteps

        self.inc = (DoubleConv(config.input_channels, 64))
        self.down1 = (Down(64, 128))
        self.down2 = (Down(128, 256))
        self.down3 = (Down(256, 512))
        factor = 2 if self.bilinear else 1
        self.down4 = (Down(512, 1024 // factor))
        self.up1 = (Up(1024, 512 // factor, self.bilinear))
        self.up2 = (Up(512, 256 // factor, self.bilinear))
        self.up3 = (Up(256, 128 // factor, self.bilinear))
        self.up4 = (Up(128, 64, self.bilinear))
        self.outc = (OutConv(64, config.output_classes))

        self.label_embedding = nn.Embedding(config.n_class, 128)
        self.t_embedding = nn.Embedding(self.n_steps, 1024 // 2 - 128)
        self.feature_nn = nn.Linear(1024 + 1024 // 2, 1024)
        
    def forward(self, x, y, t):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        # x5.shape == (batch_size, 1024, 1, 1)

        x5 = torch.concatenate([
            x5.squeeze(dim=-1).squeeze(dim=-1),
            self.label_embedding(y),
            self.t_embedding(t)
        ], dim=1)

        x5 = self.feature_nn(x5).unsqueeze(dim=-1).unsqueeze(dim=-1)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits