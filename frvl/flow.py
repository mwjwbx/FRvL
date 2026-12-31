import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import roots_legendre
import numpy as np
import math
import os


class SinusoidalPosEmb(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiTBlock(nn.Module):

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
            nn.Dropout(dropout),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(
            c
        ).chunk(6, dim=1)
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        (attn_out, _) = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        mlp_out = self.mlp(x_norm)
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x


class DiT(nn.Module):

    def __init__(
        self,
        input_dim,
        cond_dim=0,
        phys_dim=0,
        embed_dim=256,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        max_len=1024,
        dropout=0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.phys_dim = phys_dim
        self.embed_dim = embed_dim
        self.token_embed = nn.Linear(self.input_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        self.t_embedder = nn.Sequential(
            SinusoidalPosEmb(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        if phys_dim > 0:
            self.phys_embedder = nn.Sequential(
                nn.Linear(phys_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
            )
        self.blocks = nn.ModuleList(
            [DiTBlock(embed_dim, num_heads, mlp_ratio, dropout=dropout) for _ in range(depth)]
        )
        self.final_layer = nn.Sequential(
            nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-06),
            nn.Linear(embed_dim, input_dim),
        )
        self.initialize_weights()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        import math

        pos_embed = self._get_sinusoidal_pos_embed(self.pos_embed.shape[1], self.embed_dim)
        self.pos_embed.data.copy_(pos_embed.unsqueeze(0))
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer[-1].weight, 0)
        nn.init.constant_(self.final_layer[-1].bias, 0)

    def _get_sinusoidal_pos_embed(self, num_pos, dim):
        import math

        position = torch.arange(num_pos).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(num_pos, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x, t, condition=None, phys_params=None, control_features=None, **kwargs):
        N_target = x.shape[1]
        x_emb = self.token_embed(x) + self.pos_embed[:, :N_target, :]
        t_emb = self.t_embedder(t)
        if self.phys_dim > 0 and phys_params is not None:
            t_emb = t_emb + self.phys_embedder(phys_params)
        for i, block in enumerate(self.blocks):
            if control_features is not None and i < len(control_features):
                x_emb = x_emb + control_features[i]
            x_emb = block(x_emb, t_emb)
        return self.final_layer(x_emb)


class UNet(nn.Module):
    """
    Simple UNet for 1D/2D Flow Matching.
    """

    def __init__(
        self, input_dim, cond_dim, base_dim=64, dim_mults=[1, 2, 4], spatial_dim=1, phys_dim=0
    ):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.input_dim = input_dim
        self.phys_dim = phys_dim
        total_in_channels = input_dim + cond_dim
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, base_dim * 4),
            nn.Mish(),
            nn.Linear(base_dim * 4, base_dim),
        )
        if phys_dim > 0:
            self.phys_mlp = nn.Sequential(
                nn.Linear(phys_dim, base_dim), nn.SiLU(), nn.Linear(base_dim, base_dim)
            )
        dims = [base_dim * m for m in dim_mults]
        if spatial_dim == 1:
            Conv = nn.Conv1d
            ConvTrans = nn.ConvTranspose1d
            Norm = nn.GroupNorm
        elif spatial_dim == 2:
            Conv = nn.Conv2d
            ConvTrans = nn.ConvTranspose2d
            Norm = nn.GroupNorm
        else:
            raise NotImplementedError
        self.init_conv = Conv(total_in_channels, base_dim, 3, padding=1)
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        in_c = base_dim
        for dim in dims:
            self.downs.append(
                nn.ModuleList(
                    [
                        Conv(in_c, dim, 3, stride=2, padding=1),
                        Norm(8, dim),
                        nn.SiLU(),
                        Conv(dim, dim, 3, padding=1),
                        Norm(8, dim),
                        nn.SiLU(),
                    ]
                )
            )
            in_c = dim
        mid_dim = dims[-1]
        self.mid_block = nn.Sequential(
            Conv(mid_dim, mid_dim, 3, padding=1),
            Norm(8, mid_dim),
            nn.SiLU(),
            Conv(mid_dim, mid_dim, 3, padding=1),
            Norm(8, mid_dim),
            nn.SiLU(),
        )
        for dim in reversed(dims):
            self.ups.append(
                nn.ModuleList(
                    [
                        ConvTrans(in_c, dim, 4, stride=2, padding=1),
                        Norm(8, dim),
                        nn.SiLU(),
                        Conv(dim * 2, dim, 3, padding=1),
                        Norm(8, dim),
                        nn.SiLU(),
                    ]
                )
            )
            in_c = dim
        self.final_conv = Conv(base_dim, input_dim, 3, padding=1)

    def forward(self, x, t, condition=None, phys_params=None, **kwargs):
        t_emb = self.time_mlp(t)
        if self.phys_dim > 0:
            if phys_params is None:
                raise ValueError("phys_params required but not provided")
            t_emb = t_emb + self.phys_mlp(phys_params)
        if condition is not None:
            x = torch.cat([x, condition], dim=1)
        x = self.init_conv(x)
        if self.spatial_dim == 1:
            x = x + t_emb[:, :, None]
        else:
            x = x + t_emb[:, :, None, None]
        skips = []
        for conv_down, norm1, act1, conv2, norm2, act2 in self.downs:
            skips.append(x)
            x = conv_down(x)
            x = norm1(x)
            x = act1(x)
            x = conv2(x)
            x = norm2(x)
            x = act2(x)
        x = self.mid_block(x)
        for conv_up, norm1, act1, conv2, norm2, act2 in self.ups:
            skip = skips.pop()
            x = conv_up(x)
            x = norm1(x)
            x = act1(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = conv2(x)
            x = norm2(x)
            x = act2(x)
        return self.final_conv(x)


class ControlNetDiT(nn.Module):

    def __init__(self, base_dit: DiT):
        super().__init__()
        self.token_embed = nn.Linear(base_dit.input_dim, base_dit.embed_dim)
        self.token_embed.load_state_dict(base_dit.token_embed.state_dict())
        self.pos_embed = nn.Parameter(base_dit.pos_embed.data.clone())
        self.t_embedder = base_dit.t_embedder
        self.phys_embedder = base_dit.phys_embedder if base_dit.phys_dim > 0 else None
        self.cond_proj = nn.Sequential(
            nn.Linear(base_dit.input_dim, base_dit.embed_dim),
            nn.SiLU(),
            nn.Linear(base_dit.embed_dim, base_dit.embed_dim),
        )
        nn.init.constant_(self.cond_proj[-1].weight, 0)
        nn.init.constant_(self.cond_proj[-1].bias, 0)
        self.blocks = nn.ModuleList(
            [
                DiTBlock(base_dit.embed_dim, base_dit.blocks[0].attn.num_heads, dropout=0.0)
                for _ in range(len(base_dit.blocks))
            ]
        )
        self.blocks.load_state_dict(base_dit.blocks.state_dict())
        self.control_projs = nn.ModuleList(
            [nn.Linear(base_dit.embed_dim, base_dit.embed_dim) for _ in range(len(base_dit.blocks))]
        )
        for proj in self.control_projs:
            nn.init.constant_(proj.weight, 0)
            nn.init.constant_(proj.bias, 0)

    def forward(self, x, c, t, phys_params=None):
        N = x.shape[1]
        x_emb = self.token_embed(x) + self.pos_embed[:, :N, :]
        c_emb = self.cond_proj(c)
        x_emb = x_emb + c_emb
        t_emb = self.t_embedder(t)
        if self.phys_embedder is not None and phys_params is not None:
            t_emb = t_emb + self.phys_embedder(phys_params)
        control_features = []
        for i, block in enumerate(self.blocks):
            x_emb = block(x_emb, t_emb)
            control_features.append(self.control_projs[i](x_emb))
        return control_features


class ConditionalFlowMatching(nn.Module):

    def __init__(
        self,
        is_controlnet=False,
        backbone_type="dit",
        backbone_config={},
        sigma_min=0.0001,
        latent_format="token",
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.backbone_type = backbone_type
        self.latent_format = latent_format
        self.is_controlnet = is_controlnet
        if "spatial_dim" in backbone_config and backbone_type in [
            "dit",
            "dit_token",
            "dit_token_cond",
        ]:
            del backbone_config["spatial_dim"]
        if backbone_type in ["dit", "dit_token", "dit_token_cond"]:
            self.backbone = DiT(**backbone_config)
            if is_controlnet:
                for param in self.backbone.parameters():
                    param.requires_grad = False
                self.controlnet = ControlNetDiT(self.backbone)
        elif backbone_type == "unet":
            self.backbone = UNet(**backbone_config)
        else:
            raise ValueError(f"Unknown backbone type: {backbone_type}")

    def compute_loss(self, x1, condition=None, phys_params=None):
        import torch.nn.functional as F

        b = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(b, device=x1.device).type_as(x1)
        t_view = t.view(b, *[1] * (x1.ndim - 1))
        x_t = (1 - t_view) * x0 + t_view * x1
        v_target = x1 - x0
        control_features = None
        if hasattr(self, "is_controlnet") and self.is_controlnet and (condition is not None):
            control_features = self.controlnet(x_t, condition, t, phys_params=phys_params)
        v_pred = self.backbone(
            x_t, t, control_features=control_features, phys_params=phys_params, use_null_cond=False
        )
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample_cond(
        self, spatial_shape, batch_size=1, condition=None, phys_params=None, x0=None, steps=50
    ):
        device = next(self.parameters()).device
        if condition is not None:
            batch_size = condition.shape[0]
        if x0 is None:
            if self.latent_format == "token":
                x0 = torch.randn(batch_size, spatial_shape[0], spatial_shape[1], device=device)
            else:
                x0 = torch.randn(batch_size, *spatial_shape, device=device)
        dt = 1.0 / steps
        x = x0
        for i in range(steps):
            t_tensor = torch.ones(batch_size, device=device) * (i / steps)
            ctrl_feats = (
                self.controlnet(x, condition, t_tensor, phys_params=phys_params)
                if getattr(self, "is_controlnet", False) and condition is not None
                else None
            )
            v = self.backbone(
                x,
                t_tensor,
                control_features=ctrl_feats,
                phys_params=phys_params,
                use_null_cond=condition is None,
            )
            x = x + v * dt
        return x

    @torch.no_grad()
    def sample(self, spatial_shape, batch_size=1, condition=None, phys_params=None, x0=None, steps=50):
        """
        Sample from the flow matching model.

        Args:
            spatial_shape: [N, D] where N=num_tokens, D=token_dim (可选，若 x0 已提供则忽略)
            batch_size: int (Required if condition is None)
            condition: [B, N, C_cond] - Optional condition tokens
            phys_params: [B, phys_dim] - Optional physics parameters
            x0: Optional initial noise [B, N, D]. If None, generated randomly.
            steps: Number of ODE integration steps

        Returns:
            x: Sampled latent [B, N, D]
        """
        device = self.backbone.pos_embed.device
        if condition is not None:
            device = condition.device
            batch_size = condition.shape[0]
        if x0 is None:
            num_tokens = spatial_shape[0]
            token_dim = self.backbone.input_dim
            x0 = torch.randn(batch_size, num_tokens, token_dim, device=device)
        dt = 1.0 / steps
        x = x0
        for i in range(steps):
            t = torch.ones(batch_size, device=device) * (i / steps)
            ctrl_feats = None
            if hasattr(self, "is_controlnet") and self.is_controlnet and (condition is not None):
                ctrl_feats = self.controlnet(x, condition, t, phys_params=phys_params)
            v_pred = self.backbone(
                x,
                t,
                control_features=ctrl_feats,
                phys_params=phys_params,
                use_null_cond=condition is None,
            )
            x = x + v_pred * dt
        return x

    @torch.enable_grad()
    def latent_obs_guided_sample(
        self,
        spatial_shape,
        obs_data,
        decoder,
        batch_size=1,
        condition=None,
        phys_params=None,
        x0=None,
        steps=50,
        max_opt_iter=20,
        valid_spatial_mask=None,
    ):
        """
        Guided sampling using observation loss. Supports 1D and 2D.

        Args:
            spatial_shape: [H, W] for 2D, [S] for 1D.
            obs_data: Dictionary containing observed data:
                      - 'u': [B, H, W, T] (2D) or [B, S, T] (1D) tensor with NaNs for unobserved points.
                      - 'f': [B, H, W] (2D) or [B, S] (1D) tensor with NaNs (optional).
                      - 'mu': [B] tensor with NaNs (optional).
            decoder: Callable that takes (z, coords_u, coords_f) and returns dictionary {'u': pred_u, 'f': pred_f, 'mu': pred_mu}.
                     For AR decoder: takes (z) and returns {'u': full_grid} where full_grid is [B, S, T].
            batch_size: int
            condition: [B, C_cond, ...] (Optional)
            phys_params: [B, phys_dim] (Optional)
            x0: Optional initial noise
            steps: Number of integration steps
            max_opt_iter: Maximum iterations for LBFGS optimization per step
                          'ar' for autoregressive decoder (fno_ar, lno_ar)
        """
        from tqdm import tqdm

        device = self.backbone.pos_embed.device
        if condition is not None:
            device = condition.device
            batch_size = condition.shape[0]
        spatial_dim = len(spatial_shape)
        u_obs = obs_data["u"] if "u" in obs_data else None
        f_obs = obs_data["f"] if "f" in obs_data else None
        mu_obs = obs_data["mu"] if "mu" in obs_data else None
        coords_u = None
        coords_f = None
        target_u = None
        target_f = None
        target_mu = None
        obs_spatial_idx = None
        obs_time_idx = None
        mask_u = None
        if u_obs is not None:
            u_obs = u_obs.to(device)
            if spatial_dim == 2:
                (B, H, W, T) = u_obs.shape
                x_grid = torch.linspace(0, 1, H, device=device)
                y_grid = torch.linspace(0, 1, W, device=device)
                t_grid = torch.linspace(0, 1, T, device=device)
                (grid_x, grid_y, grid_t) = torch.meshgrid(x_grid, y_grid, t_grid, indexing="ij")
                mask_u = ~torch.isnan(u_obs[0])
                if valid_spatial_mask is not None:
                    import numpy as np

                    vm = (
                        torch.from_numpy(valid_spatial_mask).to(device)
                        if isinstance(valid_spatial_mask, np.ndarray)
                        else valid_spatial_mask.to(device)
                    )
                    mask_u = mask_u & vm.unsqueeze(-1)
                if mask_u.sum() > 0:
                    valid_coords_u = torch.stack(
                        [grid_x[mask_u], grid_y[mask_u], grid_t[mask_u]], dim=-1
                    )
                    coords_u = valid_coords_u.unsqueeze(0).expand(B, -1, -1)
                    target_u = u_obs[:, mask_u]
            elif spatial_dim == 1:
                (B, S, T) = u_obs.shape
                x_grid = torch.linspace(0, 1, S, device=device)
                t_grid = torch.linspace(0, 1, T, device=device)
                (grid_x, grid_t) = torch.meshgrid(x_grid, t_grid, indexing="ij")
                mask_u = ~torch.isnan(u_obs[0])
                if valid_spatial_mask is not None:
                    import numpy as np

                    vm = (
                        torch.from_numpy(valid_spatial_mask).to(device)
                        if isinstance(valid_spatial_mask, np.ndarray)
                        else valid_spatial_mask.to(device)
                    )
                    mask_u = mask_u & vm.unsqueeze(-1)
                if mask_u.sum() > 0:
                    valid_coords_u = torch.stack([grid_x[mask_u], grid_t[mask_u]], dim=-1)
                    coords_u = valid_coords_u.unsqueeze(0).expand(B, -1, -1)
                    target_u = u_obs[:, mask_u]
            else:
                raise ValueError(f"Unsupported spatial dimension: {spatial_dim}")
        if f_obs is not None:
            f_obs = f_obs.to(device)
            if spatial_dim == 2:
                (B, H, W) = f_obs.shape
                x_grid = torch.linspace(0, 1, H, device=device)
                y_grid = torch.linspace(0, 1, W, device=device)
                (grid_x, grid_y) = torch.meshgrid(x_grid, y_grid, indexing="ij")
                mask_f = ~torch.isnan(f_obs[0])
                if valid_spatial_mask is not None:
                    import numpy as np

                    vm = (
                        torch.from_numpy(valid_spatial_mask).to(device)
                        if isinstance(valid_spatial_mask, np.ndarray)
                        else valid_spatial_mask.to(device)
                    )
                    mask_f = mask_f & vm
                if mask_f.sum() > 0:
                    valid_coords_f = torch.stack([grid_x[mask_f], grid_y[mask_f]], dim=-1)
                    coords_f = valid_coords_f.unsqueeze(0).expand(B, -1, -1)
                    target_f = f_obs[:, mask_f]
            elif spatial_dim == 1:
                (B, S) = f_obs.shape
                grid_x = torch.linspace(0, 1, S, device=device)
                mask_f = ~torch.isnan(f_obs[0])
                if valid_spatial_mask is not None:
                    import numpy as np

                    vm = (
                        torch.from_numpy(valid_spatial_mask).to(device)
                        if isinstance(valid_spatial_mask, np.ndarray)
                        else valid_spatial_mask.to(device)
                    )
                    mask_f = mask_f & vm
                if mask_f.sum() > 0:
                    valid_coords_f = grid_x[mask_f].unsqueeze(-1)
                    coords_f = valid_coords_f.unsqueeze(0).expand(B, -1, -1)
                    target_f = f_obs[:, mask_f]
        if mu_obs is not None:
            mu_obs = mu_obs.to(device)
            mask_mu = ~torch.isnan(mu_obs)
            if mask_mu.sum() > 0:
                target_mu = mu_obs
        if x0 is None:
            c_channels = self.backbone.input_dim
            x0 = torch.randn(batch_size, c_channels, *spatial_shape, device=device)
        dt = 1.0 / steps
        z = x0

        def apply_constraint(z_in):
            z_opt = z_in.clone().detach().requires_grad_(True)
            optimizer = torch.optim.LBFGS(
                [z_opt], max_iter=max_opt_iter, line_search_fn="strong_wolfe"
            )

            def closure():
                seed_val = 42 + i
                torch.manual_seed(seed_val)
                if z_opt.is_cuda:
                    torch.cuda.manual_seed_all(seed_val)
                optimizer.zero_grad()
                loss = torch.tensor(0.0, device=device)
                preds = decoder(z_opt, coords_u, coords_f)
                if target_u is not None and "u" in preds:
                    pred_u = preds["u"]
                    loss += F.mse_loss(pred_u, target_u)
                if target_f is not None and "f" in preds:
                    pred_f = preds["f"]
                    loss += F.mse_loss(pred_f, target_f)
                if target_mu is not None and "mu" in preds:
                    pred_mu = preds["mu"]
                    valid_mu_mask = ~torch.isnan(target_mu)
                    if valid_mu_mask.sum() > 0:
                        loss += F.mse_loss(pred_mu[valid_mu_mask], target_mu[valid_mu_mask])
                loss.backward()
                return loss

            optimizer.step(closure)
            return z_opt.detach()

        for i in tqdm(range(steps), desc="Guided Sampling"):
            t_val = i / steps
            t = torch.ones(batch_size, device=device) * t_val
            ctrl_feats = None
            if hasattr(self, "is_controlnet") and self.is_controlnet and (condition is not None):
                ctrl_feats = self.controlnet(z, condition, t, phys_params=phys_params)
            v_pred = self.backbone(
                z,
                t,
                control_features=ctrl_feats,
                phys_params=phys_params,
                use_null_cond=condition is None,
            )
            z1_hat = z + (1 - t_val) * v_pred
            z1_adjusted = apply_constraint(z1_hat)
            denominator = 1 - t_val
            if denominator < 1e-07:
                denominator = 1e-07
            z = z + (z1_adjusted - z) / denominator * dt
        return z

    def compute_macro_mass_loss(self, val_l, val_r):
        import torch.nn.functional as F

        circulation_l = val_l.mean(dim=1)
        circulation_r = val_r.mean(dim=1)
        return F.mse_loss(circulation_l, circulation_r)

    def compute_macro_energy_loss(self, val_l, val_r):
        import torch.nn.functional as F

        enstrophy_l = (val_l**2).mean(dim=1)
        enstrophy_r = (val_r**2).mean(dim=1)
        return F.mse_loss(enstrophy_l, enstrophy_r)

    def compute_macro_momentum_loss(self, val_l, val_r, overlap_frames, num_pts_per_frame):
        import torch
        import torch.nn.functional as F

        loss_kinematic = torch.tensor(0.0, device=val_l.device)
        if overlap_frames > 1 and val_l.shape[1] == overlap_frames * num_pts_per_frame:
            if val_l.ndim == 3:
                reshaped_l = val_l.view(
                    val_l.shape[0], overlap_frames, num_pts_per_frame, val_l.shape[2]
                )
                reshaped_r = val_r.view(
                    val_r.shape[0], overlap_frames, num_pts_per_frame, val_r.shape[2]
                )
            else:
                reshaped_l = val_l.view(val_l.shape[0], overlap_frames, num_pts_per_frame)
                reshaped_r = val_r.view(val_r.shape[0], overlap_frames, num_pts_per_frame)
            dt_l = reshaped_l[:, 1:] - reshaped_l[:, :-1]
            dt_r = reshaped_r[:, 1:] - reshaped_r[:, :-1]
            loss_kinematic = F.mse_loss(dt_l, dt_r)
        return loss_kinematic

    def compute_burgers1d_physics_loss_pinn(
        self,
        z,
        decoder,
        spatial_range=[[0, 1]],
        window_phys_time=1.0,
        normalization_params=None,
        physics_config={},
    ):
        """
        Compute pure PINN physics loss for 1D Burgers equation within a single chunk.
        Uses torch.autograd.grad for BOTH spatial and temporal derivatives.

        For 1D Burgers equation:
            u_t + u*u_x = nu * u_xx
        """
        B = z.shape[0]
        device = z.device
        nu = physics_config["nu"]
        num_pts = physics_config["num_physics_pts"]
        (x_min, x_max) = spatial_range[0]
        (t_min, t_max) = (0.0, window_phys_time)
        Lx = x_max - x_min
        Lt = t_max - t_min
        x_norm = torch.rand(B, num_pts, device=device)
        t_norm = torch.rand(B, num_pts, device=device)
        coords = torch.stack([x_norm, t_norm], dim=-1).requires_grad_(True)
        u_pred = decoder(z, coords_u=coords)["u"]
        if u_pred.ndim == 3:
            u_pred = u_pred.squeeze(-1)
        if normalization_params is not None:
            data_mean = normalization_params["mean"]
            data_std = normalization_params["std"]
            u_phys = u_pred * data_std + data_mean
        else:
            u_phys = u_pred
        grad_u = torch.autograd.grad(
            outputs=u_phys.sum(), inputs=coords, create_graph=True, retain_graph=True
        )[0]
        u_x = grad_u[..., 0] / Lx
        u_t = grad_u[..., 1] / Lt
        grad_u_x = torch.autograd.grad(
            outputs=u_x.sum(), inputs=coords, create_graph=True, retain_graph=True
        )[0]
        u_xx = grad_u_x[..., 0] / Lx
        residual = u_t + u_phys * u_x - nu * u_xx
        physics_loss = torch.mean(residual**2)
        return physics_loss

    def compute_burgers1d_physics_loss_cross_dfvm(
        self,
        z_prev,
        z_curr,
        decoder,
        t_prev_norm,
        t_curr_norm,
        spatial_range=[[0, 1]],
        window_phys_time=1.0,
        normalization_params=None,
        physics_config={},
    ):
        B = z_prev.shape[0]
        device = z_prev.device
        nu = physics_config["nu"]
        num_control_volumes = physics_config["num_physics_pts_cross"]
        h_norm = physics_config["h"]
        tau_norm = physics_config["tau"]
        (x_min, x_max) = spatial_range[0]
        Lx = x_max - x_min
        Lt = window_phys_time
        h_physical = h_norm * Lx
        tau_physical = Lt * tau_norm
        dfvm_sample_mode = physics_config["dfvm_sample_mode"]
        if dfvm_sample_mode == "uniform":
            x_cents = torch.arange(h_norm, 1.0 - h_norm + 1e-05, 2 * h_norm, device=device)
            x0_norm = x_cents.unsqueeze(0).expand(B, -1)
            num_control_volumes = x0_norm.shape[1]
        else:
            x0_norm = (
                torch.rand(
                    B,
                    num_control_volumes,
                    device=device,
                    generator=physics_config.get("generator"),
                )
                * (1 - 2 * h_norm)
                + h_norm
            )
        n_gp_t = physics_config["gauss_point"]
        n_gp_x = 2 * n_gp_t
        from scipy.special import roots_legendre

        (xi_t, weights_t) = roots_legendre(n_gp_t)
        (xi_x, weights_x) = roots_legendre(n_gp_x)
        xi_t = torch.tensor(xi_t, device=device, dtype=torch.float32).view(1, 1, n_gp_t)
        weights_t = torch.tensor(weights_t, device=device, dtype=torch.float32).view(1, 1, n_gp_t)
        xi_x = torch.tensor(xi_x, device=device, dtype=torch.float32).view(1, 1, n_gp_x)
        weights_x = torch.tensor(weights_x, device=device, dtype=torch.float32).view(1, 1, n_gp_x)
        x_coords_gp = x0_norm.unsqueeze(-1) + xi_x * h_norm
        t_coords_prev_gp = t_prev_norm - tau_norm / 2 + xi_t * (tau_norm / 2)
        t_coords_curr_gp = t_curr_norm + tau_norm / 2 + xi_t * (tau_norm / 2)
        coords_bottom = torch.stack(
            [x_coords_gp, torch.full_like(x_coords_gp, t_prev_norm - tau_norm)], dim=-1
        )
        coords_top = torch.stack(
            [x_coords_gp, torch.full_like(x_coords_gp, t_curr_norm + tau_norm)], dim=-1
        )
        x_right = (x0_norm + h_norm).unsqueeze(-1).expand(-1, -1, n_gp_t)
        x_left = (x0_norm - h_norm).unsqueeze(-1).expand(-1, -1, n_gp_t)
        expanded_t_prev = t_coords_prev_gp.expand(B, num_control_volumes, n_gp_t)
        expanded_t_curr = t_coords_curr_gp.expand(B, num_control_volumes, n_gp_t)
        coords_right_prev = torch.stack([x_right, expanded_t_prev], dim=-1).requires_grad_(True)
        coords_left_prev = torch.stack([x_left, expanded_t_prev], dim=-1).requires_grad_(True)
        coords_right_curr = torch.stack([x_right, expanded_t_curr], dim=-1).requires_grad_(True)
        coords_left_curr = torch.stack([x_left, expanded_t_curr], dim=-1).requires_grad_(True)
        flat_size_x = num_control_volumes * n_gp_x
        flat_size_t = num_control_volumes * n_gp_t
        u_top = decoder(z_curr, coords_u=coords_top.view(B, flat_size_x, 2))["u"].view(
            B, num_control_volumes, n_gp_x
        )
        u_bottom = decoder(z_prev, coords_u=coords_bottom.view(B, flat_size_x, 2))["u"].view(
            B, num_control_volumes, n_gp_x
        )
        u_right_prev = decoder(z_prev, coords_u=coords_right_prev.view(B, flat_size_t, 2))["u"].view(
            B, num_control_volumes, n_gp_t
        )
        u_right_curr = decoder(z_curr, coords_u=coords_right_curr.view(B, flat_size_t, 2))["u"].view(
            B, num_control_volumes, n_gp_t
        )
        u_left_prev = decoder(z_prev, coords_u=coords_left_prev.view(B, flat_size_t, 2))["u"].view(
            B, num_control_volumes, n_gp_t
        )
        u_left_curr = decoder(z_curr, coords_u=coords_left_curr.view(B, flat_size_t, 2))["u"].view(
            B, num_control_volumes, n_gp_t
        )
        if normalization_params is not None:
            mean_val = normalization_params["mean"]
            std_val = normalization_params["std"]
            u_top = u_top * std_val + mean_val
            u_bottom = u_bottom * std_val + mean_val
            u_right_prev = u_right_prev * std_val + mean_val
            u_right_curr = u_right_curr * std_val + mean_val
            u_left_prev = u_left_prev * std_val + mean_val
            u_left_curr = u_left_curr * std_val + mean_val
        time_integral = h_physical * torch.sum((u_top - u_bottom) * weights_x, dim=-1)
        F_right_prev = 0.5 * u_right_prev**2
        F_right_curr = 0.5 * u_right_curr**2
        F_left_prev = 0.5 * u_left_prev**2
        F_left_curr = 0.5 * u_left_curr**2
        half_tau_phy = 0.5 * tau_physical
        flux_integral = half_tau_phy * torch.sum(
            (F_right_prev + F_right_curr - F_left_prev - F_left_curr) * weights_t, dim=-1
        )

        def get_ux(u_val, coords):
            grad = torch.autograd.grad(
                outputs=u_val.sum(), inputs=coords, create_graph=True, retain_graph=True
            )[0]
            return grad[..., 0].view(B, num_control_volumes, n_gp_t) / Lx

        u_x_right_prev = get_ux(u_right_prev, coords_right_prev)
        u_x_right_curr = get_ux(u_right_curr, coords_right_curr)
        u_x_left_prev = get_ux(u_left_prev, coords_left_prev)
        u_x_left_curr = get_ux(u_left_curr, coords_left_curr)
        diffusive_integral = (
            -nu
            * half_tau_phy
            * torch.sum(
                (u_x_right_prev + u_x_right_curr - u_x_left_prev - u_x_left_curr) * weights_t, dim=-1
            )
        )
        volume = 4 * h_physical * tau_physical
        residual = (time_integral + flux_integral + diffusive_integral) / volume
        return torch.mean(residual**2)

    def compute_burgers1d_physics_loss_dfvm(
        self,
        z,
        decoder,
        spatial_range=[[0, 1]],
        window_phys_time=1.0,
        normalization_params=None,
        physics_config={},
    ):
        """
        Compute DFVM (Deep Finite Volume Method) physics loss for 1D Burgers equation within a single chunk.

        Uses weak form integration over a spacetime control volume [x-h, x+h] x [t-tau, t+tau].

        For 1D Burgers equation in conservation form:
            u_t + (u^2/2)_x = nu * u_xx

        Integrated over V_xt:
        ∫∫ u_t dxdt + ∫∫ f_x dxdt - ∫∫ nu*u_xx dxdt = 0
        => ∫ (u(t+tau) - u(t-tau)) dx + ∫ (flux(x+h) - flux(x-h)) dt - ∫ nu(u_x(x+h) - u_x(x-h)) dt = 0
        """
        B = z.shape[0]
        device = z.device
        nu = physics_config["nu"]
        num_control_volumes = physics_config["num_physics_pts_intra"]
        h = physics_config["h"]
        tau_norm = physics_config["tau"]
        (x_min, x_max) = spatial_range[0]
        (t_min, t_max) = (0.0, window_phys_time)
        Lx = x_max - x_min
        Lt = t_max - t_min
        h_norm = h
        h_physical = h_norm * Lx
        tau_physical = Lt * tau_norm
        dfvm_sample_mode = physics_config["dfvm_sample_mode"]
        if dfvm_sample_mode == "uniform":
            x_cents = torch.arange(h_norm, 1.0 - h_norm + 1e-05, 2 * h_norm, device=device)
            t_cents = torch.arange(tau_norm, 1.0 - tau_norm + 1e-05, 2 * tau_norm, device=device)
            (t_grid, x_grid) = torch.meshgrid(t_cents, x_cents, indexing="ij")
            x0_norm = x_grid.reshape(-1).unsqueeze(0).expand(B, -1)
            t0_norm = t_grid.reshape(-1).unsqueeze(0).expand(B, -1)
            num_control_volumes = x0_norm.shape[1]
        else:
            x0_norm = (
                torch.rand(
                    B,
                    num_control_volumes,
                    device=device,
                    generator=physics_config.get("generator"),
                )
                * (1 - 2 * h_norm)
                + h_norm
            )
            t0_norm = (
                torch.rand(
                    B,
                    num_control_volumes,
                    device=device,
                    generator=physics_config.get("generator"),
                )
                * (1 - 2 * tau_norm)
                + tau_norm
            )
        n_gp_t = physics_config["gauss_point"]
        n_gp_x = 2 * n_gp_t
        (xi_t, weights_t) = roots_legendre(n_gp_t)
        (xi_x, weights_x) = roots_legendre(n_gp_x)
        xi_t = torch.tensor(xi_t, device=device, dtype=torch.float32).view(1, 1, n_gp_t)
        weights_t = torch.tensor(weights_t, device=device, dtype=torch.float32).view(1, 1, n_gp_t)
        xi_x = torch.tensor(xi_x, device=device, dtype=torch.float32).view(1, 1, n_gp_x)
        weights_x = torch.tensor(weights_x, device=device, dtype=torch.float32).view(1, 1, n_gp_x)
        x_coords = x0_norm.unsqueeze(-1) + xi_x * h_norm
        t_coords = t0_norm.unsqueeze(-1) + xi_t * tau_norm
        coords_top = torch.stack(
            [x_coords, (t0_norm + tau_norm).unsqueeze(-1).expand(-1, -1, n_gp_x)], dim=-1
        )
        coords_bottom = torch.stack(
            [x_coords, (t0_norm - tau_norm).unsqueeze(-1).expand(-1, -1, n_gp_x)], dim=-1
        )
        coords_right = torch.stack(
            [(x0_norm + h_norm).unsqueeze(-1).expand(-1, -1, n_gp_t), t_coords], dim=-1
        ).requires_grad_(True)
        coords_left = torch.stack(
            [(x0_norm - h_norm).unsqueeze(-1).expand(-1, -1, n_gp_t), t_coords], dim=-1
        ).requires_grad_(True)
        flat_size_x = num_control_volumes * n_gp_x
        flat_size_t = num_control_volumes * n_gp_t
        u_top = decoder(z, coords_u=coords_top.view(B, flat_size_x, 2))["u"].view(
            B, num_control_volumes, n_gp_x
        )
        u_bottom = decoder(z, coords_u=coords_bottom.view(B, flat_size_x, 2))["u"].view(
            B, num_control_volumes, n_gp_x
        )
        u_right = decoder(z, coords_u=coords_right.view(B, flat_size_t, 2))["u"].view(
            B, num_control_volumes, n_gp_t
        )
        u_left = decoder(z, coords_u=coords_left.view(B, flat_size_t, 2))["u"].view(
            B, num_control_volumes, n_gp_t
        )
        if u_top.ndim == 4:
            u_top = u_top.squeeze(-1)
        if u_bottom.ndim == 4:
            u_bottom = u_bottom.squeeze(-1)
        if u_right.ndim == 4:
            u_right = u_right.squeeze(-1)
        if u_left.ndim == 4:
            u_left = u_left.squeeze(-1)
        if normalization_params is not None:
            data_mean = normalization_params["mean"]
            data_std = normalization_params["std"]
            u_top = u_top * data_std + data_mean
            u_bottom = u_bottom * data_std + data_mean
            u_right = u_right * data_std + data_mean
            u_left = u_left * data_std + data_mean
        time_integral = h_physical * torch.sum((u_top - u_bottom) * weights_x, dim=-1)
        F_right = 0.5 * u_right**2
        F_left = 0.5 * u_left**2
        flux_integral = tau_physical * torch.sum((F_right - F_left) * weights_t, dim=-1)
        grad_u_right = torch.autograd.grad(
            outputs=u_right.sum(), inputs=coords_right, create_graph=True, retain_graph=True
        )[0]
        u_x_right = grad_u_right[..., 0] / Lx
        grad_u_left = torch.autograd.grad(
            outputs=u_left.sum(), inputs=coords_left, create_graph=True, retain_graph=True
        )[0]
        u_x_left = grad_u_left[..., 0] / Lx
        diffusive_integral = -nu * tau_physical * torch.sum((u_x_right - u_x_left) * weights_t, dim=-1)
        volume = 4 * h_physical * tau_physical
        residual = (time_integral + flux_integral + diffusive_integral) / volume
        physics_loss = torch.mean(residual**2)
        return physics_loss

    def compute_burgers1d_physics_loss(
        self,
        z,
        decoder,
        spatial_range=[[0, 1]],
        window_phys_time=1.0,
        normalization_params=None,
        physics_config={},
    ):
        """
        Compute Pure Finite Difference (FD/FVM) physics loss for 1D Burgers equation within a single chunk.
        Avoids torch.autograd.grad completely to prevent gradient explosion during optimization,
        inspired by the PCFM (Physics-Constrained Flow Matching) methodology.

        For 1D Burgers equation in conservation form:
            u_t + (u^2/2)_x = nu * u_xx
        """
        B = z.shape[0]
        device = z.device
        nu = physics_config["nu"]
        num_pts = physics_config["num_physics_pts"]
        dx_norm = physics_config["dx"]
        dt_norm = physics_config["dt"]
        (x_min, x_max) = spatial_range[0]
        (t_min, t_max) = (0.0, window_phys_time)
        Lx = x_max - x_min
        Lt = t_max - t_min
        dt_phys = dt_norm * Lt
        dx_phys = dx_norm * Lx
        x_norm = torch.rand(B, num_pts, device=device) * (1 - 2 * dx_norm) + dx_norm
        t_norm = torch.rand(B, num_pts, device=device) * (1 - dt_norm)
        coords_c = torch.stack([x_norm, t_norm], dim=-1)
        coords_t = torch.stack([x_norm, t_norm + dt_norm], dim=-1)
        coords_l = torch.stack([x_norm - dx_norm, t_norm], dim=-1)
        coords_r = torch.stack([x_norm + dx_norm, t_norm], dim=-1)
        u_c = decoder(z, coords_u=coords_c)["u"]
        u_t = decoder(z, coords_u=coords_t)["u"]
        u_l = decoder(z, coords_u=coords_l)["u"]
        u_r = decoder(z, coords_u=coords_r)["u"]
        if u_c.ndim == 3:
            u_c = u_c.squeeze(-1)
        if u_t.ndim == 3:
            u_t = u_t.squeeze(-1)
        if u_l.ndim == 3:
            u_l = u_l.squeeze(-1)
        if u_r.ndim == 3:
            u_r = u_r.squeeze(-1)
        if normalization_params is not None:
            data_mean = normalization_params["mean"]
            data_std = normalization_params["std"]
            u_c = u_c * data_std + data_mean
            u_t = u_t * data_std + data_mean
            u_l = u_l * data_std + data_mean
            u_r = u_r * data_std + data_mean
        u_time = (u_t - u_c) / dt_phys
        F_r = 0.5 * u_r**2
        F_l = 0.5 * u_l**2
        u_conv = (F_r - F_l) / (2 * dx_phys)
        u_diff = nu * (u_r - 2 * u_c + u_l) / dx_phys**2
        residual = u_time + u_conv - u_diff
        physics_loss = torch.mean(residual**2)
        return physics_loss

    @torch.enable_grad()
    def long_sequence_guided_sample(
        self,
        latent_shape,
        decoder,
        encoder,
        obs_data,
        window_phys_time,
        stride_phys_time,
        spatial_resolution,
        obs_phys_time_range,
        steps=50,
        max_opt_iter=5,
        stitch_weight=1.0,
        obs_weight=1.0,
        param_consistency_weight=1.0,
        stitch_sample_ratio=1.0,
        obs_spatial_coords=None,
        obs_spatial_values=None,
        obs_param=None,
        obs_f_weight=1.0,
        obs_param_weight=1.0,
        generation_paradigm="sequential",
        phase1_mode="cond_guide_gen",
        phase2_mode="pure_cond_gen",
        phase1_guidance_algo="dflow1",
        phase2_guidance_algo="dflow1",
        z0_reg_weight=0.0,
        dynamic_obs_weight=False,
        pseudo_obs_ratio=1.0,
        physics_loss_weight=0.0,
        physics_config={},
        normalization_params=None,
        dynamic_physics_weight=False,
        dflow1_init_mode="z1_hat",
        debug_z_init=None,
        obs_type="standard",
        optimizer_type="lbfgs",
        optimizer_lr=None,
        dflow1_opt_iter_anneal=True,
        phase2_steps=50,
        overlap_frames_phase1=None,
        overlap_frames_phase2=None,
        valid_spatial_mask=None,
        max_parallel_phase_chunks=None,
        force_sequential_after_phys_time=None,
    ):
        """
        Generates a long sequence by stitching multiple latent windows in parallel. Supports 1D and 2D.

        Latent ECI guidance modes used by this release.

        Args:
            latent_shape: Shape of the latent variable [C, H_lat, W_lat] (2D) or [C, L_lat] (1D).
            decoder: Callable taking (z, coords_u, coords_f) -> preds for 'coord' type.
                     decoder 应返回 {'u': ..., 'f': ..., 'mu': ...}，其中 f 和 mu 是可选的。
            obs_data: Dictionary with:
                - 'u': [B, S, T_total] (1D) or [B, H, W, T_total] (2D), 完整序列，NaN 表示未观测
                - 'mask': [B, S, T_total] (1D) or [B, H, W, T_total] (2D), bool 掩码（可选，如果 u 中有 NaN 则不需要）
                - 'mu': [B] 物理参数（可选）
            window_phys_time: 单个潜在向量 decoder 出来的物理时间长度（预训练 FAE 的 window_size 对应的物理时间）
            stride_phys_time: 窗口之间的物理时间步进（stride 对应的物理时间）
            spatial_resolution: Spatial resolution (S) of the output frames (int or list).
            obs_phys_time_range: [t_start, t_end] 观测数据的物理时间范围（必需参数）。
            steps: Number of sampling steps.
            max_opt_iter: Maximum optimization iterations per step.
            stitch_weight: Weight for stitching consistency loss.
            obs_weight: Weight for observation data consistency loss.
            param_consistency_weight: Weight for physical parameter consistency across chunks.
            stitch_sample_ratio: Ratio of spatial points to sample for stitching (0.0-1.0).
                                 Total stitch points = spatial_resolution * overlap_frames * stitch_sample_ratio.
                                 This is used for PARALLEL stitching (phase 1).
            pseudo_obs_ratio: Ratio of spatial points to sample for pseudo observations (0.0-1.0).
                              This is used for SEQUENTIAL stitching (phase 2+).
            obs_spatial_coords: [B, N_f, 2] 外力场观测点的空间坐标（归一化到 [0, 1]^2）。
            obs_spatial_values: [B, N_f, 1] 外力场观测值。
            obs_param: [B, 1] 物理参数 mu 的观测值。
            obs_f_weight: 外力场观测约束的权重。
            obs_param_weight: 物理参数观测约束的权重。
            generation_paradigm: 'sequential' or 'parallel_then_sequential'.
            phase1_mode: 'pure_cond_gen', 'pure_guide_gen', or 'cond_guide_gen'.
            phase2_mode: 'pure_cond_gen', 'pure_guide_gen', or 'cond_guide_gen'.
            phase1_guidance_algo: 'dflow1' or 'dflow0'.
            phase2_guidance_algo: 'dflow1' or 'dflow0'.
            z0_reg_weight: Regularization weight for z0 in 'dflow0' mode.
            dynamic_obs_weight: Whether to use dynamic annealing for observation weights.

        Returns:
            result: dict with:
                - 'u': [B, H, W, T_total] (2D) or [B, S, T_total] (1D) - u 分量重建
                - 'u': [B, C, H, W, T_total] (2D) or [B, C, S, T_total] (1D) - 完整多通道重建
                - 'f': [B, H, W] (2D) or [B, S] (1D) - forcing field 重建
                - 'mu': [B, 1] - 物理参数 mu 重建
                - 'z_final': final latents
        """
        from tqdm import tqdm
        import numpy as np

        device = self.backbone.pos_embed.device

        def get_v_pred(z_in, t_val, condition=None):
            ctrl_feats = None
            if hasattr(self, "is_controlnet") and self.is_controlnet and (condition is not None):
                ctrl_feats = self.controlnet(z_in, condition, t_val, phys_params=None)
            return self.backbone(
                z_in,
                t_val,
                control_features=ctrl_feats,
                phys_params=None,
                use_null_cond=condition is None,
            )

        if "u" in obs_data and obs_data["u"] is not None:
            u_obs_raw = obs_data["u"].to(device)
            if u_obs_raw.ndim == 3:
                u_obs_full = u_obs_raw.unsqueeze(1)
            elif u_obs_raw.ndim == 4:
                if u_obs_raw.shape[1] == u_obs_raw.shape[2]:
                    u_obs_full = u_obs_raw.unsqueeze(1)
                else:
                    u_obs_full = u_obs_raw
            else:
                u_obs_full = u_obs_raw
            num_channels = u_obs_full.shape[1]
            print(f"Observation detected: {num_channels} channels (u)")
        else:
            raise ValueError("obs_data must contain 'u' key.")
        batch_size = u_obs_full.shape[0]
        total_frames = u_obs_full.shape[-1]
        if u_obs_full.ndim == 4:
            spatial_dim = 1
            (B, C, S, T_total) = u_obs_full.shape
            if isinstance(spatial_resolution, list):
                spatial_resolution = spatial_resolution[0]
        elif u_obs_full.ndim == 5:
            spatial_dim = 2
            (B, C, H, W, T_total) = u_obs_full.shape
        else:
            raise ValueError(f"Unsupported u_obs_full final shape: {u_obs_full.shape}")
        explicit_u_coords = obs_data.get("u_coords", obs_data.get("u_obs_coords", None))
        explicit_u_values = obs_data.get("u_values", obs_data.get("u_obs_values", None))
        has_explicit_u_obs = explicit_u_coords is not None and explicit_u_values is not None
        if has_explicit_u_obs:
            explicit_u_coords = explicit_u_coords.to(device).float()
            explicit_u_values = explicit_u_values.to(device).float()
            if explicit_u_coords.ndim == 2:
                explicit_u_coords = explicit_u_coords.unsqueeze(0)
            if explicit_u_values.ndim == 2:
                explicit_u_values = explicit_u_values.unsqueeze(0)
            if explicit_u_values.ndim == 3 and explicit_u_values.shape[-1] != num_channels:
                raise ValueError(
                    f"Explicit u_values channel dimension {explicit_u_values.shape[-1]} does not match observed channels {num_channels}"
                )
            expected_coord_dim = 3 if spatial_dim == 2 else 2
            if (
                explicit_u_coords.shape[0] != batch_size
                or explicit_u_coords.shape[-1] != expected_coord_dim
            ):
                raise ValueError(
                    f"Explicit u_coords shape {explicit_u_coords.shape} is incompatible with batch={batch_size}, coord_dim={expected_coord_dim}"
                )
            if explicit_u_values.shape[:2] != explicit_u_coords.shape[:2]:
                raise ValueError(
                    f"Explicit u_values shape {explicit_u_values.shape} does not match u_coords shape {explicit_u_coords.shape}"
                )
            explicit_u_frame_pos = explicit_u_coords[..., -1].clamp(0.0, 1.0) * max(
                1, total_frames - 1
            )
            print(
                f"Explicit coordinate observations detected: {explicit_u_coords.shape[1]} points, coord_dim={expected_coord_dim}"
            )
        else:
            explicit_u_frame_pos = None

        def _obs_meta_scalar(value, default, cast=float):
            if value is None:
                return default
            if torch.is_tensor(value):
                value = value.detach().cpu().reshape(-1)[0].item()
            elif isinstance(value, np.ndarray):
                value = value.reshape(-1)[0].item()
            return cast(value)

        lr_obs_raw = obs_data.get(
            "u_lr", obs_data.get("u_lowres", obs_data.get("u_downsampled", None))
        )
        lr_obs_mask_raw = obs_data.get(
            "u_lr_mask", obs_data.get("u_lowres_mask", obs_data.get("u_downsampled_mask", None))
        )
        has_lr_obs = lr_obs_raw is not None
        lr_obs_full = None
        lr_obs_mask_full = None
        lr_downsample_factor = _obs_meta_scalar(
            obs_data.get("u_lr_factor", obs_data.get("downsample_factor", 4)), 4, int
        )
        lr_time_downsample_factor = _obs_meta_scalar(
            obs_data.get("u_lr_time_factor", obs_data.get("downsample_time_factor", 1)), 1, int
        )
        lr_obs_weight = _obs_meta_scalar(
            obs_data.get("u_lr_weight", obs_data.get("downsample_obs_weight", 1.0)), 1.0, float
        )
        lr_downsample_operator = str(
            obs_data.get("u_lr_operator", obs_data.get("downsample_operator", "avg_pool"))
        )
        if has_lr_obs:
            lr_obs_full = lr_obs_raw.to(device).float()
            if spatial_dim == 1:
                if lr_obs_full.ndim == 3:
                    lr_obs_full = lr_obs_full.unsqueeze(1)
                if lr_obs_full.ndim != 4:
                    raise ValueError(
                        f"Low-resolution 1D observations must have shape [B,S,T] or [B,C,S,T], got {lr_obs_full.shape}"
                    )
            else:
                if lr_obs_full.ndim == 4:
                    lr_obs_full = lr_obs_full.unsqueeze(1)
                if lr_obs_full.ndim != 5:
                    raise ValueError(
                        f"Low-resolution 2D observations must have shape [B,H,W,T] or [B,C,H,W,T], got {lr_obs_full.shape}"
                    )
            if lr_obs_full.shape[0] != batch_size or lr_obs_full.shape[1] != num_channels:
                raise ValueError(
                    f"Low-resolution observations shape {lr_obs_full.shape} is incompatible with batch={batch_size}, channels={num_channels}"
                )
            if lr_obs_mask_raw is None:
                lr_obs_mask_full = torch.isfinite(lr_obs_full)
            else:
                lr_obs_mask_full = lr_obs_mask_raw.to(device).bool()
                if spatial_dim == 1 and lr_obs_mask_full.ndim == 3:
                    lr_obs_mask_full = lr_obs_mask_full.unsqueeze(1)
                if spatial_dim == 2 and lr_obs_mask_full.ndim == 4:
                    lr_obs_mask_full = lr_obs_mask_full.unsqueeze(1)
                if lr_obs_mask_full.shape[1] == 1 and num_channels > 1:
                    lr_obs_mask_full = lr_obs_mask_full.expand(
                        -1, num_channels, *lr_obs_mask_full.shape[2:]
                    )
                if lr_obs_mask_full.shape != lr_obs_full.shape:
                    raise ValueError(
                        f"Low-resolution mask shape {lr_obs_mask_full.shape} does not match observations {lr_obs_full.shape}"
                    )
            lr_obs_mask_full = lr_obs_mask_full & torch.isfinite(lr_obs_full)
            lr_downsample_factor = max(1, int(lr_downsample_factor))
            lr_time_downsample_factor = max(1, int(lr_time_downsample_factor))
            print(
                f"Low-resolution field observations detected: shape={tuple(lr_obs_full.shape)}, factor={lr_downsample_factor}, time_factor={lr_time_downsample_factor}, operator={lr_downsample_operator}, weight={lr_obs_weight}"
            )
        spec_obs_raw = obs_data.get("u_spec_real", None)
        spec_obs_mask_raw = obs_data.get("u_spec_real_mask", None)
        has_spec_real_obs = spec_obs_raw is not None
        spec_obs_full = None
        spec_obs_mask_full = None
        spec_factor = _obs_meta_scalar(obs_data.get("u_spec_real_factor", 64), 64, int)
        spec_obs_weight = _obs_meta_scalar(obs_data.get("u_spec_real_weight", 1.0), 1.0, float)
        if has_spec_real_obs:
            if spatial_dim != 1:
                raise ValueError("Spectral-real observations are implemented only for 1D fields")
            spec_obs_full = spec_obs_raw.to(device).float()
            if spec_obs_full.ndim == 3:
                spec_obs_full = spec_obs_full.unsqueeze(1)
            if spec_obs_full.ndim != 4:
                raise ValueError(
                    f"Spectral-real observations must have shape [B,S,T] or [B,C,S,T], got {spec_obs_full.shape}"
                )
            if spec_obs_full.shape[0] != batch_size or spec_obs_full.shape[1] != num_channels:
                raise ValueError(
                    f"Spectral-real observations shape {spec_obs_full.shape} is incompatible with batch={batch_size}, channels={num_channels}"
                )
            if spec_obs_mask_raw is None:
                spec_obs_mask_full = torch.isfinite(spec_obs_full)
            else:
                spec_obs_mask_full = spec_obs_mask_raw.to(device).bool()
                if spec_obs_mask_full.ndim == 3:
                    spec_obs_mask_full = spec_obs_mask_full.unsqueeze(1)
                if spec_obs_mask_full.shape != spec_obs_full.shape:
                    raise ValueError(
                        f"Spectral-real mask shape {spec_obs_mask_full.shape} does not match observations {spec_obs_full.shape}"
                    )
            spec_obs_mask_full = spec_obs_mask_full & torch.isfinite(spec_obs_full)
            spec_factor = max(1, int(spec_factor))
            print(
                f"Spectral-real observations detected: shape={tuple(spec_obs_full.shape)}, factor={spec_factor}, weight={spec_obs_weight}"
            )

        def lowres_has_obs_for(seq_idx, start_t, end_t):
            if not has_lr_obs or lr_obs_full is None or lr_obs_mask_full is None:
                return False
            (lr_time_ids, _) = lowres_time_ids_for_window(start_t, end_t)
            if lr_time_ids.numel() == 0:
                return False
            mask_slice = lr_obs_mask_full[int(seq_idx), ..., lr_time_ids]
            return bool(mask_slice.any().item())

        def spec_real_has_obs_for(seq_idx, start_t, end_t):
            if not has_spec_real_obs or spec_obs_full is None or spec_obs_mask_full is None:
                return False
            start_t = max(0, int(start_t))
            end_t = min(int(end_t), int(spec_obs_full.shape[-1]))
            if end_t <= start_t:
                return False
            mask_slice = spec_obs_mask_full[int(seq_idx), ..., start_t:end_t]
            return bool(mask_slice.any().item())

        def lowres_time_ids_for_window(start_t, end_t):
            """Map a full-resolution window interval to stored low-res time IDs."""
            if lr_obs_full is None:
                empty = torch.empty(0, device=device, dtype=torch.long)
                return (empty, empty)
            time_factor = max(1, int(lr_time_downsample_factor))
            lr_ids = torch.arange(int(lr_obs_full.shape[-1]), device=device, dtype=torch.long)
            full_ids = lr_ids * time_factor
            keep = (full_ids >= int(start_t)) & (full_ids < int(end_t))
            lr_ids = lr_ids[keep]
            local_full_ids = full_ids[keep] - int(start_t)
            return (lr_ids, local_full_ids)

        (t_phys_start, t_phys_end) = obs_phys_time_range
        total_phys_time = t_phys_end - t_phys_start
        if total_frames > 1:
            dt_phys = total_phys_time / (total_frames - 1)
        else:
            dt_phys = total_phys_time if total_frames > 0 else 1.0
        window_size_frames = max(1, int(round(window_phys_time / dt_phys)))
        if overlap_frames_phase1 is None or overlap_frames_phase2 is None:
            stride_frames = max(1, int(round(stride_phys_time / dt_phys)))
            overlap_frames_phase1 = window_size_frames - stride_frames
            overlap_frames_phase2 = window_size_frames - stride_frames
        chunk_start_frames = [0]
        chunk_overlaps = [0]
        curr_start = 0
        while curr_start + window_size_frames < total_frames:
            idx_end = min(curr_start + window_size_frames, total_frames)
            if spatial_dim == 2:
                u_slice = u_obs_full[0, :, :, :, curr_start:idx_end]
                if valid_spatial_mask is not None:
                    import numpy as np

                    vm = (
                        torch.from_numpy(valid_spatial_mask).to(device)
                        if isinstance(valid_spatial_mask, np.ndarray)
                        else valid_spatial_mask.to(device)
                    )
                    u_slice = u_slice[:, vm, :]
            else:
                u_slice = u_obs_full[0, :, :, curr_start:idx_end]
                if valid_spatial_mask is not None:
                    import numpy as np

                    vm = (
                        torch.from_numpy(valid_spatial_mask).to(device)
                        if isinstance(valid_spatial_mask, np.ndarray)
                        else valid_spatial_mask.to(device)
                    )
                    u_slice = u_slice[:, vm, :]
            has_obs_current = (~torch.isnan(u_slice[0])).sum() > 0
            if has_explicit_u_obs:
                upper = max(curr_start, idx_end - 1)
                explicit_current = (
                    (explicit_u_frame_pos[0] >= float(curr_start))
                    & (explicit_u_frame_pos[0] <= float(upper))
                ).any()
                has_obs_current = has_obs_current or bool(explicit_current.item())
            if has_lr_obs:
                has_obs_current = has_obs_current or lowres_has_obs_for(0, curr_start, idx_end)
            if has_spec_real_obs:
                has_obs_current = has_obs_current or spec_real_has_obs_for(0, curr_start, idx_end)
            stride_1 = max(1, window_size_frames - overlap_frames_phase1)
            next_start_1 = curr_start + stride_1
            has_future_obs = False
            if next_start_1 < total_frames and next_start_1 < u_obs_full.shape[-1]:
                if spatial_dim == 2:
                    future_slice = u_obs_full[0, :, :, :, next_start_1:]
                    if valid_spatial_mask is not None:
                        import numpy as np

                        vm = (
                            torch.from_numpy(valid_spatial_mask).to(device)
                            if isinstance(valid_spatial_mask, np.ndarray)
                            else valid_spatial_mask.to(device)
                        )
                        future_slice = future_slice[:, vm, :]
                    has_future_obs = (~torch.isnan(future_slice[0])).sum() > 0
                else:
                    future_slice = u_obs_full[0, :, :, next_start_1:]
                    if valid_spatial_mask is not None:
                        import numpy as np

                        vm = (
                            torch.from_numpy(valid_spatial_mask).to(device)
                            if isinstance(valid_spatial_mask, np.ndarray)
                            else valid_spatial_mask.to(device)
                        )
                        future_slice = future_slice[:, vm, :]
                    has_future_obs = (~torch.isnan(future_slice[0])).sum() > 0
                if has_explicit_u_obs:
                    explicit_future = (explicit_u_frame_pos[0] >= float(next_start_1)).any()
                    has_future_obs = has_future_obs or bool(explicit_future.item())
                if has_lr_obs:
                    has_future_obs = has_future_obs or lowres_has_obs_for(
                        0, next_start_1, total_frames
                    )
                if has_spec_real_obs:
                    has_future_obs = has_future_obs or spec_real_has_obs_for(
                        0, next_start_1, total_frames
                    )
            if has_future_obs:
                overlap_frames_here = overlap_frames_phase1
            else:
                overlap_frames_here = overlap_frames_phase2
            stride_frames_here = max(1, window_size_frames - overlap_frames_here)
            curr_start += stride_frames_here
            chunk_start_frames.append(curr_start)
            chunk_overlaps.append(overlap_frames_here)
        num_chunks = len(chunk_start_frames)
        effective_batch = batch_size * num_chunks
        overlap_frames = overlap_frames_phase1
        stride_frames = window_size_frames - overlap_frames_phase1
        overlap_phys_time = overlap_frames * dt_phys
        print(f"=" * 60)
        print(f"Long Sequence Guided Sample Configuration:")
        print(f"  Physical time range: [{t_phys_start:.4f}, {t_phys_end:.4f}]")
        print(f"  Total physical time: {total_phys_time:.4f}")
        print(f"  Window physical time: {window_phys_time:.4f}")
        print(f"  Stride physical time: {stride_phys_time:.4f}")
        print(f"  Overlap physical time: {overlap_phys_time:.4f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Window size (frames): {window_size_frames}")
        print(f"  Stride (frames): {stride_frames}")
        print(f"  Overlap (frames): {overlap_frames}")
        print(f"  Number of chunks: {num_chunks}")
        print(f"  Batch size: {batch_size}")
        print(f"  Effective batch: {effective_batch}")
        print(f"  Stitch sample ratio: {stitch_sample_ratio}")
        print(f"  Pseudo obs ratio: {pseudo_obs_ratio}")
        has_f_obs = obs_spatial_coords is not None and obs_spatial_values is not None
        has_param_obs = obs_param is not None
        print(f"  Has forcing field observations: {has_f_obs}")
        if has_f_obs:
            print(f"    obs_spatial_coords shape: {obs_spatial_coords.shape}")
            print(f"    obs_spatial_values shape: {obs_spatial_values.shape}")
            print(f"    obs_f_weight: {obs_f_weight}")
        print(f"  Has parameter observations: {has_param_obs}")
        if has_param_obs:
            print(f"    obs_param shape: {obs_param.shape}")
            print(f"    obs_param_weight: {obs_param_weight}")
        print(f"=" * 60)
        if has_f_obs:
            obs_spatial_coords = obs_spatial_coords.to(device)
            obs_spatial_values = obs_spatial_values.to(device)
        if has_param_obs:
            obs_param = obs_param.to(device)
        x0 = torch.randn(effective_batch, *latent_shape, device=device)
        z = x0.clone()
        if isinstance(spatial_resolution, (list, tuple)):
            spatial_res_for_stitch = spatial_resolution[0]
            spatial_res_x = spatial_resolution[0]
            spatial_res_y = (
                spatial_resolution[1] if len(spatial_resolution) > 1 else spatial_resolution[0]
            )
        else:
            spatial_res_for_stitch = spatial_resolution
            spatial_res_x = spatial_resolution
            spatial_res_y = spatial_resolution
        overlap_frames_for_stitch = max(1, overlap_frames)
        num_stitch_points_per_frame = max(1, int(spatial_res_for_stitch * stitch_sample_ratio))
        num_stitch_points_total = num_stitch_points_per_frame * overlap_frames_for_stitch
        print(f"  Stitch points per frame: {num_stitch_points_per_frame}")
        print(f"  Total stitch points: {num_stitch_points_total}")
        if valid_spatial_mask is not None:
            if spatial_dim == 2:
                valid_mask_t = (
                    torch.tensor(valid_spatial_mask, device=device)
                    if not isinstance(valid_spatial_mask, torch.Tensor)
                    else valid_spatial_mask.to(device)
                )
                valid_indices = torch.nonzero(valid_mask_t)
                N_valid = valid_indices.shape[0]
                if N_valid > 0:
                    selected_idx = torch.randint(
                        0, N_valid, (num_stitch_points_per_frame,), device=device
                    )
                    selected_coords = valid_indices[selected_idx]
                    stitch_x = selected_coords[:, 0].float() / max(1, valid_mask_t.shape[0] - 1)
                    stitch_y = selected_coords[:, 1].float() / max(1, valid_mask_t.shape[1] - 1)
                else:
                    stitch_x = torch.rand(num_stitch_points_per_frame, device=device)
                    stitch_y = torch.rand(num_stitch_points_per_frame, device=device)
            else:
                stitch_x = torch.rand(num_stitch_points_per_frame, device=device)
        else:
            stitch_x = torch.rand(num_stitch_points_per_frame, device=device)
            if spatial_dim == 2:
                stitch_y = torch.rand(num_stitch_points_per_frame, device=device)
        overlap_indices = list(range(stride_frames, window_size_frames))
        full_t_coords = torch.linspace(0, 1, window_size_frames, device=device)
        t_vals_left = (
            [full_t_coords[idx].item() for idx in overlap_indices] if overlap_indices else [0.5]
        )
        t_vals_right = (
            [full_t_coords[idx - stride_frames].item() for idx in overlap_indices]
            if overlap_indices
            else [0.5]
        )
        coords_left_list = []
        coords_right_list = []
        for tl, tr in zip(t_vals_left, t_vals_right):
            t_vec_l = torch.ones_like(stitch_x) * tl
            t_vec_r = torch.ones_like(stitch_x) * tr
            if spatial_dim == 2:
                coords_left_list.append(torch.stack([stitch_x, stitch_y, t_vec_l], dim=-1))
                coords_right_list.append(torch.stack([stitch_x, stitch_y, t_vec_r], dim=-1))
            elif spatial_dim == 1:
                coords_left_list.append(torch.stack([stitch_x, t_vec_l], dim=-1))
                coords_right_list.append(torch.stack([stitch_x, t_vec_r], dim=-1))
        coords_left = torch.cat(coords_left_list, dim=0).unsqueeze(0)
        coords_right = torch.cat(coords_right_list, dim=0).unsqueeze(0)
        left_indices = []
        right_indices = []
        for b in range(batch_size):
            base = b * num_chunks
            for i in range(num_chunks - 1):
                left_indices.append(base + i)
                right_indices.append(base + i + 1)
        left_indices = torch.tensor(left_indices, device=device)
        right_indices = torch.tensor(right_indices, device=device)
        grid_x = torch.linspace(0, 1, spatial_res_x, device=device)
        if spatial_dim == 2:
            grid_y = torch.linspace(0, 1, spatial_res_y, device=device)

        def _decode_u_values(z_batch, coords):
            coord_slice = coords.unsqueeze(0).expand(z_batch.shape[0], -1, -1)
            preds = decoder(z_batch, coord_slice, None)
            pred_u = preds.get("u", preds.get("uv", None))
            if pred_u is None:
                raise ValueError("Decoder must return 'u' or 'uv' for low-resolution observation loss")
            if pred_u.ndim == 2:
                pred_u = pred_u.unsqueeze(-1)
            return pred_u

        def decode_downsampled_window_field(
            z_batch, actual_frames, target_lr_shape, selected_cell_ids=None, selected_frame_ids=None
        ):
            actual_frames = int(actual_frames)
            if actual_frames <= 0:
                raise ValueError("actual_frames must be positive for low-resolution observation loss")
            factor = max(1, int(lr_downsample_factor))
            time_factor = max(1, int(lr_time_downsample_factor))
            operator = lr_downsample_operator.lower()
            if operator in {"nearest", "subsample", "strided"}:
                operator = "stride"
            if operator not in {"avg", "average", "avg_pool", "mean", "stride"}:
                raise ValueError(
                    f"Unsupported low-resolution downsampling operator: {lr_downsample_operator}"
                )
            full_t_all = torch.linspace(0, 1, window_size_frames, device=device)
            if selected_frame_ids is None:
                if time_factor > 1:
                    frame_ids = (
                        torch.arange(int(target_lr_shape[-1]), device=device, dtype=torch.long)
                        * time_factor
                    )
                else:
                    frame_ids = torch.arange(
                        min(actual_frames, int(target_lr_shape[-1])), device=device, dtype=torch.long
                    )
            else:
                frame_ids = selected_frame_ids.to(device=device, dtype=torch.long).clamp(
                    0, max(0, window_size_frames - 1)
                )
                frame_ids = torch.unique(frame_ids, sorted=True)
            frame_ids = frame_ids[frame_ids < min(actual_frames, window_size_frames)]
            t_vals = full_t_all[frame_ids]
            decode_frames = int(t_vals.numel())
            if decode_frames <= 0:
                raise ValueError(
                    "selected_frame_ids must leave at least one frame for low-resolution observation loss"
                )
            coord_chunk = max(1, int(os.environ.get("PAPER_LR_OBS_COORD_CHUNK_SIZE", "8192")))
            cell_chunk = max(1, int(os.environ.get("PAPER_LR_OBS_CELL_CHUNK_SIZE", "128")))
            if spatial_dim == 2:
                h_lr = int(target_lr_shape[2])
                w_lr = int(target_lr_shape[3])
                total_cells = h_lr * w_lr
                subpoints = 1 if operator == "stride" else factor * factor
                cells_per_chunk = min(
                    cell_chunk, max(1, coord_chunk // max(1, subpoints * actual_frames))
                )
                if selected_cell_ids is None:
                    active_cells = torch.arange(total_cells, device=device)
                    selected_mode = False
                else:
                    active_cells = selected_cell_ids.to(device=device, dtype=torch.long).clamp(
                        0, total_cells - 1
                    )
                    active_cells = torch.unique(active_cells, sorted=True)
                    selected_mode = True
                lowres_parts = []
                if operator == "stride":
                    xs_lr = grid_x[::factor][:h_lr]
                    ys_lr = grid_y[::factor][:w_lr]
                else:
                    xs_lr = grid_x[: h_lr * factor].reshape(h_lr, factor)
                    ys_lr = grid_y[: w_lr * factor].reshape(w_lr, factor)
                cells_per_chunk = min(
                    cell_chunk, max(1, coord_chunk // max(1, subpoints * decode_frames))
                )
                for cell_start in range(0, int(active_cells.numel()), cells_per_chunk):
                    cell_end = min(int(active_cells.numel()), cell_start + cells_per_chunk)
                    cell_ids = active_cells[cell_start:cell_end]
                    ix = cell_ids // w_lr
                    iy = cell_ids % w_lr
                    if operator == "stride":
                        x_sub = xs_lr[ix].unsqueeze(1)
                        y_sub = ys_lr[iy].unsqueeze(1)
                    else:
                        x_block = xs_lr[ix]
                        y_block = ys_lr[iy]
                        x_sub = (
                            x_block[:, :, None]
                            .expand(-1, factor, factor)
                            .reshape(cell_ids.numel(), factor * factor)
                        )
                        y_sub = (
                            y_block[:, None, :]
                            .expand(-1, factor, factor)
                            .reshape(cell_ids.numel(), factor * factor)
                        )
                    x_rep = x_sub[:, :, None].expand(-1, -1, decode_frames).reshape(-1)
                    y_rep = y_sub[:, :, None].expand(-1, -1, decode_frames).reshape(-1)
                    t_rep = (
                        t_vals[None, None, :].expand(cell_ids.numel(), x_sub.shape[1], -1).reshape(-1)
                    )
                    coords = torch.stack([x_rep, y_rep, t_rep], dim=-1)
                    pred = _decode_u_values(z_batch, coords)
                    pred = pred.reshape(
                        z_batch.shape[0], cell_ids.numel(), x_sub.shape[1], decode_frames, -1
                    )
                    lowres_parts.append(pred.mean(dim=2))
                pred_lr = torch.cat(lowres_parts, dim=1)
                if selected_mode:
                    return pred_lr.permute(0, 3, 1, 2).contiguous()
                return (
                    pred_lr.reshape(z_batch.shape[0], h_lr, w_lr, decode_frames, -1)
                    .permute(0, 4, 1, 2, 3)
                    .contiguous()
                )
            else:
                s_lr = int(target_lr_shape[2])
                subpoints = 1 if operator == "stride" else factor
                if selected_cell_ids is None:
                    active_cells = torch.arange(s_lr, device=device)
                    selected_mode = False
                else:
                    active_cells = selected_cell_ids.to(device=device, dtype=torch.long).clamp(
                        0, s_lr - 1
                    )
                    active_cells = torch.unique(active_cells, sorted=True)
                    selected_mode = True
                lowres_parts = []
                xs_lr = (
                    grid_x[::factor][:s_lr]
                    if operator == "stride"
                    else grid_x[: s_lr * factor].reshape(s_lr, factor)
                )
                cells_per_chunk = min(
                    cell_chunk, max(1, coord_chunk // max(1, subpoints * decode_frames))
                )
                for cell_start in range(0, int(active_cells.numel()), cells_per_chunk):
                    cell_end = min(int(active_cells.numel()), cell_start + cells_per_chunk)
                    cell_ids = active_cells[cell_start:cell_end]
                    if operator == "stride":
                        x_sub = xs_lr[cell_ids].unsqueeze(1)
                    else:
                        x_sub = xs_lr[cell_ids]
                    x_rep = x_sub[:, :, None].expand(-1, -1, decode_frames).reshape(-1)
                    t_rep = (
                        t_vals[None, None, :].expand(cell_ids.numel(), x_sub.shape[1], -1).reshape(-1)
                    )
                    coords = torch.stack([x_rep, t_rep], dim=-1)
                    pred = _decode_u_values(z_batch, coords)
                    pred = pred.reshape(
                        z_batch.shape[0], cell_ids.numel(), x_sub.shape[1], decode_frames, -1
                    )
                    lowres_parts.append(pred.mean(dim=2))
                pred_lr = torch.cat(lowres_parts, dim=1)
                if selected_mode:
                    return pred_lr.permute(0, 3, 1, 2).contiguous()
                return (
                    pred_lr.reshape(z_batch.shape[0], s_lr, decode_frames, -1)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )

        def select_lowres_cells(mask_lr):
            max_cells = int(os.environ.get("PAPER_LR_OBS_MAX_CELLS_PER_WINDOW", "0"))
            if max_cells <= 0:
                return None
            if spatial_dim == 2:
                cell_valid = mask_lr.any(dim=(0, 1, 4)).reshape(-1)
            else:
                cell_valid = mask_lr.any(dim=(0, 1, 3)).reshape(-1)
            valid_ids = torch.nonzero(cell_valid, as_tuple=False).reshape(-1)
            if valid_ids.numel() <= max_cells:
                return valid_ids
            positions = (
                torch.linspace(0, valid_ids.numel() - 1, max_cells, device=device).round().long()
            )
            return torch.unique(valid_ids[positions], sorted=True)

        def select_lowres_frames(mask_lr, actual_frames):
            max_frames = int(os.environ.get("PAPER_LR_OBS_MAX_FRAMES_PER_WINDOW", "0"))
            if max_frames <= 0 or actual_frames <= max_frames:
                return None
            if spatial_dim == 2:
                frame_valid = mask_lr.any(dim=(0, 1, 2, 3))
            else:
                frame_valid = mask_lr.any(dim=(0, 1, 2))
            valid_ids = torch.nonzero(frame_valid, as_tuple=False).reshape(-1)
            if valid_ids.numel() <= max_frames:
                return valid_ids
            positions = (
                torch.linspace(0, valid_ids.numel() - 1, max_frames, device=device).round().long()
            )
            return torch.unique(valid_ids[positions], sorted=True)

        def lowres_phase_loss(z_opt, phase_num_chunks, phase_chunk_start_idx):
            if (
                not has_lr_obs
                or lr_obs_full is None
                or lr_obs_mask_full is None
                or (lr_obs_weight <= 0)
            ):
                return torch.tensor(0.0, device=device)
            total_loss = torch.tensor(0.0, device=device)
            total_valid = 0
            cases_by_window = []
            for local_chunk_idx in range(phase_num_chunks):
                global_chunk_idx = int(phase_chunk_start_idx) + local_chunk_idx
                if global_chunk_idx >= len(chunk_start_frames):
                    continue
                start_t = int(chunk_start_frames[global_chunk_idx])
                valid_end_t = min(start_t + window_size_frames, total_frames)
                if valid_end_t <= start_t:
                    continue
                (lr_time_ids, local_full_frame_ids) = lowres_time_ids_for_window(start_t, valid_end_t)
                if lr_time_ids.numel() == 0:
                    continue
                local_indices = []
                target_slices = []
                mask_slices = []
                for b_idx in range(batch_size):
                    global_flat_idx = b_idx * num_chunks + global_chunk_idx
                    if global_flat_idx not in lr_obs_chunk_set:
                        continue
                    target = lr_obs_full[b_idx : b_idx + 1, ..., lr_time_ids]
                    mask = lr_obs_mask_full[b_idx : b_idx + 1, ..., lr_time_ids]
                    if not mask.any():
                        continue
                    local_indices.append(b_idx * phase_num_chunks + local_chunk_idx)
                    target_slices.append(target)
                    mask_slices.append(mask)
                if local_indices:
                    cases_by_window.append(
                        (
                            local_indices,
                            target_slices,
                            mask_slices,
                            valid_end_t - start_t,
                            local_full_frame_ids,
                        )
                    )
            for (
                local_indices,
                target_slices,
                mask_slices,
                actual_frames,
                local_full_frame_ids,
            ) in cases_by_window:
                idx = torch.tensor(local_indices, device=device, dtype=torch.long)
                target_lr = torch.cat(target_slices, dim=0)
                mask_lr = torch.cat(mask_slices, dim=0)
                selected_cells = select_lowres_cells(mask_lr)
                selected_frames = select_lowres_frames(mask_lr, actual_frames)
                decode_frame_ids = local_full_frame_ids
                if selected_frames is not None:
                    decode_frame_ids = decode_frame_ids[selected_frames]
                pred_lr = decode_downsampled_window_field(
                    z_opt[idx], actual_frames, target_lr.shape, selected_cells, decode_frame_ids
                )
                if selected_cells is not None:
                    if spatial_dim == 2:
                        (bsz, channels, h_lr, w_lr, frames) = target_lr.shape
                        target_lr = target_lr.reshape(bsz, channels, h_lr * w_lr, frames)[
                            :, :, selected_cells, :
                        ]
                        mask_lr = mask_lr.reshape(bsz, channels, h_lr * w_lr, frames)[
                            :, :, selected_cells, :
                        ]
                    else:
                        target_lr = target_lr[:, :, selected_cells, :]
                        mask_lr = mask_lr[:, :, selected_cells, :]
                if selected_frames is not None:
                    target_lr = target_lr[..., selected_frames]
                    mask_lr = mask_lr[..., selected_frames]
                if pred_lr.shape != target_lr.shape:
                    common = tuple((min(a, b) for (a, b) in zip(pred_lr.shape, target_lr.shape)))
                    slices = tuple((slice(0, n) for n in common))
                    pred_lr = pred_lr[slices]
                    target_lr = target_lr[slices]
                    mask_lr = mask_lr[slices]
                valid_pred = pred_lr[mask_lr]
                valid_target = target_lr[mask_lr]
                if valid_pred.numel() > 0:
                    total_loss = total_loss + F.mse_loss(
                        valid_pred.view(-1), valid_target.view(-1), reduction="sum"
                    )
                    total_valid += int(valid_pred.numel())
            if total_valid <= 0:
                return total_loss
            return total_loss / float(total_valid)

        def spec_real_phase_loss(z_opt, phase_num_chunks, phase_chunk_start_idx):
            if (
                not has_spec_real_obs
                or spec_obs_full is None
                or spec_obs_mask_full is None
                or (spec_obs_weight <= 0)
            ):
                return torch.tensor(0.0, device=device)
            total_loss = torch.tensor(0.0, device=device)
            total_valid = 0
            full_t_all = torch.linspace(0, 1, window_size_frames, device=device)
            coord_chunk = max(1, int(os.environ.get("PAPER_SPEC_REAL_OBS_COORD_CHUNK_SIZE", "32768")))
            for local_chunk_idx in range(phase_num_chunks):
                global_chunk_idx = int(phase_chunk_start_idx) + local_chunk_idx
                if global_chunk_idx >= len(chunk_start_frames):
                    continue
                start_t = int(chunk_start_frames[global_chunk_idx])
                valid_end_t = min(
                    start_t + window_size_frames, total_frames, int(spec_obs_full.shape[-1])
                )
                if valid_end_t <= start_t:
                    continue
                actual_frames = valid_end_t - start_t
                frame_ids = torch.arange(actual_frames, device=device, dtype=torch.long)
                t_vals = full_t_all[frame_ids]
                s_lr = int(spec_obs_full.shape[2])
                xs = grid_x[::spec_factor][:s_lr]
                if xs.numel() <= 0 or t_vals.numel() <= 0:
                    continue
                (gx, gt) = torch.meshgrid(xs, t_vals, indexing="ij")
                coords = torch.stack([gx.reshape(-1), gt.reshape(-1)], dim=-1)
                for b_idx in range(batch_size):
                    global_flat_idx = b_idx * num_chunks + global_chunk_idx
                    if global_flat_idx not in spec_obs_chunk_set:
                        continue
                    local_idx = b_idx * phase_num_chunks + local_chunk_idx
                    z_one = z_opt[local_idx : local_idx + 1]
                    parts = []
                    for coord_start in range(0, coords.shape[0], coord_chunk):
                        pred = _decode_u_values(z_one, coords[coord_start : coord_start + coord_chunk])
                        parts.append(pred)
                    pred_u = torch.cat(parts, dim=1).reshape(1, s_lr, actual_frames, num_channels)
                    pred_u = pred_u.permute(0, 3, 1, 2).contiguous()
                    pred_spec = torch.fft.fft(pred_u, dim=2).real
                    target_spec = spec_obs_full[b_idx : b_idx + 1, :, :s_lr, start_t:valid_end_t]
                    mask_spec = spec_obs_mask_full[b_idx : b_idx + 1, :, :s_lr, start_t:valid_end_t]
                    if pred_spec.shape != target_spec.shape:
                        common = tuple(
                            (min(a, b) for (a, b) in zip(pred_spec.shape, target_spec.shape))
                        )
                        slices = tuple((slice(0, n) for n in common))
                        pred_spec = pred_spec[slices]
                        target_spec = target_spec[slices]
                        mask_spec = mask_spec[slices]
                    if mask_spec.any():
                        valid_pred = pred_spec[mask_spec]
                        valid_target = target_spec[mask_spec]
                        total_loss = total_loss + F.mse_loss(
                            valid_pred.view(-1), valid_target.view(-1), reduction="sum"
                        )
                        total_valid += int(valid_pred.numel())
            if total_valid <= 0:
                return total_loss
            return total_loss / float(total_valid)

        all_obs_coords_list = []
        all_obs_targets_list = []
        obs_lengths = []
        obs_chunk_indices = []
        lr_obs_chunk_indices = []
        spec_obs_chunk_indices = []
        for i in range(effective_batch):
            seq_idx = i // num_chunks
            chunk_idx = i % num_chunks
            start_t = chunk_start_frames[chunk_idx]
            end_t = start_t + window_size_frames
            valid_end_t = min(end_t, total_frames)
            if has_explicit_u_obs:
                frame_pos = explicit_u_frame_pos[seq_idx]
                upper = max(start_t, valid_end_t - 1)
                point_mask = (frame_pos >= float(start_t)) & (frame_pos <= float(upper))
                if point_mask.sum() > 0:
                    coords_i = explicit_u_coords[seq_idx, point_mask].clone()
                    coords_i[:, -1] = (frame_pos[point_mask] - float(start_t)) / max(
                        1, window_size_frames - 1
                    )
                    coords_i[:, -1] = coords_i[:, -1].clamp(0.0, 1.0)
                    targets_i = explicit_u_values[seq_idx, point_mask]
                    all_obs_coords_list.append(coords_i)
                    all_obs_targets_list.append(targets_i)
                    obs_lengths.append(int(point_mask.sum().item()))
                    obs_chunk_indices.append(i)
            elif start_t < u_obs_full.shape[-1]:
                if spatial_dim == 2:
                    u_slice = u_obs_full[seq_idx, :, :, :, start_t:valid_end_t]
                elif spatial_dim == 1:
                    u_slice = u_obs_full[seq_idx, :, :, start_t:valid_end_t]
                if spatial_dim == 2:
                    mask = ~torch.isnan(u_slice[0])
                    if valid_spatial_mask is not None:
                        import numpy as np

                        vm = (
                            torch.from_numpy(valid_spatial_mask).to(device)
                            if isinstance(valid_spatial_mask, np.ndarray)
                            else valid_spatial_mask.to(device)
                        )
                        mask = mask & vm.unsqueeze(-1)
                elif spatial_dim == 1:
                    mask = ~torch.isnan(u_slice[0])
                    if valid_spatial_mask is not None:
                        import numpy as np

                        vm = (
                            torch.from_numpy(valid_spatial_mask).to(device)
                            if isinstance(valid_spatial_mask, np.ndarray)
                            else valid_spatial_mask.to(device)
                        )
                        mask = mask & vm.unsqueeze(-1)
                if mask.sum() > 0:
                    actual_window_frames = u_slice.shape[-1]
                    full_t_coords_local = torch.linspace(0, 1, window_size_frames, device=device)
                    t_local_vals = full_t_coords_local[:actual_window_frames]
                    if spatial_dim == 2:
                        (gx, gy, gt) = torch.meshgrid(grid_x, grid_y, t_local_vals, indexing="ij")
                        valid_x = gx[mask]
                        valid_y = gy[mask]
                        valid_t = gt[mask]
                        coords_i = torch.stack([valid_x, valid_y, valid_t], dim=-1)
                    elif spatial_dim == 1:
                        (gx, gt) = torch.meshgrid(grid_x, t_local_vals, indexing="ij")
                        valid_x = gx[mask]
                        valid_t = gt[mask]
                        coords_i = torch.stack([valid_x, valid_t], dim=-1)
                    all_obs_coords_list.append(coords_i)
                    targets_list = []
                    for c in range(num_channels):
                        if spatial_dim == 2:
                            targets_list.append(u_slice[c][mask])
                        elif spatial_dim == 1:
                            targets_list.append(u_slice[c][mask])
                    targets_i = torch.stack(targets_list, dim=-1)
                    all_obs_targets_list.append(targets_i)
                    obs_lengths.append(mask.sum().item())
                    obs_chunk_indices.append(i)
            if has_lr_obs and lowres_has_obs_for(seq_idx, start_t, valid_end_t):
                lr_obs_chunk_indices.append(i)
            if has_spec_real_obs and spec_real_has_obs_for(seq_idx, start_t, valid_end_t):
                spec_obs_chunk_indices.append(i)
        has_obs = len(obs_chunk_indices) > 0
        if has_obs:
            max_obs_len = max(obs_lengths)
            obs_chunk_indices_tensor = torch.tensor(obs_chunk_indices, device=device, dtype=torch.long)
            num_obs_chunks = len(obs_lengths)
            coord_dim = 3 if spatial_dim == 2 else 2
            padded_obs_coords = torch.zeros(num_obs_chunks, max_obs_len, coord_dim, device=device)
            padded_obs_targets = torch.zeros(num_obs_chunks, max_obs_len, num_channels, device=device)
            obs_mask = torch.zeros(num_obs_chunks, max_obs_len, dtype=torch.bool, device=device)
            for idx, (coords_i, targets_i, length) in enumerate(
                zip(all_obs_coords_list, all_obs_targets_list, obs_lengths)
            ):
                padded_obs_coords[idx, :length] = coords_i
                padded_obs_targets[idx, :length] = targets_i
                obs_mask[idx, :length] = True
            print(
                f"  Observation chunks: {num_obs_chunks}, Max obs length: {max_obs_len}, Channels: {num_channels}"
            )
        obs_chunk_set = set(obs_chunk_indices)
        lr_obs_chunk_set = set(lr_obs_chunk_indices)
        spec_obs_chunk_set = set(spec_obs_chunk_indices)
        chunk_has_obs = [False] * num_chunks
        for i in obs_chunk_set:
            chunk_idx = i % num_chunks
            chunk_has_obs[chunk_idx] = True
        for i in lr_obs_chunk_set:
            chunk_idx = i % num_chunks
            chunk_has_obs[chunk_idx] = True
        for i in spec_obs_chunk_set:
            chunk_idx = i % num_chunks
            chunk_has_obs[chunk_idx] = True
        sampling_phases = []
        i = 0
        first_chunk_fully_observed = False
        if has_obs and u_obs_full is not None:
            first_chunk_valid_frames = min(window_size_frames, total_frames)
            obs_slice = (
                u_obs_full[:, :, :, :first_chunk_valid_frames]
                if spatial_dim == 1
                else u_obs_full[:, :, :, :, :first_chunk_valid_frames]
            )
            if valid_spatial_mask is not None:
                import numpy as np

                if isinstance(valid_spatial_mask, np.ndarray):
                    vm = torch.from_numpy(valid_spatial_mask).to(device)
                else:
                    vm = valid_spatial_mask.to(device)
                if spatial_dim == 2:
                    obs_slice = obs_slice[:, :, vm, :]
                else:
                    obs_slice = obs_slice[:, :, vm, :]
            nan_count = torch.isnan(obs_slice).sum().item()
            total_elements = obs_slice.numel()
            if total_elements > 0 and nan_count / total_elements < 0.01:
                first_chunk_fully_observed = True
        if first_chunk_fully_observed:
            print(
                "  [Initial Window] First chunk is fully observed. Initializing condition from obs directly."
            )
            i = 1
            if encoder is not None and u_obs_full is not None:
                obs_frames_to_encode = (
                    u_obs_full[:, :, :, :window_size_frames]
                    if spatial_dim == 1
                    else u_obs_full[:, :, :, :, :window_size_frames]
                )
                obs_frames_to_encode = obs_frames_to_encode.nan_to_num(0.0)
                with torch.no_grad():
                    mu_param = obs_param if obs_param is not None else None
                    mu_log = None
                    if mu_param is not None:
                        mu_log = torch.log10(mu_param + 1e-10)
                        if mu_log.dim() == 1:
                            mu_log = mu_log.unsqueeze(-1)
                    (z_cond_init, _) = encoder(
                        obs_frames_to_encode, param_cond=mu_log, spatial_cond=None, st_cond=None
                    )
            else:
                z_cond_init = None
                print("  [Warning] Encoder not provided. Cannot encode true prefix conditions!")
        if (
            first_chunk_fully_observed
            and has_obs
            and ("z_cond_init" in locals())
            and (z_cond_init is not None)
        ):
            pass
        force_seq_start_chunk = None
        if force_sequential_after_phys_time is not None:
            try:
                cutoff_phys = float(force_sequential_after_phys_time)
                cutoff_frame = (
                    int(round((cutoff_phys - t_phys_start) / dt_phys)) if dt_phys > 0 else total_frames
                )
                cutoff_frame = max(0, min(cutoff_frame, total_frames))
                for chunk_idx, start_frame in enumerate(chunk_start_frames):
                    valid_end = min(start_frame + window_size_frames, total_frames)
                    if valid_end > cutoff_frame:
                        force_seq_start_chunk = chunk_idx
                        break
                if force_seq_start_chunk is not None:
                    print(
                        f"  [Schedule] Forcing conditional sequential sampling after t={cutoff_phys:.6g} (frame {cutoff_frame}, chunk {force_seq_start_chunk})."
                    )
            except (TypeError, ValueError):
                force_seq_start_chunk = None
        if generation_paradigm == "parallel_then_sequential":
            last_obs_idx = max([j for j in range(num_chunks) if chunk_has_obs[j]], default=-1)
            if force_seq_start_chunk is not None:
                last_obs_idx = min(last_obs_idx, force_seq_start_chunk - 1)
            if last_obs_idx >= i:
                if last_obs_idx == i or last_obs_idx == 0:
                    sampling_phases.append(
                        (i, last_obs_idx + 1, True, phase1_mode, phase1_guidance_algo, False)
                    )
                else:
                    sampling_phases.append(
                        (i, last_obs_idx, True, phase1_mode, phase1_guidance_algo, False)
                    )
                    sampling_phases.append(
                        (
                            last_obs_idx,
                            last_obs_idx + 1,
                            False,
                            "cond_guide_gen",
                            phase2_guidance_algo,
                            True,
                        )
                    )
                i = last_obs_idx + 1
            for chunk_i in range(i, num_chunks):
                sampling_phases.append(
                    (chunk_i, chunk_i + 1, False, phase2_mode, phase2_guidance_algo, False)
                )
        else:
            while i < num_chunks:
                start = i
                if chunk_has_obs[i]:
                    while i < num_chunks and chunk_has_obs[i]:
                        i += 1
                    for chunk_i in range(start, i):
                        sampling_phases.append(
                            (chunk_i, chunk_i + 1, False, phase1_mode, phase1_guidance_algo, False)
                        )
                else:
                    while i < num_chunks and (not chunk_has_obs[i]):
                        i += 1
                    for chunk_i in range(start, i):
                        sampling_phases.append(
                            (chunk_i, chunk_i + 1, False, phase2_mode, phase2_guidance_algo, False)
                        )
        print(f"  Chunk observation status: {chunk_has_obs}")
        if max_parallel_phase_chunks is not None and int(max_parallel_phase_chunks) > 0:
            max_parallel_phase_chunks = int(max_parallel_phase_chunks)
            split_phases = []
            for phase_start, phase_end, is_parallel, mode, algo, is_transition in sampling_phases:
                if is_parallel and phase_end - phase_start > max_parallel_phase_chunks:
                    cursor = phase_start
                    while cursor < phase_end:
                        next_cursor = min(phase_end, cursor + max_parallel_phase_chunks)
                        split_phases.append((cursor, next_cursor, True, mode, algo, is_transition))
                        cursor = next_cursor
                else:
                    split_phases.append(
                        (phase_start, phase_end, is_parallel, mode, algo, is_transition)
                    )
            if split_phases != sampling_phases:
                print(f"  Applied max_parallel_phase_chunks={max_parallel_phase_chunks}")
                sampling_phases = split_phases
        print(f"  Sampling phases: {sampling_phases}")
        coords_f_const = None
        indices_f_const = None
        if param_consistency_weight > 0:
            num_f_points = int(spatial_res_for_stitch * stitch_sample_ratio)
            fx = torch.rand(num_f_points, device=device)
            if spatial_dim == 2:
                fy = torch.rand(num_f_points, device=device)
                coords_f_const = (
                    torch.stack([fx, fy], dim=-1).unsqueeze(0).expand(effective_batch, -1, -1)
                )
            elif spatial_dim == 1:
                coords_f_const = fx.unsqueeze(-1).unsqueeze(0).expand(effective_batch, -1, -1)
        dt = 1.0 / steps
        loss_info = {
            "stitch": 0.0,
            "obs": 0.0,
            "param": 0.0,
            "f_obs": 0.0,
            "param_obs": 0.0,
            "reg": 0.0,
            "physics": 0.0,
            "physics_raw": 0.0,
            "physics_weighted": 0.0,
            "physics_weight": 0.0,
            "conservation_residual": 0.0,
        }
        record_dfvm_history = bool(
            physics_config.get("record_dfvm_history", physics_config.get("record_dfvm_metrics", False))
        )
        dfvm_loss_history = []

        def compute_phase_loss(
            z_opt,
            phase_left_indices,
            phase_right_indices,
            phase_obs_chunk_indices,
            phase_padded_obs_data,
            phase_padded_obs_targets,
            phase_obs_mask,
            phase_f_const_data,
            phase_num_chunks,
            pseudo_obs_data=None,
            pseudo_obs_targets=None,
            current_obs_weight=None,
            current_stitch_weight=None,
            current_physics_weight=None,
            phase_chunk_start_idx=0,
            prev_phase_last_chunk_z_for_physics=None,
            intra_dfvm_batch_indices_by_chunk=None,
            cross_dfvm_boundary_groups=None,
            cross_dfvm_prev_phase_curr_batch_indices=None,
        ):
            """
            计算给定 latent z_opt 的所有损失项。
            """
            active_obs_weight = current_obs_weight if current_obs_weight is not None else obs_weight
            active_stitch_weight = (
                current_stitch_weight if current_stitch_weight is not None else stitch_weight
            )
            active_phys_weight = (
                current_physics_weight if current_physics_weight is not None else physics_loss_weight
            )
            loss = torch.tensor(0.0, device=device)
            loss_components = {
                "stitch": 0.0,
                "obs": 0.0,
                "lr_obs": 0.0,
                "param": 0.0,
                "f_obs": 0.0,
                "param_obs": 0.0,
                "physics": 0.0,
                "physics_raw": 0.0,
                "physics_weighted": 0.0,
                "physics_weight": float(active_phys_weight),
                "conservation_residual": 0.0,
            }
            phase_effective_batch = batch_size * phase_num_chunks
            phase_has_obs = phase_obs_chunk_indices is not None and len(phase_obs_chunk_indices) > 0
            has_pseudo_obs = pseudo_obs_data is not None and pseudo_obs_targets is not None
            if active_stitch_weight > 0 and len(phase_left_indices) > 0:
                z_l = z_opt[phase_left_indices]
                z_r = z_opt[phase_right_indices]
                c_l = coords_left.expand(z_l.shape[0], -1, -1)
                c_r = coords_right.expand(z_r.shape[0], -1, -1)
                if active_stitch_weight > 0:
                    batch_size_stitch = z_l.shape[0]
                    sub_batch_stitch = max(1, 4 // max(1, phase_num_chunks // 8))
                    total_stitch_loss = torch.tensor(0.0, device=device)
                    for sub_idx in range(0, batch_size_stitch, sub_batch_stitch):
                        sub_z_l = z_l[sub_idx : sub_idx + sub_batch_stitch]
                        sub_c_l = c_l[sub_idx : sub_idx + sub_batch_stitch]
                        sub_z_r = z_r[sub_idx : sub_idx + sub_batch_stitch]
                        sub_c_r = c_r[sub_idx : sub_idx + sub_batch_stitch]
                        preds_l = decoder(sub_z_l, sub_c_l, None)
                        preds_r = decoder(sub_z_r, sub_c_r, None)
                        if (
                            "u" in preds_l
                            and "u" in preds_r
                            and (preds_l["u"] is not None)
                            and (preds_r["u"] is not None)
                        ):
                            val_l = preds_l["u"]
                            val_r = preds_r["u"]
                        else:
                            val_l = preds_l["uv"]
                            val_r = preds_r["uv"]
                        sub_loss = F.mse_loss(val_l, val_r)
                        w_mass = physics_config["macro_mass_weight"]
                        w_energy = physics_config["macro_energy_weight"]
                        w_momentum = physics_config["macro_momentum_weight"]
                        macro_loss_total = torch.tensor(0.0, device=val_l.device)
                        if active_phys_weight > 0 and w_mass > 0:
                            macro_loss_total += w_mass * self.compute_macro_mass_loss(val_l, val_r)
                        if active_phys_weight > 0 and w_energy > 0:
                            macro_loss_total += w_energy * self.compute_macro_energy_loss(val_l, val_r)
                        if active_phys_weight > 0 and w_momentum > 0:
                            macro_loss_total += w_momentum * self.compute_macro_momentum_loss(
                                val_l, val_r, overlap_frames_for_stitch, num_stitch_points_per_frame
                            )
                        sub_loss = sub_loss + macro_loss_total
                        loss_components["physics"] = loss_components.get("physics", 0.0) + (
                            active_phys_weight * macro_loss_total
                        ).item() * (sub_z_l.shape[0] / batch_size_stitch)
                        weight = sub_z_l.shape[0] / batch_size_stitch
                        total_stitch_loss += sub_loss * weight
                    loss_components["stitch"] = total_stitch_loss.item()
                    loss += active_stitch_weight * total_stitch_loss
            if param_consistency_weight > 0 and phase_num_chunks > 1:
                param_loss = torch.tensor(0.0, device=device)
                if phase_f_const_data is not None:
                    preds_params = decoder(z_opt, None, phase_f_const_data)
                else:
                    preds_params = decoder(z_opt, None, None)
                if "mu" in preds_params and preds_params["mu"] is not None:
                    pred_mu = preds_params["mu"]
                    if pred_mu.ndim == 1:
                        pred_mu = pred_mu.unsqueeze(1)
                    pred_mu_view = pred_mu.view(batch_size, phase_num_chunks, -1)
                    mu_mean = pred_mu_view.mean(dim=1, keepdim=True)
                    param_loss += F.mse_loss(pred_mu_view, mu_mean.expand_as(pred_mu_view))
                if "f" in preds_params and preds_params["f"] is not None:
                    pred_f = preds_params["f"]
                    pred_f_view = pred_f.view(batch_size, phase_num_chunks, -1)
                    f_mean = pred_f_view.mean(dim=1, keepdim=True)
                    param_loss += F.mse_loss(pred_f_view, f_mean.expand_as(pred_f_view))
                if param_loss.item() > 0:
                    loss_components["param"] = param_loss.item()
                    loss += param_consistency_weight * param_loss

            def obs_residual_loss(pred, target):
                obs_loss_type = os.environ.get("PAPER_OBS_LOSS_TYPE", "mse").lower()
                diff = pred.view(-1) - target.view(-1)
                if obs_loss_type == "mse":
                    return diff.square().mean()
                if obs_loss_type == "huber":
                    delta = max(float(os.environ.get("PAPER_OBS_HUBER_DELTA", "0.1")), 1e-12)
                    abs_diff = diff.abs()
                    return torch.where(
                        abs_diff <= delta, 0.5 * diff.square(), delta * (abs_diff - 0.5 * delta)
                    ).mean()
                if obs_loss_type == "charbonnier":
                    eps = max(float(os.environ.get("PAPER_OBS_CHARBONNIER_EPS", "0.01")), 1e-12)
                    return torch.sqrt(diff.square() + eps * eps).mean() - eps
                raise ValueError(f"Unsupported PAPER_OBS_LOSS_TYPE={obs_loss_type!r}")

            if active_obs_weight > 0 and phase_has_obs:
                z_obs = z_opt[phase_obs_chunk_indices]
                batch_size_obs = z_obs.shape[0]
                sub_batch_obs = max(1, 4 // max(1, phase_num_chunks // 4))
                total_obs_loss_val = torch.tensor(0.0, device=device)
                for sub_idx in range(0, batch_size_obs, sub_batch_obs):
                    sub_z_obs = z_obs[sub_idx : sub_idx + sub_batch_obs]
                    sub_padded_obs_data = phase_padded_obs_data[sub_idx : sub_idx + sub_batch_obs]
                    sub_padded_obs_targets = phase_padded_obs_targets[
                        sub_idx : sub_idx + sub_batch_obs
                    ]
                    sub_obs_mask = phase_obs_mask[sub_idx : sub_idx + sub_batch_obs]
                    coord_chunk_size = int(os.environ.get("PAPER_OBS_COORD_CHUNK_SIZE", "0"))
                    can_chunk_coords = (
                        coord_chunk_size > 0
                        and sub_padded_obs_data.ndim == 3
                        and (sub_padded_obs_data.shape[1] > coord_chunk_size)
                        and (obs_type != "fft_real")
                    )
                    if can_chunk_coords:
                        total_valid_values = phase_padded_obs_targets[phase_obs_mask].numel() + 1e-08
                        for coord_start in range(0, sub_padded_obs_data.shape[1], coord_chunk_size):
                            coord_end = min(
                                coord_start + coord_chunk_size, sub_padded_obs_data.shape[1]
                            )
                            sub_coords_chunk = sub_padded_obs_data[:, coord_start:coord_end]
                            sub_targets_chunk = sub_padded_obs_targets[:, coord_start:coord_end]
                            sub_mask_chunk = sub_obs_mask[:, coord_start:coord_end]
                            if not sub_mask_chunk.any():
                                continue
                            preds_obs = decoder(sub_z_obs, sub_coords_chunk, None)
                            if "u" not in preds_obs or preds_obs["u"] is None:
                                continue
                            pred_u = preds_obs["u"]
                            if pred_u.ndim == 2:
                                pred_u = pred_u.unsqueeze(-1)
                            valid_pred = pred_u[sub_mask_chunk]
                            valid_target = sub_targets_chunk[sub_mask_chunk]
                            if valid_pred.numel() == 0:
                                continue
                            weight = valid_pred.numel() / total_valid_values
                            if obs_type == "fixed_points_squared":
                                total_obs_loss_val += F.mse_loss(valid_pred**2, valid_target) * weight
                            else:
                                total_obs_loss_val += (
                                    obs_residual_loss(valid_pred, valid_target) * weight
                                )
                        continue
                    preds_obs = decoder(sub_z_obs, sub_padded_obs_data, None)
                    if "u" in preds_obs and preds_obs["u"] is not None:
                        pred_u = preds_obs["u"]
                        if pred_u.ndim == 2:
                            pred_u = pred_u.unsqueeze(-1)
                    else:
                        pred_u = None
                    if pred_u is not None:
                        valid_pred = pred_u[sub_obs_mask]
                        valid_target = sub_padded_obs_targets[sub_obs_mask]
                        if valid_pred.numel() > 0:
                            weight = valid_pred.numel() / (
                                phase_padded_obs_targets[phase_obs_mask].numel() + 1e-08
                            )
                            if obs_type == "fixed_points_squared":
                                total_obs_loss_val += F.mse_loss(valid_pred**2, valid_target) * weight
                            elif obs_type == "fft_real":
                                B_sub = pred_u.shape[0]
                                C = pred_u.shape[-1]
                                N = pred_u.shape[1]
                                try:
                                    nx = spatial_res_x
                                    nt = N // nx
                                    pred_reshaped = valid_pred.view(B_sub, nx, nt, C)
                                    target_reshaped = valid_target.view(B_sub, nx, nt, C)
                                    pred_fft = torch.fft.fft(pred_reshaped, dim=1)
                                    pred_fft.imag.zero_()
                                    pred_ifft = torch.fft.ifft(pred_fft, dim=1).real
                                    total_obs_loss_val += (
                                        F.mse_loss(pred_ifft, target_reshaped) * weight
                                    )
                                except:
                                    pred_reshaped = valid_pred.view(B_sub, -1, C)
                                    target_reshaped = valid_target.view(B_sub, -1, C)
                                    pred_fft = torch.fft.fft(pred_reshaped, dim=1)
                                    pred_fft.imag.zero_()
                                    pred_ifft = torch.fft.ifft(pred_fft, dim=1).real
                                    total_obs_loss_val += (
                                        F.mse_loss(pred_ifft, target_reshaped) * weight
                                    )
                            else:
                                total_obs_loss_val += (
                                    obs_residual_loss(valid_pred, valid_target) * weight
                                )
                if total_obs_loss_val.item() > 0:
                    loss_components["obs"] = total_obs_loss_val.item()
                    loss += active_obs_weight * total_obs_loss_val
            if active_obs_weight > 0 and has_lr_obs:
                lr_loss_val = lowres_phase_loss(z_opt, phase_num_chunks, phase_chunk_start_idx)
                if lr_loss_val.item() > 0:
                    loss_components["lr_obs"] = lr_loss_val.item()
                    loss_components["obs"] += lr_loss_val.item()
                    loss += active_obs_weight * lr_obs_weight * lr_loss_val
            if active_obs_weight > 0 and has_spec_real_obs:
                spec_loss_val = spec_real_phase_loss(z_opt, phase_num_chunks, phase_chunk_start_idx)
                if spec_loss_val.item() > 0:
                    loss_components["spec_real_obs"] = spec_loss_val.item()
                    loss_components["obs"] += spec_loss_val.item()
                    loss += active_obs_weight * spec_obs_weight * spec_loss_val
            if active_obs_weight > 0 and has_pseudo_obs:
                z_first_chunk = z_opt[:batch_size]
                preds_pseudo = decoder(z_first_chunk, pseudo_obs_data, None)
                if "u" in preds_pseudo and preds_pseudo["u"] is not None:
                    pred_u = preds_pseudo["u"]
                    if pred_u.ndim == 2:
                        pred_u = pred_u.unsqueeze(-1)
                    pseudo_loss = F.mse_loss(pred_u, pseudo_obs_targets)
                    loss_components["obs"] += pseudo_loss.item()
                    loss += active_obs_weight * pseudo_loss
                elif "u" in preds_pseudo:
                    pred_u = preds_pseudo["u"]
                    if pred_u.ndim == 2:
                        pred_u = pred_u.unsqueeze(-1)
                    if pseudo_obs_targets.ndim == 3 and pred_u.ndim == 3:
                        pseudo_loss = F.mse_loss(pred_u, pseudo_obs_targets[:, :, :1])
                    else:
                        target = (
                            pseudo_obs_targets.squeeze(-1)
                            if pseudo_obs_targets.ndim == 3
                            else pseudo_obs_targets
                        )
                        pred = pred_u.squeeze(-1)
                        pseudo_loss = F.mse_loss(pred, target)
                    loss_components["obs"] += pseudo_loss.item()
                    loss += active_obs_weight * pseudo_loss
            if has_f_obs and obs_f_weight > 0:
                z_first_per_batch = z_opt.view(batch_size, phase_num_chunks, *z_opt.shape[1:])[:, 0]
                preds_f = decoder(z_first_per_batch, None, obs_spatial_coords)
                if "f" in preds_f:
                    pred_f = preds_f["f"]
                    if pred_f.ndim == 3:
                        pred_f = pred_f.squeeze(-1)
                    target_f = obs_spatial_values.squeeze(-1)
                    f_obs_loss = F.mse_loss(pred_f, target_f)
                    loss_components["f_obs"] = f_obs_loss.item()
                    loss += obs_f_weight * f_obs_loss
            if has_param_obs and obs_param_weight > 0:
                z_first_per_batch = z_opt.view(batch_size, phase_num_chunks, *z_opt.shape[1:])[:, 0]
                preds_mu = decoder(z_first_per_batch, None, None)
                if "mu" in preds_mu:
                    pred_mu = preds_mu["mu"]
                    if pred_mu.ndim == 1:
                        pred_mu = pred_mu.unsqueeze(-1)
                    param_obs_loss = F.mse_loss(pred_mu, obs_param)
                    loss_components["param_obs"] = param_obs_loss.item()
                    loss += obs_param_weight * param_obs_loss
            if active_phys_weight > 0:
                data_loss_ref = loss.detach().clamp_min(1e-12)
                loss_phys_inter = torch.tensor(0.0, device=device)
                count_inter = 0
                z_view = z_opt.view(batch_size, phase_num_chunks, *z_opt.shape[1:])
                phys_spatial_range = physics_config["spatial_range"]
                loss_kwargs = {k: v for (k, v) in physics_config.items() if k != "spatial_range"}
                phys_type = physics_config["type"]
                pde_name = loss_kwargs.get("pde", "burgers1d")
                if phys_type == "kolmogorov_fourier":
                    from .kolmogorov import physical_loss
                    if (pde_name != "kol2d" or spatial_dim != 2 or batch_size != 1
                            or phase_num_chunks != 1 or window_size_frames != 16
                            or stride_frames != 8 or (spatial_res_x, spatial_res_y) != (64, 64)
                            or generation_paradigm != "sequential"):
                        raise ValueError("Fourier correction requires one sequential Kolmogorov run")
                    loss_phys_inter = physical_loss(
                        z_view[:, 0], prev_phase_last_chunk_z_for_physics, decoder,
                        loss_kwargs["forcing_field"], loss_kwargs["dt"])
                    count_inter = 1
                elif phys_type == "dfvm":
                    if pde_name in ("kol2d", "cylinder2d", "vorticity2d"):
                        raise NotImplementedError(
                            "2D vorticity conservation losses require PAPER_USE_DFVM_METRICS_GENUTILS=1."
                        )
                    dfvm_cross_ratio = loss_kwargs["dfvm_cross_ratio"]
                    if dfvm_cross_ratio > 0:
                        cross_only_unobserved = loss_kwargs.get(
                            "cross_dfvm_only_unobserved_sides", False
                        )
                        for i in range(phase_num_chunks - 1):
                            t_ratio = stride_phys_time / window_phys_time
                            if cross_only_unobserved:
                                if cross_dfvm_boundary_groups is None:
                                    raise ValueError(
                                        "cross_dfvm_boundary_groups is required when cross_dfvm_only_unobserved_sides=True"
                                    )
                                boundary_groups = cross_dfvm_boundary_groups[i]
                                group_specs = (
                                    ("both_free", False, False),
                                    ("left_anchor", True, False),
                                    ("right_anchor", False, True),
                                )
                                for group_name, detach_left, detach_right in group_specs:
                                    batch_idx_tensor = boundary_groups[group_name]
                                    if batch_idx_tensor.numel() == 0:
                                        continue
                                    z_prev = z_view[batch_idx_tensor, i]
                                    z_curr = z_view[batch_idx_tensor, i + 1]
                                    if detach_left:
                                        z_prev = z_prev.detach()
                                    if detach_right:
                                        z_curr = z_curr.detach()
                                    loss_front = self.compute_burgers1d_physics_loss_cross_dfvm(
                                        z_prev,
                                        z_curr,
                                        decoder,
                                        t_prev_norm=t_ratio,
                                        t_curr_norm=0.0,
                                        spatial_range=phys_spatial_range,
                                        window_phys_time=window_phys_time,
                                        normalization_params=normalization_params,
                                        physics_config=loss_kwargs,
                                    )
                                    loss_phys_inter += dfvm_cross_ratio * loss_front
                                    count_inter += 1
                            else:
                                z_prev = z_view[:, i]
                                z_curr = z_view[:, i + 1]
                                loss_front = self.compute_burgers1d_physics_loss_cross_dfvm(
                                    z_prev,
                                    z_curr,
                                    decoder,
                                    t_prev_norm=t_ratio,
                                    t_curr_norm=0.0,
                                    spatial_range=phys_spatial_range,
                                    window_phys_time=window_phys_time,
                                    normalization_params=normalization_params,
                                    physics_config=loss_kwargs,
                                )
                                loss_phys_inter += dfvm_cross_ratio * loss_front
                                count_inter += 1
                        if prev_phase_last_chunk_z_for_physics is not None:
                            t_ratio = stride_phys_time / window_phys_time
                            if cross_only_unobserved:
                                if cross_dfvm_prev_phase_curr_batch_indices is None:
                                    raise ValueError(
                                        "cross_dfvm_prev_phase_curr_batch_indices is required when cross_dfvm_only_unobserved_sides=True"
                                    )
                                batch_idx_tensor = cross_dfvm_prev_phase_curr_batch_indices
                                if batch_idx_tensor.numel() == 0:
                                    loss_front = None
                                else:
                                    z_prev = prev_phase_last_chunk_z_for_physics[
                                        batch_idx_tensor
                                    ].detach()
                                    z_curr = z_view[batch_idx_tensor, 0]
                                    loss_front = self.compute_burgers1d_physics_loss_cross_dfvm(
                                        z_prev,
                                        z_curr,
                                        decoder,
                                        t_prev_norm=t_ratio,
                                        t_curr_norm=0.0,
                                        spatial_range=phys_spatial_range,
                                        window_phys_time=window_phys_time,
                                        normalization_params=normalization_params,
                                        physics_config=loss_kwargs,
                                    )
                            else:
                                z_prev = prev_phase_last_chunk_z_for_physics.detach()
                                z_curr = z_view[:, 0]
                                loss_front = self.compute_burgers1d_physics_loss_cross_dfvm(
                                    z_prev,
                                    z_curr,
                                    decoder,
                                    t_prev_norm=t_ratio,
                                    t_curr_norm=0.0,
                                    spatial_range=phys_spatial_range,
                                    window_phys_time=window_phys_time,
                                    normalization_params=normalization_params,
                                    physics_config=loss_kwargs,
                                )
                            if loss_front is not None:
                                loss_phys_inter += dfvm_cross_ratio * loss_front
                                count_inter += 1
                    dfvm_intra_ratio = loss_kwargs["dfvm_intra_ratio"]
                    if dfvm_intra_ratio > 0:
                        only_unobserved_intra = loss_kwargs.get(
                            "intra_dfvm_only_unobserved_chunks", False
                        )
                        for i in range(phase_num_chunks):
                            if only_unobserved_intra:
                                if intra_dfvm_batch_indices_by_chunk is None:
                                    raise ValueError(
                                        "intra_dfvm_batch_indices_by_chunk is required when intra_dfvm_only_unobserved_chunks=True"
                                    )
                                batch_idx_tensor = intra_dfvm_batch_indices_by_chunk[i]
                                if batch_idx_tensor.numel() == 0:
                                    continue
                                z_chunk = z_view[batch_idx_tensor, i]
                            else:
                                z_chunk = z_view[:, i]
                            chunk_loss = self.compute_burgers1d_physics_loss_dfvm(
                                z_chunk,
                                decoder,
                                spatial_range=phys_spatial_range,
                                window_phys_time=window_phys_time,
                                normalization_params=normalization_params,
                                physics_config=loss_kwargs,
                            )
                            loss_phys_inter += dfvm_intra_ratio * chunk_loss
                            count_inter += 1
                else:
                    for i in range(phase_num_chunks):
                        z_chunk = z_view[:, i]
                        if phys_type == "ad" or phys_type == "pinn":
                            chunk_loss = self.compute_burgers1d_physics_loss_pinn(
                                z_chunk,
                                decoder,
                                spatial_range=phys_spatial_range,
                                window_phys_time=window_phys_time,
                                normalization_params=normalization_params,
                                physics_config=loss_kwargs,
                            )
                        else:
                            chunk_loss = self.compute_burgers1d_physics_loss(
                                z_chunk,
                                decoder,
                                spatial_range=phys_spatial_range,
                                window_phys_time=window_phys_time,
                                normalization_params=normalization_params,
                                physics_config=loss_kwargs,
                            )
                        loss_phys_inter += chunk_loss
                        count_inter += 1
                if count_inter > 0:
                    loss_phys_inter = loss_phys_inter / count_inter
                    raw_phys_loss = loss_phys_inter
                    if phys_type == "kolmogorov_fourier":
                        loss_phys_inter = raw_phys_loss
                    else:
                        phys_scale = data_loss_ref / raw_phys_loss.detach().clamp_min(1e-12)
                        scale_floor = float(os.environ.get("PAPER_PHYSICS_SCALE_FLOOR", "0.0"))
                        if scale_floor > 0.0:
                            phys_scale = phys_scale.clamp_min(scale_floor)
                        phys_scale = phys_scale.clamp(1e-06, 1000000.0)
                        loss_phys_inter = raw_phys_loss * phys_scale
                    loss_components["physics"] = loss_phys_inter.item()
                    loss_components["physics_raw"] = raw_phys_loss.item()
                    loss_components["physics_weight"] = float(active_phys_weight)
                    loss_components["physics_weighted"] = float(
                        active_phys_weight * loss_phys_inter.item()
                    )
                    loss_components["conservation_residual"] = float(raw_phys_loss.item())
                    loss += active_phys_weight * loss_phys_inter
            return (loss, loss_components)

        def create_apply_constraint_for_phase(
            phase_chunk_range,
            phase_left_indices,
            phase_right_indices,
            phase_obs_chunk_indices,
            phase_padded_obs_data,
            phase_padded_obs_targets,
            phase_obs_mask,
            phase_f_const_data,
            phase_num_chunks,
            pseudo_obs_data=None,
            pseudo_obs_targets=None,
            prev_phase_last_chunk_z_for_physics=None,
            intra_dfvm_batch_indices_by_chunk=None,
            cross_dfvm_boundary_groups=None,
            cross_dfvm_prev_phase_curr_batch_indices=None,
            dflow1_init_mode="z1_hat",
            debug_z_init=None,
            current_steps=50,
            dflow1_opt_iter_anneal_override=None,
        ):

            def apply_constraint(z_in, t_val=None, is_last_step=False, opt_iter_progress=None):
                if dynamic_obs_weight and t_val is not None:
                    import math

                    weight_scale = math.exp(6.0 * (t_val - 1.0))
                    active_obs_w = obs_weight * weight_scale
                    active_stitch_w = stitch_weight * weight_scale
                else:
                    active_obs_w = obs_weight
                    active_stitch_w = stitch_weight
                step_idx = int(t_val * current_steps) if t_val is not None else 0
                active_phys_w = physics_loss_weight
                if dynamic_physics_weight and t_val is not None:
                    if not is_last_step:
                        active_phys_w = 0.0
                if dflow1_init_mode == "random_train" and debug_z_init is not None:
                    if debug_z_init.shape[0] == 1 and z_in.shape[0] > 1:
                        z_opt_init = debug_z_init.repeat(z_in.shape[0], 1, 1)
                    else:
                        z_opt_init = debug_z_init
                    z_opt = z_opt_init.clone().detach().to(z_in.device).requires_grad_(True)
                elif dflow1_init_mode == "zero":
                    z_opt = torch.zeros_like(z_in).requires_grad_(True)
                else:
                    z_opt = z_in.clone().detach().requires_grad_(True)
                lr = optimizer_lr
                if lr is None:
                    lr = 1.0 if optimizer_type.lower() == "lbfgs" else 0.01
                active_dflow1_opt_iter_anneal = (
                    dflow1_opt_iter_anneal
                    if dflow1_opt_iter_anneal_override is None
                    else dflow1_opt_iter_anneal_override
                )
                if optimizer_type.lower() == "lbfgs":
                    import math

                    last_step_idx = max(0, current_steps - 1)
                    if not active_dflow1_opt_iter_anneal:
                        current_max_opt_iter = max_opt_iter
                    elif opt_iter_progress is None:
                        iter_scale = math.exp(6.0 * (step_idx - last_step_idx) / max(1, current_steps))
                        current_max_opt_iter = max(
                            1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                        )
                    else:
                        iter_scale = math.exp(6.0 * (opt_iter_progress - 1.0))
                        current_max_opt_iter = max(
                            1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                        )
                    optimizer = torch.optim.LBFGS(
                        [z_opt],
                        lr=lr,
                        max_iter=current_max_opt_iter,
                        tolerance_grad=1e-09,
                        tolerance_change=1e-09,
                        line_search_fn="strong_wolfe",
                    )
                elif optimizer_type.lower() == "adam":
                    import math

                    last_step_idx = max(0, current_steps - 1)
                    if not active_dflow1_opt_iter_anneal:
                        current_max_opt_iter = max_opt_iter
                    elif opt_iter_progress is None:
                        iter_scale = math.exp(6.0 * (step_idx - last_step_idx) / max(1, current_steps))
                        current_max_opt_iter = max(
                            1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                        )
                    else:
                        iter_scale = math.exp(6.0 * (opt_iter_progress - 1.0))
                        current_max_opt_iter = max(
                            1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                        )
                    optimizer = torch.optim.Adam([z_opt], lr=lr)
                elif optimizer_type.lower() == "soap":
                    try:
                        raise ValueError("Use the released L-BFGS optimizer")
                        import math

                        last_step_idx = max(0, current_steps - 1)
                        if not active_dflow1_opt_iter_anneal:
                            current_max_opt_iter = max_opt_iter
                        elif opt_iter_progress is None:
                            iter_scale = math.exp(
                                6.0 * (step_idx - last_step_idx) / max(1, current_steps)
                            )
                            current_max_opt_iter = max(
                                1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                            )
                        else:
                            iter_scale = math.exp(6.0 * (opt_iter_progress - 1.0))
                            current_max_opt_iter = max(
                                1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                            )
                        optimizer = SOAP([z_opt], lr=lr)
                    except ImportError:
                        print("Warning: soap module not found, falling back to Adam")
                        import math

                        last_step_idx = max(0, current_steps - 1)
                        if not active_dflow1_opt_iter_anneal:
                            current_max_opt_iter = max_opt_iter
                        elif opt_iter_progress is None:
                            iter_scale = math.exp(
                                6.0 * (step_idx - last_step_idx) / max(1, current_steps)
                            )
                            current_max_opt_iter = max(
                                1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                            )
                        else:
                            iter_scale = math.exp(6.0 * (opt_iter_progress - 1.0))
                            current_max_opt_iter = max(
                                1, min(max_opt_iter, math.ceil(max_opt_iter * iter_scale))
                            )
                        optimizer = torch.optim.Adam([z_opt], lr=lr)
                else:
                    raise ValueError(f"Unsupported optimizer: {optimizer_type}")
                desc = f"    Opt Step {step_idx}/{current_steps}"
                pbar_opt = tqdm(total=current_max_opt_iter, desc=desc, leave=False)
                opt_call = {"count": 0}

                def closure():
                    seed_val = 42 + step_idx + phase_chunk_range[0] * 1000
                    torch.manual_seed(seed_val)
                    if z_opt.is_cuda:
                        torch.cuda.manual_seed_all(seed_val)
                    optimizer.zero_grad()
                    (loss, components) = compute_phase_loss(
                        z_opt,
                        phase_left_indices,
                        phase_right_indices,
                        phase_obs_chunk_indices,
                        phase_padded_obs_data,
                        phase_padded_obs_targets,
                        phase_obs_mask,
                        phase_f_const_data,
                        phase_num_chunks,
                        pseudo_obs_data,
                        pseudo_obs_targets,
                        current_obs_weight=active_obs_w,
                        current_stitch_weight=active_stitch_w,
                        current_physics_weight=active_phys_w,
                        phase_chunk_start_idx=phase_chunk_range[0],
                        prev_phase_last_chunk_z_for_physics=prev_phase_last_chunk_z_for_physics,
                        intra_dfvm_batch_indices_by_chunk=intra_dfvm_batch_indices_by_chunk,
                        cross_dfvm_boundary_groups=cross_dfvm_boundary_groups,
                        cross_dfvm_prev_phase_curr_batch_indices=cross_dfvm_prev_phase_curr_batch_indices,
                    )
                    if loss.requires_grad:
                        loss.backward()
                    else:
                        raise RuntimeError(
                            f"Loss does not require grad. Loss value: {loss.item()}. Check if weights (obs_weight={obs_weight}, stitch_weight={stitch_weight}) are properly configured."
                        )
                    postfix = {
                        "obs": f"{components['obs']:.4f}",
                        "stitch": f"{components['stitch']:.4f}",
                    }
                    if components["physics"] > 0:
                        postfix["phys"] = f"{components['physics']:.4f}"
                    if components["f_obs"] > 0:
                        postfix["f_obs"] = f"{components['f_obs']:.4f}"
                    if components["param"] > 0:
                        postfix["p_cons"] = f"{components['param']:.4f}"
                    pbar_opt.set_postfix(postfix)
                    pbar_opt.update(1)
                    for k, v in components.items():
                        loss_info[k] = v
                    if record_dfvm_history:
                        dfvm_loss_history.append(
                            {
                                "global_eval": len(dfvm_loss_history),
                                "phase_start": int(phase_chunk_range[0]),
                                "phase_end": int(phase_chunk_range[1]),
                                "step_index": int(step_idx),
                                "num_steps": int(current_steps),
                                "opt_iter": int(opt_call["count"]),
                                "t": float(t_val) if t_val is not None else 0.0,
                                "obs": float(components.get("obs", 0.0)),
                                "stitch": float(components.get("stitch", 0.0)),
                                "physics": float(components.get("physics", 0.0)),
                                "physics_raw": float(components.get("physics_raw", 0.0)),
                                "physics_weighted": float(components.get("physics_weighted", 0.0)),
                                "physics_weight": float(
                                    components.get("physics_weight", active_phys_w)
                                ),
                                "conservation_residual": float(
                                    components.get("conservation_residual", 0.0)
                                ),
                                "total_loss": float(loss.detach().item()),
                            }
                        )
                    opt_call["count"] += 1
                    return loss

                if optimizer_type.lower() == "lbfgs":
                    optimizer.step(closure)
                else:
                    for _ in range(current_max_opt_iter):
                        closure()
                        optimizer.step()
                pbar_opt.close()
                return z_opt.detach()

            return apply_constraint

        def run_sampling_loop(
            z_phase,
            phase_chunk_range,
            apply_constraint_fn,
            desc="Sampling",
            phase_condition=None,
            current_steps=50,
            use_dflow1_mask=None,
        ):
            (phase_start, phase_end) = phase_chunk_range
            phase_num_chunks = phase_end - phase_start
            phase_effective_batch = batch_size * phase_num_chunks
            pbar = tqdm(range(current_steps), desc=desc)
            dt_step = 1.0 / current_steps
            dflow1_steps = None
            dflow1_step_to_order = None
            if use_dflow1_mask is not None:
                dflow1_steps = [idx for (idx, enabled) in enumerate(use_dflow1_mask) if enabled]
                dflow1_step_to_order = {idx: order for (order, idx) in enumerate(dflow1_steps)}
            for step_i in pbar:
                t_val = step_i / current_steps
                with torch.no_grad():
                    t = torch.ones(phase_effective_batch, device=device) * t_val
                    v_pred = get_v_pred(z_phase, t, condition=phase_condition)
                z1_hat = z_phase + (1 - t_val) * v_pred
                z0_hat = z_phase - t_val * v_pred
                z0_adjusted = z0_hat
                do_dflow1 = use_dflow1_mask is None or use_dflow1_mask[step_i]
                if do_dflow1:
                    if use_dflow1_mask is None:
                        physics_start_step = min(
                            current_steps - 1, int(math.ceil(0.9 * current_steps))
                        )
                        apply_physics_step = step_i == physics_start_step
                        opt_iter_progress = (step_i + 1) / current_steps
                    else:
                        physics_dflow1_idx = min(
                            len(dflow1_steps) - 1, max(0, int(math.ceil(0.9 * len(dflow1_steps))) - 1)
                        )
                        apply_physics_step = step_i == dflow1_steps[physics_dflow1_idx]
                        dflow1_order = dflow1_step_to_order[step_i]
                        opt_iter_progress = (dflow1_order + 1) / len(dflow1_steps)
                    z1_adjusted = apply_constraint_fn(
                        z1_hat,
                        t_val=t_val,
                        is_last_step=apply_physics_step,
                        opt_iter_progress=opt_iter_progress,
                    )
                    postfix = {
                        "obs": f"{loss_info['obs']:.4f}",
                        "stitch": f"{loss_info['stitch']:.4f}",
                    }
                    if loss_info["f_obs"] > 0:
                        postfix["f_obs"] = f"{loss_info['f_obs']:.4f}"
                    if loss_info["param_obs"] > 0:
                        postfix["param_obs"] = f"{loss_info['param_obs']:.4f}"
                    if loss_info["param"] > 0:
                        postfix["param"] = f"{loss_info['param']:.4f}"
                    if loss_info["physics"] > 0:
                        postfix["physics"] = f"{loss_info['physics']:.4f}"
                    pbar.set_postfix(postfix)
                    if use_dflow1_mask is not None:
                        pbar.set_description(desc + " [dflow1]")
                else:
                    z1_adjusted = z1_hat
                    if use_dflow1_mask is not None:
                        pbar.set_description(desc + " [cond_gen]")
                v_adjusted = z1_adjusted - z0_adjusted
                z_now = (1 - t_val) * z0_adjusted + t_val * z1_adjusted
                z_phase = z_now + v_adjusted * dt_step
            return z_phase

        def run_optimization_loop_z0(
            z_phase_init,
            phase_chunk_range,
            phase_left_indices,
            phase_right_indices,
            phase_obs_chunk_indices,
            phase_padded_obs_data,
            phase_padded_obs_targets,
            phase_obs_mask,
            phase_f_const_data,
            phase_num_chunks,
            pseudo_obs_data,
            pseudo_obs_targets,
            prev_phase_last_chunk_z_for_physics=None,
            intra_dfvm_batch_indices_by_chunk=None,
            cross_dfvm_boundary_groups=None,
            cross_dfvm_prev_phase_curr_batch_indices=None,
            desc="Optimizing z0",
            phase_condition=None,
        ):
            phase_effective_batch = batch_size * phase_num_chunks
            z0 = z_phase_init.clone().detach().requires_grad_(True)
            lr = optimizer_lr
            if lr is None:
                lr = 1.0 if optimizer_type.lower() == "lbfgs" else 0.01
            if optimizer_type.lower() == "lbfgs":
                optimizer = torch.optim.LBFGS(
                    [z0], lr=lr, max_iter=max_opt_iter, line_search_fn="strong_wolfe"
                )
            elif optimizer_type.lower() == "adam":
                optimizer = torch.optim.Adam([z0], lr=lr)
            elif optimizer_type.lower() == "soap":
                try:
                    raise ValueError("Use the released L-BFGS optimizer")
                    optimizer = SOAP([z0], lr=lr)
                except ImportError:
                    print("Warning: soap module not found, falling back to Adam")
                    optimizer = torch.optim.Adam([z0], lr=lr)
            else:
                raise ValueError(f"Unsupported optimizer: {optimizer_type}")
            pbar = tqdm(total=max_opt_iter, desc=desc)

            def closure():
                seed_val = 42 + phase_chunk_range[0] * 1000
                torch.manual_seed(seed_val)
                if z0.is_cuda:
                    torch.cuda.manual_seed_all(seed_val)
                optimizer.zero_grad()
                z = z0
                dt = 1.0 / steps
                for i in range(steps):
                    t_val = i / steps
                    t = torch.ones(phase_effective_batch, device=device) * t_val
                    v_pred = get_v_pred(z, t, condition=phase_condition)
                    z = z + v_pred * dt
                z_final = z
                (loss, components) = compute_phase_loss(
                    z_final,
                    phase_left_indices,
                    phase_right_indices,
                    phase_obs_chunk_indices,
                    phase_padded_obs_data,
                    phase_padded_obs_targets,
                    phase_obs_mask,
                    phase_f_const_data,
                    phase_num_chunks,
                    pseudo_obs_data,
                    pseudo_obs_targets,
                    current_obs_weight=obs_weight,
                    current_stitch_weight=stitch_weight,
                    current_physics_weight=physics_loss_weight,
                    phase_chunk_start_idx=phase_chunk_range[0],
                    prev_phase_last_chunk_z_for_physics=prev_phase_last_chunk_z_for_physics,
                    intra_dfvm_batch_indices_by_chunk=intra_dfvm_batch_indices_by_chunk,
                    cross_dfvm_boundary_groups=cross_dfvm_boundary_groups,
                    cross_dfvm_prev_phase_curr_batch_indices=cross_dfvm_prev_phase_curr_batch_indices,
                )
                if z0_reg_weight > 0:
                    reg_loss = torch.sum(z0**2) * z0_reg_weight
                    loss += reg_loss
                    components["reg"] = reg_loss.item()
                loss.backward()
                for k, v in components.items():
                    loss_info[k] = v
                if record_dfvm_history:
                    dfvm_loss_history.append(
                        {
                            "global_eval": len(dfvm_loss_history),
                            "phase_start": int(phase_chunk_range[0]),
                            "phase_end": int(phase_chunk_range[1]),
                            "step_index": -2,
                            "num_steps": int(steps),
                            "opt_iter": len(dfvm_loss_history),
                            "t": 1.0,
                            "obs": float(components.get("obs", 0.0)),
                            "stitch": float(components.get("stitch", 0.0)),
                            "physics": float(components.get("physics", 0.0)),
                            "physics_raw": float(components.get("physics_raw", 0.0)),
                            "physics_weighted": float(components.get("physics_weighted", 0.0)),
                            "physics_weight": float(
                                components.get("physics_weight", physics_loss_weight)
                            ),
                            "conservation_residual": float(
                                components.get("conservation_residual", 0.0)
                            ),
                            "total_loss": float(loss.detach().item()),
                        }
                    )
                postfix = {"obs": f"{loss_info['obs']:.4f}", "stitch": f"{loss_info['stitch']:.4f}"}
                if loss_info["reg"] > 0:
                    postfix["reg"] = f"{loss_info['reg']:.4f}"
                if loss_info["physics"] > 0:
                    postfix["physics"] = f"{loss_info['physics']:.4f}"
                pbar.set_postfix(postfix)
                pbar.update(1)
                return loss

            if optimizer_type.lower() == "lbfgs":
                optimizer.step(closure)
            else:
                for _ in range(max_opt_iter):
                    closure()
                    optimizer.step()
            pbar.close()
            with torch.no_grad():
                z = z0
                dt = 1.0 / steps
                for i in range(steps):
                    t_val = i / steps
                    t = torch.ones(phase_effective_batch, device=device) * t_val
                    v_pred = get_v_pred(z, t, condition=phase_condition)
                    z = z + v_pred * dt
            return z

        def extract_pseudo_obs_from_prev_chunk(z_prev_chunk):
            """
            从前一个 chunk 的 latent 中提取伪观测数据。
            使用该 chunk 最后 overlap_frames 帧在采样点上的值作为下一个 chunk 第一个 overlap_frames 帧的观测。
            支持多通道（u 和 v）同时作为伪观测。

            Args:
                z_prev_chunk: [batch_size, C, L_lat] 前一个 chunk 的 latent

            Returns:
                pseudo_coords: [batch_size, N_stitch, coord_dim] 伪观测坐标（归一化到 [0, 1] 窗口内）
                pseudo_targets: [batch_size, N_stitch, C] 伪观测目标值（多通道）
            """
            with torch.no_grad():
                overlap_frames_count = max(1, overlap_frames)
                num_pseudo_points_per_frame = max(1, int(spatial_res_for_stitch * pseudo_obs_ratio))
                if valid_spatial_mask is not None:
                    if spatial_dim == 2:
                        valid_mask_t = (
                            torch.tensor(valid_spatial_mask, device=device)
                            if not isinstance(valid_spatial_mask, torch.Tensor)
                            else valid_spatial_mask.to(device)
                        )
                        valid_indices = torch.nonzero(valid_mask_t)
                        N_valid = valid_indices.shape[0]
                        if N_valid > 0:
                            selected_idx = torch.randint(
                                0, N_valid, (num_pseudo_points_per_frame,), device=device
                            )
                            selected_coords = valid_indices[selected_idx]
                            p_stitch_x = selected_coords[:, 0].float() / max(
                                1, valid_mask_t.shape[0] - 1
                            )
                            p_stitch_y = selected_coords[:, 1].float() / max(
                                1, valid_mask_t.shape[1] - 1
                            )
                        else:
                            p_stitch_x = torch.rand(num_pseudo_points_per_frame, device=device)
                            p_stitch_y = torch.rand(num_pseudo_points_per_frame, device=device)
                    else:
                        p_stitch_x = torch.rand(num_pseudo_points_per_frame, device=device)
                else:
                    p_stitch_x = torch.rand(num_pseudo_points_per_frame, device=device)
                    if spatial_dim == 2:
                        p_stitch_y = torch.rand(num_pseudo_points_per_frame, device=device)
                overlap_indices = list(range(stride_frames, window_size_frames))
                full_t_coords = torch.linspace(0, 1, window_size_frames, device=device)
                t_vals_left = (
                    [full_t_coords[idx].item() for idx in overlap_indices]
                    if overlap_indices
                    else [0.5]
                )
                t_vals_right = (
                    [full_t_coords[idx - stride_frames].item() for idx in overlap_indices]
                    if overlap_indices
                    else [0.5]
                )
                p_coords_left_list = []
                p_coords_right_list = []
                for tl, tr in zip(t_vals_left, t_vals_right):
                    t_vec_l = torch.ones_like(p_stitch_x) * tl
                    t_vec_r = torch.ones_like(p_stitch_x) * tr
                    if spatial_dim == 2:
                        p_coords_left_list.append(
                            torch.stack([p_stitch_x, p_stitch_y, t_vec_l], dim=-1)
                        )
                        p_coords_right_list.append(
                            torch.stack([p_stitch_x, p_stitch_y, t_vec_r], dim=-1)
                        )
                    elif spatial_dim == 1:
                        p_coords_left_list.append(torch.stack([p_stitch_x, t_vec_l], dim=-1))
                        p_coords_right_list.append(torch.stack([p_stitch_x, t_vec_r], dim=-1))
                p_coords_left = torch.cat(p_coords_left_list, dim=0).unsqueeze(0)
                p_coords_right = torch.cat(p_coords_right_list, dim=0).unsqueeze(0)
                c_prev = p_coords_left.expand(batch_size, -1, -1)
                preds_prev = decoder(z_prev_chunk, c_prev, None)
                if "u" in preds_prev and preds_prev["u"] is not None:
                    u_pred = preds_prev["u"]
                    if u_pred.ndim == 3:
                        pseudo_targets = u_pred
                    else:
                        pseudo_targets = u_pred.unsqueeze(-1)
                elif "u" in preds_prev:
                    pseudo_targets = preds_prev["u"]
                    if pseudo_targets.ndim == 2:
                        pseudo_targets = pseudo_targets.unsqueeze(-1)
                else:
                    raise ValueError(
                        "Decoder must return 'u' or 'u' for pseudo observation extraction"
                    )
                pseudo_coords = p_coords_right.expand(batch_size, -1, -1)
                return (pseudo_coords, pseudo_targets)

        print(f"\n{'=' * 60}")
        print(f"Starting phased sampling with {len(sampling_phases)} phases")
        print(
            f"Paradigm: {generation_paradigm} | Phase1: {phase1_mode}({phase1_guidance_algo}) | Phase2: {phase2_mode}({phase2_guidance_algo})"
        )
        print(f"{'=' * 60}")
        z_final = torch.zeros_like(x0)
        if (
            first_chunk_fully_observed
            and has_obs
            and ("z_cond_init" in locals())
            and (z_cond_init is not None)
        ):
            for b in range(batch_size):
                z_final[b * num_chunks] = z_cond_init[b]
        prev_phase_last_chunk_z = None
        for phase_idx, (
            phase_start,
            phase_end,
            is_parallel,
            current_mode,
            current_algo,
            is_transition_phase,
        ) in enumerate(sampling_phases):
            phase_num_chunks = phase_end - phase_start
            phase_effective_batch = batch_size * phase_num_chunks
            phase_dflow1_opt_iter_anneal = (
                False if is_transition_phase else True if is_parallel else dflow1_opt_iter_anneal
            )
            print(
                f"\n--- Phase {phase_idx + 1}/{len(sampling_phases)}: Chunks [{phase_start}, {phase_end}), {('Parallel' if is_parallel else 'Sequential')}, {phase_num_chunks} chunks ---"
            )
            phase_condition = None
            if phase_start > 0:
                cond_indices = []
                for b in range(batch_size):
                    base = b * num_chunks
                    cond_indices.append(base + phase_start - 1)
                cond_indices = torch.tensor(cond_indices, device=device)
                phase_condition = z_final[cond_indices].clone().detach()
            elif first_chunk_fully_observed and phase_start == 0 and (encoder is not None):
                if has_obs and u_obs_full is not None:
                    obs_frames_to_encode = (
                        u_obs_full[:, :, :, :window_size_frames]
                        if spatial_dim == 1
                        else u_obs_full[:, :, :, :, :window_size_frames]
                    )
                    obs_frames_to_encode = obs_frames_to_encode.nan_to_num(0.0)
                    with torch.no_grad():
                        mu_param = obs_param if obs_param is not None else None
                        mu_log = None
                        if mu_param is not None:
                            mu_log = torch.log10(mu_param + 1e-10)
                            if mu_log.dim() == 1:
                                mu_log = mu_log.unsqueeze(-1)
                        (z_cond_init, _) = encoder(
                            obs_frames_to_encode, param_cond=mu_log, spatial_cond=None, st_cond=None
                        )
                        phase_condition = z_cond_init.clone().detach()
            phase_chunk_global_indices = []
            for b in range(batch_size):
                for c in range(phase_start, phase_end):
                    phase_chunk_global_indices.append(b * num_chunks + c)
            phase_chunk_global_indices = torch.tensor(
                phase_chunk_global_indices, device=device, dtype=torch.long
            )
            z_phase = x0[phase_chunk_global_indices].clone()
            phase_left_indices = []
            phase_right_indices = []
            for b in range(batch_size):
                base = b * phase_num_chunks
                for c in range(phase_num_chunks - 1):
                    phase_left_indices.append(base + c)
                    phase_right_indices.append(base + c + 1)
            phase_left_indices = torch.tensor(phase_left_indices, device=device, dtype=torch.long)
            phase_right_indices = torch.tensor(phase_right_indices, device=device, dtype=torch.long)
            phase_obs_local_indices = []
            phase_obs_data_indices = []
            if has_obs:
                obs_chunk_indices_list = obs_chunk_indices
                for local_idx, global_idx in enumerate(phase_chunk_global_indices.tolist()):
                    if global_idx in obs_chunk_set:
                        phase_obs_local_indices.append(local_idx)
                        data_idx = obs_chunk_indices_list.index(global_idx)
                        phase_obs_data_indices.append(data_idx)
            phase_has_obs_data = len(phase_obs_local_indices) > 0
            if phase_has_obs_data:
                phase_obs_local_indices = torch.tensor(
                    phase_obs_local_indices, device=device, dtype=torch.long
                )
                phase_obs_data_indices = torch.tensor(
                    phase_obs_data_indices, device=device, dtype=torch.long
                )
                phase_padded_obs_data = padded_obs_coords[phase_obs_data_indices]
                phase_padded_obs_targets = padded_obs_targets[phase_obs_data_indices]
                phase_obs_mask = obs_mask[phase_obs_data_indices]
            else:
                phase_obs_local_indices = None
                phase_padded_obs_data = None
                phase_padded_obs_targets = None
                phase_obs_mask = None
            intra_dfvm_batch_indices_by_chunk = None
            cross_dfvm_boundary_groups = None
            cross_dfvm_prev_phase_curr_batch_indices = None
            observed_flat_indices = set()
            if phase_obs_local_indices is not None and len(phase_obs_local_indices) > 0:
                observed_flat_indices = {
                    int(flat_idx) for flat_idx in phase_obs_local_indices.detach().cpu().tolist()
                }
            for local_idx, global_idx in enumerate(phase_chunk_global_indices.tolist()):
                if global_idx in lr_obs_chunk_set:
                    observed_flat_indices.add(int(local_idx))
                if global_idx in spec_obs_chunk_set:
                    observed_flat_indices.add(int(local_idx))
            if (
                physics_config.get("type", None) == "dfvm"
                and physics_config.get("dfvm_intra_ratio", 0.0) > 0
                and physics_config.get("intra_dfvm_only_unobserved_chunks", False)
            ):
                intra_dfvm_batch_indices_by_chunk = []
                for chunk_idx in range(phase_num_chunks):
                    unobserved_batch_indices = [
                        b
                        for b in range(batch_size)
                        if b * phase_num_chunks + chunk_idx not in observed_flat_indices
                    ]
                    intra_dfvm_batch_indices_by_chunk.append(
                        torch.tensor(unobserved_batch_indices, device=device, dtype=torch.long)
                    )
            if (
                physics_config.get("type", None) == "dfvm"
                and physics_config.get("dfvm_cross_ratio", 0.0) > 0
                and physics_config.get("cross_dfvm_only_unobserved_sides", False)
            ):
                cross_dfvm_boundary_groups = []
                for chunk_idx in range(phase_num_chunks - 1):
                    both_free = []
                    left_anchor = []
                    right_anchor = []
                    for b in range(batch_size):
                        left_flat_idx = b * phase_num_chunks + chunk_idx
                        right_flat_idx = b * phase_num_chunks + chunk_idx + 1
                        left_observed = left_flat_idx in observed_flat_indices
                        right_observed = right_flat_idx in observed_flat_indices
                        if left_observed and right_observed:
                            continue
                        if left_observed and (not right_observed):
                            left_anchor.append(b)
                        elif not left_observed and right_observed:
                            right_anchor.append(b)
                        else:
                            both_free.append(b)
                    cross_dfvm_boundary_groups.append(
                        {
                            "both_free": torch.tensor(both_free, device=device, dtype=torch.long),
                            "left_anchor": torch.tensor(left_anchor, device=device, dtype=torch.long),
                            "right_anchor": torch.tensor(
                                right_anchor, device=device, dtype=torch.long
                            ),
                        }
                    )
                curr_first_unobserved = [
                    b for b in range(batch_size) if b * phase_num_chunks not in observed_flat_indices
                ]
                cross_dfvm_prev_phase_curr_batch_indices = torch.tensor(
                    curr_first_unobserved, device=device, dtype=torch.long
                )
            phase_f_const_data = None
            if param_consistency_weight > 0 and phase_num_chunks > 1:
                num_f_points = int(spatial_res_for_stitch * stitch_sample_ratio)
                fx = torch.rand(num_f_points, device=device)
                if spatial_dim == 2:
                    fy = torch.rand(num_f_points, device=device)
                    phase_f_const_data = (
                        torch.stack([fx, fy], dim=-1)
                        .unsqueeze(0)
                        .expand(phase_effective_batch, -1, -1)
                    )
                elif spatial_dim == 1:
                    phase_f_const_data = (
                        fx.unsqueeze(-1).unsqueeze(0).expand(phase_effective_batch, -1, -1)
                    )
            pseudo_obs_data = None
            pseudo_obs_targets = None
            if prev_phase_last_chunk_z is not None:
                if current_mode != "pure_cond_gen":
                    (pseudo_obs_data, pseudo_obs_targets) = extract_pseudo_obs_from_prev_chunk(
                        prev_phase_last_chunk_z
                    )
                    print(f"  Using pseudo observations from previous phase: {pseudo_obs_data.shape}")
            current_steps = (
                steps if is_parallel else phase2_steps if phase2_steps is not None else steps
            )
            if current_mode == "pure_cond_gen":
                dt = 1.0 / current_steps
                z_phase_ar = z_phase.clone().detach()
                with torch.no_grad():
                    for step_idx in tqdm(
                        range(current_steps), desc=f"Phase {phase_idx + 1} (pure_cond_gen)"
                    ):
                        t_val = torch.ones(z_phase_ar.shape[0], device=device) * (
                            step_idx / current_steps
                        )
                        v_pred = get_v_pred(z_phase_ar, t_val, condition=phase_condition)
                        z_phase_ar = z_phase_ar + v_pred * dt
                        if step_idx % 50 == 0:
                            torch.cuda.empty_cache()
                z_phase = z_phase_ar
            elif current_mode in ["pure_guide_gen", "cond_guide_gen"]:
                active_condition = phase_condition if current_mode == "cond_guide_gen" else None
                if current_algo == "dflow0":
                    z_phase = run_optimization_loop_z0(
                        z_phase,
                        (phase_start, phase_end),
                        phase_left_indices,
                        phase_right_indices,
                        phase_obs_local_indices,
                        phase_padded_obs_data,
                        phase_padded_obs_targets,
                        phase_obs_mask,
                        phase_f_const_data,
                        phase_num_chunks,
                        pseudo_obs_data,
                        pseudo_obs_targets,
                        prev_phase_last_chunk_z_for_physics=prev_phase_last_chunk_z,
                        intra_dfvm_batch_indices_by_chunk=intra_dfvm_batch_indices_by_chunk,
                        cross_dfvm_boundary_groups=cross_dfvm_boundary_groups,
                        cross_dfvm_prev_phase_curr_batch_indices=cross_dfvm_prev_phase_curr_batch_indices,
                        desc=f"Phase {phase_idx + 1} ({current_mode} - dflow0)",
                        phase_condition=active_condition,
                    )
                elif current_algo == "dflow1":
                    apply_constraint_fn = create_apply_constraint_for_phase(
                        phase_chunk_range=(phase_start, phase_end),
                        phase_left_indices=phase_left_indices,
                        phase_right_indices=phase_right_indices,
                        phase_obs_chunk_indices=phase_obs_local_indices,
                        phase_padded_obs_data=phase_padded_obs_data,
                        phase_padded_obs_targets=phase_padded_obs_targets,
                        phase_obs_mask=phase_obs_mask,
                        phase_f_const_data=phase_f_const_data,
                        phase_num_chunks=phase_num_chunks,
                        pseudo_obs_data=pseudo_obs_data,
                        pseudo_obs_targets=pseudo_obs_targets,
                        prev_phase_last_chunk_z_for_physics=prev_phase_last_chunk_z,
                        intra_dfvm_batch_indices_by_chunk=intra_dfvm_batch_indices_by_chunk,
                        cross_dfvm_boundary_groups=cross_dfvm_boundary_groups,
                        cross_dfvm_prev_phase_curr_batch_indices=cross_dfvm_prev_phase_curr_batch_indices,
                        dflow1_init_mode="z1_hat",
                        debug_z_init=None,
                        current_steps=current_steps,
                        dflow1_opt_iter_anneal_override=phase_dflow1_opt_iter_anneal,
                    )
                    use_dflow1_mask = None
                    if current_mode == "cond_guide_gen":
                        has_obs_in_phase = False
                        if u_obs_full is not None:
                            for b in range(batch_size):
                                for c in range(phase_start, phase_end):
                                    start_t = chunk_start_frames[c]
                                    valid_end_t = min(start_t + window_size_frames, total_frames)
                                    overlap_t = chunk_overlaps[c]
                                    if (
                                        start_t + overlap_t < valid_end_t
                                        and start_t < u_obs_full.shape[-1]
                                    ):
                                        if spatial_dim == 2:
                                            slice_new = u_obs_full[
                                                b, 0, :, :, start_t + overlap_t : valid_end_t
                                            ]
                                            if valid_spatial_mask is not None:
                                                import numpy as np

                                                vm = (
                                                    torch.from_numpy(valid_spatial_mask).to(device)
                                                    if isinstance(valid_spatial_mask, np.ndarray)
                                                    else valid_spatial_mask.to(device)
                                                )
                                                slice_new = slice_new[vm, :]
                                            mask_new = ~torch.isnan(slice_new)
                                        else:
                                            slice_new = u_obs_full[
                                                b, 0, :, start_t + overlap_t : valid_end_t
                                            ]
                                            if valid_spatial_mask is not None:
                                                import numpy as np

                                                vm = (
                                                    torch.from_numpy(valid_spatial_mask).to(device)
                                                    if isinstance(valid_spatial_mask, np.ndarray)
                                                    else valid_spatial_mask.to(device)
                                                )
                                                slice_new = slice_new[vm, :]
                                            mask_new = ~torch.isnan(slice_new)
                                        if mask_new.sum() > 0:
                                            has_obs_in_phase = True
                                            break
                                if has_obs_in_phase:
                                    break
                        use_dflow1_mask = [False] * current_steps
                        default_ratio = 0.1 if is_transition_phase else 0.05
                        ratio_env = os.environ.get("PAPER_COND_DFLOW1_RATIO", "").strip()
                        dflow1_ratio = float(ratio_env) if ratio_env else default_ratio
                        num_dflow1 = max(1, int(current_steps * dflow1_ratio))
                        interval = current_steps // num_dflow1
                        if has_obs_in_phase:
                            print(
                                f"\n  [INFO] Phase chunks [{phase_start}, {phase_end}) HAVE observations. Enabling {num_dflow1} dflow1 guidance steps (every {interval} steps) for STITCH + OBS."
                            )
                        else:
                            print(
                                f"\n  [INFO] Phase chunks [{phase_start}, {phase_end}) HAVE NO new observations, but require STITCH. Enabling {num_dflow1} dflow1 guidance steps (every {interval} steps)."
                            )
                        dflow1_indices = [
                            current_steps - 1 - offset * interval for offset in range(num_dflow1)
                        ]
                        for idx in sorted(dflow1_indices):
                            use_dflow1_mask[idx] = True
                    z_phase = run_sampling_loop(
                        z_phase,
                        (phase_start, phase_end),
                        apply_constraint_fn,
                        desc=f"Phase {phase_idx + 1} ({current_mode} - dflow1)",
                        phase_condition=active_condition,
                        current_steps=current_steps,
                        use_dflow1_mask=use_dflow1_mask,
                    )
                else:
                    raise ValueError(f"Unknown current_algo: {current_algo}")
            else:
                apply_constraint_fn = create_apply_constraint_for_phase(
                    phase_chunk_range=(phase_start, phase_end),
                    phase_left_indices=phase_left_indices,
                    phase_right_indices=phase_right_indices,
                    phase_obs_chunk_indices=phase_obs_local_indices,
                    phase_padded_obs_data=phase_padded_obs_data,
                    phase_padded_obs_targets=phase_padded_obs_targets,
                    phase_obs_mask=phase_obs_mask,
                    phase_f_const_data=phase_f_const_data,
                    phase_num_chunks=phase_num_chunks,
                    pseudo_obs_data=pseudo_obs_data,
                    pseudo_obs_targets=pseudo_obs_targets,
                    prev_phase_last_chunk_z_for_physics=prev_phase_last_chunk_z,
                    intra_dfvm_batch_indices_by_chunk=intra_dfvm_batch_indices_by_chunk,
                    cross_dfvm_boundary_groups=cross_dfvm_boundary_groups,
                    cross_dfvm_prev_phase_curr_batch_indices=cross_dfvm_prev_phase_curr_batch_indices,
                    dflow1_init_mode=dflow1_init_mode,
                    debug_z_init=debug_z_init,
                    current_steps=current_steps,
                    dflow1_opt_iter_anneal_override=phase_dflow1_opt_iter_anneal,
                )
                z_phase = run_sampling_loop(
                    z_phase,
                    (phase_start, phase_end),
                    apply_constraint_fn,
                    desc=f"Phase {phase_idx + 1} ({current_mode})",
                    phase_condition=active_condition,
                    current_steps=current_steps,
                )
            z_phase = z_phase.detach()
            try:
                del apply_constraint_fn
            except:
                pass
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            z_final[phase_chunk_global_indices] = z_phase
            last_chunk_local_indices = torch.tensor(
                [b * phase_num_chunks + (phase_num_chunks - 1) for b in range(batch_size)],
                device=device,
                dtype=torch.long,
            )
            prev_phase_last_chunk_z = z_phase[last_chunk_local_indices].clone()
        z = z_final
        if spatial_dim == 2:
            final_video = torch.zeros(
                batch_size, num_channels, spatial_res_x, spatial_res_y, total_frames, device=device
            )
            counts = torch.zeros(
                batch_size, 1, spatial_res_x, spatial_res_y, total_frames, device=device
            )
        elif spatial_dim == 1:
            final_video = torch.zeros(
                batch_size, num_channels, spatial_res_x, total_frames, device=device
            )
            counts = torch.zeros(batch_size, 1, spatial_res_x, total_frames, device=device)
        print(f"Final decoding: {effective_batch} chunks, num_channels={num_channels}")
        with torch.no_grad():
            grid_x = torch.linspace(0, 1, spatial_res_x, device=device)
            grid_t = torch.linspace(0, 1, window_size_frames, device=device)
            if spatial_dim == 2:
                grid_y = torch.linspace(0, 1, spatial_res_y, device=device)
                (gx, gy, gt) = torch.meshgrid(grid_x, grid_y, grid_t, indexing="ij")
                full_coords = torch.stack([gx, gy, gt], dim=-1).reshape(1, -1, 3)
            elif spatial_dim == 1:
                (gx, gt) = torch.meshgrid(grid_x, grid_t, indexing="ij")
                full_coords = torch.stack([gx, gt], dim=-1).reshape(1, -1, 2)
            N_points = full_coords.shape[1]
            if spatial_dim == 1:
                decode_batch_size = effective_batch
                chunk_size_decode = N_points
            else:
                decode_batch_size = min(8, effective_batch)
                chunk_size_decode = (2048 if (physics_config or {}).get("type") == "kolmogorov_fourier"
                                     else 4096 * 4)
            print(
                f"Final decoding: {effective_batch} chunks, N_points={N_points}, decode_batch_size={decode_batch_size}"
            )
            t_weights = torch.hann_window(window_size_frames, periodic=False).to(device)
            t_weights = t_weights + 1e-06
            if spatial_dim == 1 and effective_batch <= 128:
                full_coords_batch = full_coords.expand(effective_batch, -1, -1)
                preds_all = decoder(z, full_coords_batch, None)
                if "u" in preds_all and preds_all["u"] is not None:
                    u_all = preds_all["u"]
                    if u_all.ndim == 2:
                        u_all = u_all.unsqueeze(-1)
                else:
                    u_all = None
                u_all = u_all.permute(0, 2, 1).reshape(
                    effective_batch, -1, spatial_res_x, window_size_frames
                )
                for i in range(effective_batch):
                    seq_idx = i // num_chunks
                    chunk_idx = i % num_chunks
                    start_t = chunk_start_frames[chunk_idx]
                    end_t = min(start_t + window_size_frames, total_frames)
                    valid_frames = end_t - start_t
                    final_video[seq_idx, :, :, start_t:end_t] = u_all[i, :, :, :valid_frames]
                    counts[seq_idx, :, :, start_t:end_t] = 1.0
            else:
                for batch_start in range(0, effective_batch, decode_batch_size):
                    batch_end = min(batch_start + decode_batch_size, effective_batch)
                    current_batch_size = batch_end - batch_start
                    z_batch = z[batch_start:batch_end]
                    u_chunks_flat = []
                    for j in range(0, N_points, chunk_size_decode):
                        j_end = min(j + chunk_size_decode, N_points)
                        c_batch = full_coords[:, j:j_end, :].expand(current_batch_size, -1, -1)
                        preds = decoder(z_batch, c_batch, None)
                        if "u" in preds and preds["u"] is not None:
                            u_chunk = preds["u"]
                            if u_chunk.ndim == 2:
                                u_chunk = u_chunk.unsqueeze(-1)
                        else:
                            u_chunk = None
                        u_chunks_flat.append(u_chunk)
                    u_decoded = torch.cat(u_chunks_flat, dim=1)
                    if spatial_dim == 2:
                        u_decoded = u_decoded.permute(0, 2, 1).reshape(
                            current_batch_size, -1, spatial_res_x, spatial_res_y, window_size_frames
                        )
                    elif spatial_dim == 1:
                        u_decoded = u_decoded.permute(0, 2, 1).reshape(
                            current_batch_size, -1, spatial_res_x, window_size_frames
                        )
                    for local_idx in range(current_batch_size):
                        global_idx = batch_start + local_idx
                        seq_idx = global_idx // num_chunks
                        chunk_idx = global_idx % num_chunks
                        start_t = chunk_start_frames[chunk_idx]
                        end_t = min(start_t + window_size_frames, total_frames)
                        valid_frames = end_t - start_t
                        if spatial_dim == 2:
                            final_video[seq_idx, :, :, :, start_t:end_t] = u_decoded[
                                local_idx, :, :, :, :valid_frames
                            ]
                            counts[seq_idx, :, :, :, start_t:end_t] = 1.0
                        elif spatial_dim == 1:
                            final_video[seq_idx, :, :, start_t:end_t] = u_decoded[
                                local_idx, :, :, :valid_frames
                            ]
                            counts[seq_idx, :, :, start_t:end_t] = 1.0
        final_u = final_video / (counts + 1e-15)
        pred_f = None
        pred_mu = None
        with torch.no_grad():
            first_chunk_indices = torch.tensor(
                [b * num_chunks for b in range(batch_size)], device=device, dtype=torch.long
            )
            z_first_chunks = z[first_chunk_indices]
            if spatial_dim == 2:
                grid_x_f = torch.linspace(0, 1, spatial_res_x, device=device)
                grid_y_f = torch.linspace(0, 1, spatial_res_y, device=device)
                (gx_f, gy_f) = torch.meshgrid(grid_x_f, grid_y_f, indexing="ij")
                coords_f = torch.stack([gx_f, gy_f], dim=-1).reshape(1, -1, 2)
                coords_f = coords_f.expand(batch_size, -1, -1)
            elif spatial_dim == 1:
                grid_x_f = torch.linspace(0, 1, spatial_res_x, device=device)
                coords_f = grid_x_f.reshape(1, -1, 1).expand(batch_size, -1, -1)
            preds_f_mu = decoder(z_first_chunks, None, coords_f)
            if "f" in preds_f_mu:
                pred_f_flat = preds_f_mu["f"]
                if spatial_dim == 2:
                    pred_f = pred_f_flat.reshape(batch_size, spatial_res_x, spatial_res_y)
                elif spatial_dim == 1:
                    pred_f = pred_f_flat.reshape(batch_size, spatial_res_x)
            if "mu" in preds_f_mu:
                pred_mu = preds_f_mu["mu"]
        final_u = final_video / (counts + 1e-15)
        result = {
            "u": final_u,
            "f": pred_f,
            "mu": pred_mu,
            "z_final": z,
            "final_opt_metrics": dict(loss_info),
            "dfvm_loss_history": dfvm_loss_history,
        }
        print(f"\n==================== 采样完成 ====================")
        print(f"  Output u shape: {final_u.shape}")
        if pred_f is not None:
            print(f"  Output f shape: {pred_f.shape}")
        if pred_mu is not None:
            print(f"  Output mu shape: {pred_mu.shape}")
        return result
