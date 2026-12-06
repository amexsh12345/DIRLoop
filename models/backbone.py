import math
from functools import partial

import torch
import torch.nn as nn
from timm.models.layers import DropPath, Mlp, to_2tuple
from timm.layers.weight_init import lecun_normal_, trunc_normal_


def mm_transformer_encoder(args):
    dset = args.dataset
    edim = args.edim
    depth = args.depth
    nframes = args.use_video_frames
    multi_depth = getattr(args, 'multi_depth', 0)

    if dset == 'MOSEI':
        use_text = getattr(args, 'use_text', False)
        text_dim = getattr(args, 'text_dim', 300)
        model = MOSEITransformerBackbone(
            embed_dim=edim,
            depth=depth,
            multi_depth=multi_depth,
            audio_dim=74,
            text_dim=text_dim,
            use_text=use_text,
        )
    elif dset in ['CREMAD', 'KineticSound']:
        if dset == 'CREMAD':
            input_fdim = 64
            input_tdim = 301  # 3 s at 16 kHz, 10 ms hop, centered STFT
        else:
            input_fdim = 64
            input_tdim = 1001  # 10 s, same audio frontend
        model = MBTBackbone(
            embed_dim=edim,
            depth=depth + multi_depth,
            multi_depth=multi_depth,
            nframes=nframes,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
            dset=dset,
        )
    else:
        raise ValueError(f'Unsupported dataset: {dset}')

    return model


def init_weights_vit_timm(module: nn.Module, name: str = ''):
    """ViT weight initialization (timm)."""
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()


def init_weights_vit_jax(module: nn.Module, name: str = '', head_bias: float = 0.):
    """ViT weight initialization (JAX/Flax)."""
    if isinstance(module, nn.Linear):
        if name.startswith('head'):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, head_bias)
        else:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.normal_(module.bias, std=1e-6) if 'mlp' in name else nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        lecun_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()


def init_weights_vit_moco(module: nn.Module, name: str = ''):
    """ViT weight initialization (MoCo v3, excluding PatchEmbed)."""
    if isinstance(module, nn.Linear):
        if 'qkv' in name:
            val = math.sqrt(6. / float(module.weight.shape[0] // 3 + module.weight.shape[1]))
            nn.init.uniform_(module.weight, -val, val)
        else:
            nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()


def get_init_weights_vit(mode='jax', head_bias: float = 0.):
    if 'jax' in mode:
        return partial(init_weights_vit_jax, head_bias=head_bias)
    elif 'moco' in mode:
        return init_weights_vit_moco
    else:
        return init_weights_vit_timm


class LinearEmbed(nn.Module):
    def __init__(self, input_dim=30, output_dim=30):
        super().__init__()
        self.fc = nn.Conv1d(input_dim, output_dim, kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        x = x.squeeze()
        x = self.fc(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, drop_x=0.0):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        # drop_x reserved for multi-modal stochastic depth; identity when drop_x==0
        self.drop_x_1 = DropPath(drop_x) if drop_x > 0. else nn.Identity()
        self.drop_x_2 = DropPath(drop_x) if drop_x > 0. else nn.Identity()

    def forward(self, x):
        x = self.drop_x_1(x) + self.drop_path(self.attn(self.norm1(x)))
        x = self.drop_x_2(x) + self.drop_path(self.mlp(self.norm2(x)))
        return x


class AudioPatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=1, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class VideoPatchEmbed(nn.Module):
    """2D frames stacked as a temporal Conv3d patch embedding."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, frames=3,
                 norm_layer=None, flatten=True):
        super().__init__()
        self.proj = nn.Conv3d(
            in_chans, embed_dim,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.num_patches = (img_size // patch_size) ** 2 * frames

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MBTBackbone(nn.Module):
    """Multimodal Bottleneck Transformer for CREMA-D / Kinetics-Sounds."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, depth=8, multi_depth=2,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, distilled=False, num_bottle_token=4,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=None,
                 act_layer=None, weight_init='', nframes=2, fstride=16, tstride=16,
                 input_fdim=128, input_tdim=1024, dset='CREMAD'):
        super().__init__()

        bot_num_heads = 1
        self.dset = dset
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 2 if distilled else 1
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        self.multi_depth = multi_depth
        self.num_bottle_token = num_bottle_token

        self.cls_token_audio = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.patch_embed_audio = AudioPatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
        num_patches_audio = f_dim * t_dim
        self.patch_embed_audio.num_patches = num_patches_audio
        self.patch_embed_audio.proj = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=(fstride, tstride)
        )
        self.pos_embed_audio = nn.Parameter(torch.zeros(1, num_patches_audio + 1, embed_dim))

        self.cls_token_video = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.patch_embed_video = VideoPatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, frames=nframes,
        )
        num_patches_video = self.patch_embed_video.num_patches
        self.pos_embed_video = nn.Parameter(
            torch.zeros(1, num_patches_video + self.num_tokens, embed_dim)
        )

        self.bot_token = nn.Parameter(torch.zeros(1, num_bottle_token, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.audio_blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
            )
            for i in range(depth - multi_depth)
        ])

        self.video_blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
            )
            for i in range(depth - multi_depth)
        ])

        self.bot_audio_blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=bot_num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
            )
            for i in range(depth - multi_depth, depth)
        ])

        self.bot_video_blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=bot_num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
            )
            for i in range(depth - multi_depth, depth)
        ])

        self.norm_audio = norm_layer(embed_dim)
        self.norm_video = norm_layer(embed_dim)
        self.init_weights(weight_init)

    def get_shape(self, fstride, tstride, input_fdim=128, input_tdim=1024):
        test_input = torch.randn(1, 1, input_fdim, input_tdim)
        test_proj = nn.Conv2d(1, self.embed_dim, kernel_size=(16, 16), stride=(fstride, tstride))
        test_out = test_proj(test_input)
        return test_out.shape[2], test_out.shape[3]

    def init_weights(self, mode=''):
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        trunc_normal_(self.pos_embed_audio, std=.02)
        trunc_normal_(self.pos_embed_video, std=.02)
        nn.init.normal_(self.bot_token, std=.02)
        if self.cls_token_audio is not None:
            nn.init.normal_(self.cls_token_audio, std=1e-6)
            nn.init.normal_(self.cls_token_video, std=1e-6)

    def forward(self, a, v):
        a = a.transpose(2, 3)
        a = self.patch_embed_audio(a)
        v = self.patch_embed_video(v)

        cls_token_audio = self.cls_token_audio.expand(a.shape[0], -1, -1)
        cls_token_video = self.cls_token_video.expand(v.shape[0], -1, -1)

        a = torch.cat((cls_token_audio, a), dim=1)
        v = torch.cat((cls_token_video, v), dim=1)

        a = self.pos_drop(a + self.pos_embed_audio)
        v = self.pos_drop(v + self.pos_embed_video)

        a = self.audio_blocks(a)
        v = self.video_blocks(v)

        bot_token = self.bot_token.expand(a.shape[0], -1, -1)

        for i in range(self.multi_depth):
            a = torch.cat((bot_token, a), dim=1)
            v = torch.cat((bot_token, v), dim=1)

            a = self.bot_audio_blocks[i](a)
            v = self.bot_video_blocks[i](v)

            bot_token = (a[:, :self.num_bottle_token] + v[:, :self.num_bottle_token]) / 2
            a = a[:, self.num_bottle_token:]
            v = v[:, self.num_bottle_token:]

        a = self.norm_audio(a)
        v = self.norm_video(v)
        return a, v


class MOSEITransformerBackbone(nn.Module):
    """Transformer encoder for CMU-MOSEI pre-extracted Visual+Audio or Visual+Text features."""

    def __init__(self, embed_dim=120, depth=4, multi_depth=0, num_heads=8,
                 mlp_ratio=4., qkv_bias=True, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=None, act_layer=None,
                 audio_dim=74, text_dim=300, use_text=False):
        super().__init__()

        self.embed_dim = embed_dim
        self.depth = depth
        self.multi_depth = multi_depth
        self.use_text = use_text

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.cls_token_audio = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token_video = nn.Parameter(torch.zeros(1, 1, embed_dim))

        if use_text:
            self.audio_proj = nn.Linear(text_dim, embed_dim)
        else:
            self.audio_proj = nn.Linear(audio_dim, embed_dim)

        # mosei_senti_data visual features are 35-d
        self.video_proj = nn.Linear(35, embed_dim)

        # audio/vision sequences are commonly length 500; text is 50 (sliced at forward)
        max_seq_len_audio = 500
        max_seq_len_video = 500
        self.pos_embed_audio = nn.Parameter(torch.zeros(1, max_seq_len_audio + 1, embed_dim))
        self.pos_embed_video = nn.Parameter(torch.zeros(1, max_seq_len_video + 1, embed_dim))

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.audio_blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
            )
            for i in range(depth)
        ])

        self.video_blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
            )
            for i in range(depth)
        ])

        self.norm_audio = norm_layer(embed_dim)
        self.norm_video = norm_layer(embed_dim)

        trunc_normal_(self.cls_token_audio, std=.02)
        trunc_normal_(self.cls_token_video, std=.02)
        trunc_normal_(self.pos_embed_audio, std=.02)
        trunc_normal_(self.pos_embed_video, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, a, v):
        B = a.shape[0]

        if a.dim() == 4:
            if a.shape[1] == 1:
                a = a.squeeze(1)
            else:
                a = a.flatten(2).transpose(1, 2)
        elif a.dim() == 2:
            a = a.unsqueeze(1)

        if v.dim() == 5:
            B_v, C, T, H, W = v.shape
            v = v.permute(0, 2, 1, 3, 4).reshape(B_v, T, C * H * W)
        elif v.dim() == 4:
            v = v.flatten(2).transpose(1, 2)
        elif v.dim() == 2:
            v = v.unsqueeze(1)

        if a.shape[-1] != self.embed_dim:
            a = self.audio_proj(a)
        if v.shape[-1] != self.embed_dim:
            v = self.video_proj(v)

        cls_token_audio = self.cls_token_audio.expand(B, -1, -1)
        cls_token_video = self.cls_token_video.expand(B, -1, -1)

        a = torch.cat((cls_token_audio, a), dim=1)
        v = torch.cat((cls_token_video, v), dim=1)

        a = self.pos_drop(a + self.pos_embed_audio[:, :a.shape[1], :])
        v = self.pos_drop(v + self.pos_embed_video[:, :v.shape[1], :])

        for blk in self.audio_blocks:
            a = blk(a)
        for blk in self.video_blocks:
            v = blk(v)

        a = self.norm_audio(a)
        v = self.norm_video(v)
        return a, v
