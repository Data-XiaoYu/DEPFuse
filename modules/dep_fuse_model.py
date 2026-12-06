import torch
import torch.nn as nn
from einops import rearrange
import kornia

from modules.dep_fuse_blocks import LayerNorm, FeedForward, TransformerBlock, StarBlock

class ConsistentComplementarySelection(nn.Module):
    def __init__(self, dim, num_heads, bias, attn_mode="origin", de_alpha=1.0, acr_beta=1.0, hybrid_lambda=0.5):
        super(ConsistentComplementarySelection, self).__init__()
        self.num_heads = num_heads
        self.attn_mode = attn_mode
        self.de_alpha = de_alpha
        self.acr_beta = acr_beta
        self.hybrid_lambda = hybrid_lambda
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv_main = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.qkv_dwconv_main = nn.Conv2d(
            dim * 2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)

        self.qkv_aux = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.qkv_dwconv_aux = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def _acr_gate(self, main, aux):
        b, c, _, _ = main.shape
        diff = torch.mean(torch.abs(main - aux), dim=(-2, -1))
        diff = diff.reshape(b, self.num_heads, c // self.num_heads, 1)
        diff = diff - diff.mean(dim=2, keepdim=True)
        diff = diff / (diff.std(dim=2, keepdim=True, unbiased=False) + 1e-6)
        return torch.sigmoid(self.acr_beta * diff)

    def _select_attention(self, score, main, aux, mode):
        attn_pos = score.softmax(dim=-1)
        attn_neg = (-self.de_alpha * score).softmax(dim=-1)

        if mode == "origin":
            return attn_pos
        if mode == "reverse":
            return attn_neg
        if mode == "hybrid":
            lam = min(max(self.hybrid_lambda, 0.0), 1.0)
            return (1.0 - lam) * attn_pos + lam * attn_neg
        if mode in ("adaptive", "acr"):
            gate = self._acr_gate(main, aux)
            return (1.0 - gate) * attn_pos + gate * attn_neg

        raise ValueError("Unsupported attention mode: {}".format(mode))

    def forward(self, main, aux, Rev=None):
        b, c, h, w = main.shape
        mode = self.attn_mode
        if Rev is not None:
            mode = "reverse" if Rev else "origin"
        if mode == "none":
            return torch.zeros_like(main)

        kv = self.qkv_dwconv_main(self.qkv_main(main))
        k, v = kv.chunk(2, dim=1)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = self.qkv_dwconv_aux(self.qkv_aux(aux))
        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        score = (q @ k.transpose(-2, -1)) * self.temperature
        attn = self._select_attention(score, main, aux, mode)

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


class SharedEvidenceExchange(nn.Module):
    def __init__(self, dim=64, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias",
                 attn_mode="origin", de_alpha=1.0, acr_beta=1.0, hybrid_lambda=0.5):
        super(SharedEvidenceExchange, self).__init__()
        self.norm1_vi = LayerNorm(dim, LayerNorm_type)
        self.norm1_ir = LayerNorm(dim, LayerNorm_type)

        self.attn_vi = ConsistentComplementarySelection(dim, num_heads, bias, attn_mode, de_alpha, acr_beta, hybrid_lambda)
        self.attn_ir = ConsistentComplementarySelection(dim, num_heads, bias, attn_mode, de_alpha, acr_beta, hybrid_lambda)

        self.norm2_vi = LayerNorm(dim, LayerNorm_type)
        self.norm2_ir = LayerNorm(dim, LayerNorm_type)

        self.ffn_vi = FeedForward(dim, ffn_expansion_factor, bias)
        self.ffn_ir = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, vi, ir):
        vi_norm = self.norm1_vi(vi)
        ir_norm = self.norm1_ir(ir)

        vi = vi + self.attn_vi(vi_norm, ir_norm)
        vi = vi + self.ffn_vi(self.norm2_vi(vi))

        ir = ir + self.attn_ir(ir_norm, vi_norm)
        ir = ir + self.ffn_ir(self.norm2_ir(ir))

        out = (vi + ir) / 2
        return out


class DiscrepantDetailExchange(nn.Module):
    def __init__(self, dim=64, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias",
                 attn_mode="adaptive", de_alpha=1.0, acr_beta=1.0, hybrid_lambda=0.5):
        super(DiscrepantDetailExchange, self).__init__()
        self.norm1_vi = LayerNorm(dim, LayerNorm_type)
        self.norm1_ir = LayerNorm(dim, LayerNorm_type)

        self.attn_vi = ConsistentComplementarySelection(dim, num_heads, bias, attn_mode, de_alpha, acr_beta, hybrid_lambda)
        self.attn_ir = ConsistentComplementarySelection(dim, num_heads, bias, attn_mode, de_alpha, acr_beta, hybrid_lambda)

        self.norm2_vi = LayerNorm(dim, LayerNorm_type)
        self.norm2_ir = LayerNorm(dim, LayerNorm_type)

        self.ffn_vi = FeedForward(dim, ffn_expansion_factor, bias)
        self.ffn_ir = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, vi, ir):
        vi_norm = self.norm1_vi(vi)
        ir_norm = self.norm1_ir(ir)

        vi = vi + self.attn_vi(vi_norm, ir_norm)
        vi = vi + self.ffn_vi(self.norm2_vi(vi))

        ir = ir + self.attn_ir(ir_norm, vi_norm)
        ir = ir + self.ffn_ir(self.norm2_ir(ir))
        out = torch.max(vi, ir)
        return out
    
    
    
class EvidenceStem(nn.Module):
    def __init__(self, in_c=1,embed_dim=64,bias=False) -> None:
        super().__init__()
        self.stem =  nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)


        self.share_enc = nn.Sequential(*[TransformerBlock(
                                            dim=embed_dim,
                                            num_heads=8,
                                            ffn_expansion_factor=2,
                                            bias=bias,
                                            LayerNorm_type='WithBias')
                          for _ in range(4)])
        self.private_enc = nn.Sequential(*[StarBlock(dim_in=embed_dim,dim_out=embed_dim) for _ in range(2)])

    def forward(self,img):
        x = self.stem(img)
        return self.share_enc(x),self.private_enc(x)





    
class CrossModalProbeDecoder(nn.Module):
    def __init__(self,dim=64,bias=False,out_channels=1):
        super().__init__()
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim), kernel_size=3,stride=1,groups=int(dim), padding=1,bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
        self.sigmoid = nn.Sigmoid()  
    
    
    def forward(self,x):
        return self.sigmoid(self.output(x))
    
class EvidenceDecompositionProbe(nn.Module):
    def __init__(self,dim=64,bias=False):
        super(EvidenceDecompositionProbe,self).__init__()
        self.vi2ir = CrossModalProbeDecoder()
        self.ir2vi = CrossModalProbeDecoder()
        
        self.mse  = nn.MSELoss()
        self.ssim = kornia.losses.SSIMLoss(11, reduction='mean')
        

    def test(self,vi_share,ir_share):
        fake_ir = self.vi2ir(vi_share)
        fake_vi = self.ir2vi(ir_share)
        return fake_ir,fake_vi
    def forward_loss(self,fake,real):
        return 5 * self.ssim(fake, real) + self.mse(fake, real)
    
    def forward(self,vi_share,ir_share,vi,ir):
        fake_ir = self.vi2ir(vi_share)
        fake_vi = self.ir2vi(ir_share)
        
        return self.forward_loss(fake_ir,ir) + self.forward_loss(fake_vi,vi)

    
class DEPEvidenceEncoder(nn.Module):
    def __init__(self, ):
        super(DEPEvidenceEncoder, self).__init__()
        self.enc = EvidenceStem()
    def forward(self, vi, ir):
        vi_share, vi_private = self.enc(vi)
        ir_share, ir_private = self.enc(ir)
        return vi_share, vi_private, ir_share, ir_private




class DEPReconstructionDecoder(nn.Module):
    def __init__(self,dim=64,bias=False):
        super().__init__()
        self.reduce_channel = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=8, ffn_expansion_factor=2,
                                            bias=bias, LayerNorm_type='WithBias') for i in range(2)])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, 1, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
        self.sigmoid = nn.Sigmoid()

    def forward(self,share_feats,private_feats):
        out_feats = torch.cat([share_feats,private_feats],dim=1)
        out_enc_level0 = self.reduce_channel(out_feats)
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        out_enc_level1 = self.output(out_enc_level1)
        return self.sigmoid(out_enc_level1)
    
    
    
class DiscrepantEvidenceFusion(nn.Module):
    def __init__(self, share_attn_mode="origin", private_attn_mode="adaptive",
                 de_alpha=1.0, acr_beta=1.0, hybrid_lambda=0.5):
        super().__init__()
        self.private_attn_mode = private_attn_mode
        self.share_fuse = SharedEvidenceExchange(
            attn_mode=share_attn_mode,
            de_alpha=de_alpha,
            acr_beta=acr_beta,
            hybrid_lambda=hybrid_lambda,
        )
        private_module_mode = "none" if private_attn_mode == "drop_private" else private_attn_mode
        self.private_fuse = DiscrepantDetailExchange(
            attn_mode=private_module_mode,
            de_alpha=de_alpha,
            acr_beta=acr_beta,
            hybrid_lambda=hybrid_lambda,
        )

    def forward(self,vi_share,vi_private,ir_share,ir_private):
        share = self.share_fuse(vi_share,ir_share)
        if self.private_attn_mode == "drop_private":
            return share, torch.zeros_like(vi_private)
        return share,self.private_fuse(vi_private,ir_private)


# Short aliases for simple external imports. Checkpoints are unaffected because
# PyTorch state dictionaries depend on module attributes, not class names.
Encoder = DEPEvidenceEncoder
Decoder = DEPReconstructionDecoder
