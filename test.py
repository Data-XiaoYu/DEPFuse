import os
import numpy as np
import torch
import torch.nn as nn
from skimage.io import imsave
from modules.dep_fuse_model import DEPEvidenceEncoder, DEPReconstructionDecoder, DiscrepantEvidenceFusion
from utils.image_utils import image_read_cv2
from options import  TrainOptions 


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def test(ckpt,vi_path,ir_path,out_path,share_attn_mode='origin',private_attn_mode='adaptive',
         de_alpha=1.0,acr_beta=1.0,hybrid_lambda=0.5):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(out_path, exist_ok=True)
    checkpoint = load_checkpoint(ckpt, device)

    encoder = nn.DataParallel(DEPEvidenceEncoder()).to(device)
    encoder.load_state_dict(checkpoint['encoder'])
    encoder.eval()
    
    decoder = nn.DataParallel(DEPReconstructionDecoder()).to(device)
    decoder.load_state_dict(checkpoint['decoder'])
    decoder.eval()
    
    fuser  = nn.DataParallel(DiscrepantEvidenceFusion(
        share_attn_mode=share_attn_mode,
        private_attn_mode=private_attn_mode,
        de_alpha=de_alpha,
        acr_beta=acr_beta,
        hybrid_lambda=hybrid_lambda,
    )).to(device)
    fuser.load_state_dict(checkpoint['fuse'])
    fuser.eval()

    with torch.no_grad():
        for img_name in sorted(os.listdir(vi_path)):
            ir_file = os.path.join(ir_path, img_name)
            if not os.path.isfile(ir_file):
                continue
            Img_vi = image_read_cv2(os.path.join(vi_path, img_name), mode='GRAY')[np.newaxis, np.newaxis, ...] / 255.0
            Img_ir = image_read_cv2(ir_file, mode='GRAY')[np.newaxis, np.newaxis, ...] / 255.0
            Img_vi = torch.FloatTensor(Img_vi).to(device)
            Img_ir = torch.FloatTensor(Img_ir).to(device)
            vi_share, vi_private, ir_share, ir_private = encoder(Img_vi,Img_ir)
            feats_share, feats_private = fuser(vi_share, vi_private, ir_share, ir_private)
            out = decoder(feats_share, feats_private)
            out = (out - torch.min(out)) / (torch.max(out) - torch.min(out) + 1e-8)
            out = (out * 255.0).cpu().numpy().squeeze(0).squeeze(0).astype('uint8') 
            imsave(os.path.join(out_path, "{}.png".format(img_name.split(sep='.')[0])),out)



if __name__ == "__main__":
    parser = TrainOptions()
    opts = parser.parse()
    test(
        opts.ckpt_path,
        opts.vi_path,
        opts.ir_path,
        opts.out_path,
        opts.shared_response_mode,
        opts.detail_response_mode,
        opts.de_alpha,
        opts.acr_beta,
        opts.hybrid_lambda,
    )    
