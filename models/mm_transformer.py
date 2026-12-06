import torch
import torch.nn as nn

from models.backbone import mm_transformer_encoder
from models.fusion import AttnFusion


class MMTransformerAttn(nn.Module):
    def __init__(self, args, n_classes):
        super().__init__()
        edim = args.edim
        self.dataset = args.dataset

        self.encoder = mm_transformer_encoder(args)
        self.fusion_module = AttnFusion(
            embed_dim=edim, output_dim=n_classes, num_heads=1, args=args
        )

        self.a_head = nn.Linear(edim, n_classes)
        self.v_head = nn.Linear(edim, n_classes)

        self.opm_controller = None
        if str(getattr(args, 'method', '')).lower() == 'opm':
            from dirloop.opm import OPMOGMController
            self.opm_controller = OPMOGMController(args)

    def _masked_unimodal_logits(self, token_a, token_v):
        """Unimodal logits via zeroing the other modality (eval mode, no grad)."""
        was_training = self.fusion_module.training
        self.fusion_module.eval()
        try:
            with torch.no_grad():
                zero_a = torch.zeros_like(token_a)
                zero_v = torch.zeros_like(token_v)
                _, _, out_a_only = self.fusion_module(token_a, zero_v)
                _, _, out_v_only = self.fusion_module(zero_a, token_v)
                logits_a = out_a_only[0]
                logits_v = out_v_only[0]
        finally:
            self.fusion_module.train(was_training)
        return logits_a, logits_v

    def forward(self, a, v, label=None, epoch=0):
        token_a, token_v = self.encoder(a, v)
        fa = token_a[:, 0, :]
        fv = token_v[:, 0, :]
        out_a = self.a_head(fa.detach().clone())
        out_v = self.v_head(fv.detach().clone())

        opm_stats = None
        controller = self.opm_controller
        if (
            controller is not None
            and self.training
            and label is not None
            and controller.active(epoch)
        ):
            score_logits_a, score_logits_v = self._masked_unimodal_logits(token_a, token_v)
            opm_stats = controller.compute_statistics(
                score_logits_a, score_logits_v, label
            )
            token_a, token_v, opm_stats = controller.apply_opm(
                token_a, token_v, opm_stats
            )

        _, _, out = self.fusion_module(token_a, token_v)

        output = {
            'token_a': token_a,
            'token_v': token_v,
            'fa': fa,
            'fv': fv,
            'out': out,
            'out_a': out_a,
            'out_v': out_v,
        }
        if opm_stats is not None:
            output['opm_stats'] = opm_stats
        return output
