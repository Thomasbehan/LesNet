"""The network: an open image encoder, retrained end to end, under a readout built for skin spots.

comparison  Each patch is judged by how it looks and by its difference from a second summary of the photo. That summary
            was meant to be plain skin. Trained, it leans towards the spot itself (docs/own-model.md).
evidence    The answer is a weighted sum of what each patch of the photo says. The map shown to the user is that sum
            taken apart, so it is the reason for the answer and not a picture drawn afterwards.
depth       Fine texture lives in early layers and meaning in late ones. The readout sees both.

The seven conditions form one tree, so "cancer" is always the sum of the cancers and can never contradict them.
"""
import timm
import torch
from torch import nn
from torch.nn import functional as F

# three cancers, one that can turn into one, three harmless
LEAVES = ('bcc', 'scc', 'mel', 'ak', 'nevus', 'sebk', 'other')
TRUNK = 'vit_pe_core_small_patch16_384.fb'                            # Apache 2.0


class SpotNet(nn.Module):
    def __init__(self, trunk=TRUNK, size=256, drop_path=.1, pretrained=True):
        super().__init__()
        self.trunk = timm.create_model(trunk, pretrained=pretrained, num_classes=0, img_size=size,
                                       drop_path_rate=drop_path)
        self.trunk.attn_pool = None
        d, n = self.trunk.num_features, len(self.trunk.blocks)
        self.taps = [n // 3 - 1, 2 * n // 3 - 1]
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.taps)
        self.mix = nn.ModuleList(nn.Linear(d, d) for _ in self.taps)
        for m in self.mix:                                            # starts as the plain encoder, learns to look back
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.norm = nn.LayerNorm(d)
        self.look = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 2))        # answer, and comparison
        self.say = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(.2), nn.Linear(d, len(LEAVES)))
        for name in ('mean', 'std'):
            value = torch.tensor(self.trunk.pretrained_cfg[name]).view(1, 3, 1, 1)
            self.register_buffer(name, value, persistent=False)

    def parts(self, image):
        """What each patch says, how much it counts for the answer and for the comparison, and the photo in one row."""
        last, taps = self.trunk.forward_intermediates((image - self.mean) / self.std, indices=self.taps,
                                                      output_fmt='NLC', norm=False)
        t = last[:, self.trunk.num_prefix_tokens:]
        for norm, mix, early in zip(self.norms, self.mix, taps):
            t = t + mix(norm(early))
        t = self.norm(t)
        where = self.look(t).softmax(1)
        second = (where[..., 1:] * t).sum(1, keepdim=True)
        return self.say(torch.cat([t, t - second], -1)), where, t.mean(1)

    def forward(self, image):
        """Photos as numbers from 0 to 1 in; one score per condition out."""
        say, where, _ = self.parts(image)
        return (where[..., :1] * say).sum(1)


def tree_loss(logits, allowed):
    """Cross-entropy when a label may allow several conditions, such as "benign" with no name."""
    p = F.log_softmax(logits.float(), -1).masked_fill(~allowed, -1e4)
    return -torch.logsumexp(p, -1).mean()


def groups(model, factor=.75, head=10.):
    """Later layers learn faster than earlier ones; the readout learns fastest."""
    n, out = len(model.trunk.blocks), {}
    for name, p in model.named_parameters():
        if not name.startswith('trunk'):
            k = head
        elif '.blocks.' in name:
            k = factor ** (n - 1 - int(name.split('.blocks.')[1].split('.')[0]))
        elif 'patch_embed' in name or 'norm_pre' in name or 'pos' in name:
            k = factor ** n
        else:
            k = 1.
        out.setdefault((k, p.ndim > 1), []).append(p)
    return [{'params': v, 'scale': k, 'weight_decay': .05 if wide else 0.} for (k, wide), v in out.items()]
