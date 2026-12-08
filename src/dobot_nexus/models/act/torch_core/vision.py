"""Vision operators imported when constructing an ACT backbone."""

from torchvision.ops import FrozenBatchNorm2d


class ActFrozenBatchNorm2d(FrozenBatchNorm2d):
    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)
