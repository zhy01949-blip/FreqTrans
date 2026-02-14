import torch
import numpy as np
from typing import Union


class ProtectedFreqTrans:
    def __init__(
        self,
        model_path: str = "freqtrans_protected.pt",
        device: str = None,
        use_fp16: bool = False,
    ):
        """
        Args:
            model_path: TorchScript model file
            device: "cuda" / "cpu"
            use_fp16: enable half precision inference
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and self.device == "cuda"

        try:
            self.model = torch.jit.load(model_path, map_location=self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

        self.model.eval()

        if self.use_fp16:
            self.model.half()

    def _preprocess(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Accept:
            - numpy array (H,W) or (B,1,H,W)
            - torch tensor
        Return:
            torch tensor (B,1,256,256)
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be numpy array or torch tensor")

        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        elif x.dim() == 3:
            x = x.unsqueeze(1)  # assume (B,H,W) → (B,1,H,W)

        if x.shape[1] != 1:
            raise ValueError("Expected single-channel input (C=1)")

        if x.shape[-1] != 256 or x.shape[-2] != 256:
            raise ValueError("Input must be 256x256")

        x = x.float().to(self.device)

        if self.use_fp16:
            x = x.half()

        return x

    @torch.no_grad()
    def predict(self, x: Union[np.ndarray, torch.Tensor], return_prob: bool = True):
        """
        Args:
            x: input image(s)
            return_prob: return softmax probabilities

        Returns:
            logits or probabilities
        """
        x = self._preprocess(x)
        logits = self.model(x)

        if return_prob:
            probs = torch.softmax(logits, dim=1)
            return probs.cpu()

        return logits.cpu()


if __name__ == "__main__":
    model = ProtectedFreqTrans("freqtrans_protected.pt")

    # dummy test
    x = torch.randn(1, 1, 256, 256)
    y = model.predict(x)
    print("Output:", y)

