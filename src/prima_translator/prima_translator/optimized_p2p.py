from pulse2percept.models import Model, ScoreboardSpatial
import torch 
import numpy as np
import torch.nn.functional as F


class TorchScoreboardSpatial(ScoreboardSpatial):
    """
    PyTorch reimplementation of the Scoreboard Model.
    Replaces 'fast_scoreboard' Cython logic with differentiable PyTorch operations.
    """

    def _predict_spatial(self, earray, stim):
        # Standard setup (same as your AxonMap implementation)
        dtype = torch.float32
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not torch.is_tensor(stim):
            raise TypeError("stim must be a torch.Tensor")

        if stim.device != device or stim.dtype != dtype:
            stim = stim.to(dtype=dtype, device=device)

        if stim.dim() != 2:
            raise ValueError("stim must have shape (n_el, n_time)") 

        # -------------------------
        # 1) Grid positions (constants, frozen)
        # -------------------------
        # Unlike 'fast_scoreboard' where grid is passed in, 
        # in the class structure we get it from 'self.grid'
        # We flatten them to 1D arrays to match the logic of 'n_space'
        xgrid_np = self.grid.x.ravel()
        ygrid_np = self.grid.y.ravel()

        xgrid = torch.tensor(xgrid_np, dtype=dtype, device=device, requires_grad=False)
        ygrid = torch.tensor(ygrid_np, dtype=dtype, device=device, requires_grad=False)

        # -------------------------
        # 2) Electrode positions (constants, frozen)
        # -------------------------
        # Approx: 280 microns = 1 degree visual angle
        microns_per_degree = 280.0 
        xel_np = np.array([e.x for e in earray.electrode_objects], dtype=np.float32) / microns_per_degree
        yel_np = np.array([e.y for e in earray.electrode_objects], dtype=np.float32) / microns_per_degree

        xel = torch.tensor(xel_np, dtype=dtype, device=device, requires_grad=False)
        yel = torch.tensor(yel_np, dtype=dtype, device=device, requires_grad=False)

        # -------------------------
        # 3) Calculate Gaussian Weights (The Core Logic)
        # -------------------------
        # We use broadcasting to calculate the distance from every pixel to every electrode at once.
        # xgrid shape: (N_space, 1)
        # xel shape:   (1, N_el)
        # Result shape: (N_space, N_el)
        dx = xgrid.unsqueeze(1) - xel.unsqueeze(0)
        dy = ygrid.unsqueeze(1) - yel.unsqueeze(0)
        dist2 = dx**2 + dy**2

        # Get rho (spread parameter)
        rho_val = float(self.rho) / microns_per_degree
        denom = 2.0 * (rho_val ** 2)

        # Create the weight matrix (This replaces the Gaussian calculation in the loop)
        # Shape: (N_space, N_el)
        weights = torch.exp(-dist2 / denom)

        # -------------------------
        # 4) Compute Percept (Matrix Multiplication)
        # -------------------------
        # This replaces the nested loops: "px_bright = px_bright + amp * gauss"
        # weights: (N_space, N_el)
        # stim:    (N_el, N_time)
        # percept: (N_space, N_time)
        percept = torch.matmul(weights, stim)

        # -------------------------
        # 5) Thresholding
        # -------------------------
        thresh_val = float(self.thresh_percept)
        percept = percept * (percept.abs() >= thresh_val).to(dtype)

        return percept


class TorchScoreboardModel(Model):
    """
    Wrapper class to make it compatible with your Simulator setup
    """
    def __init__(self, **params):
        super(TorchScoreboardModel, self).__init__(
            spatial=TorchScoreboardSpatial(),
            temporal=None,
            **params
        )


def image_to_prima_percept(image, implant, device=None):
    """
    Convert a 2D grayscale torch image to a PRIMA percept, without assigning
    implant.stim or creating a pulse2percept Stimulus object explicitly.

    Parameters
    ----------
    image : torch.Tensor
        Shape (H, W), float32.
    implant : pulse2percept.implants.PRIMA
    model : pulse2percept.models.AxonMapModel
    device : str or torch.device, optional

    Returns
    -------
    torch.Tensor
        Percept of shape (841, 1).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if image.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {tuple(image.shape)}")

    image = image.to(device).float()
    if image.max() > 1.0:
        image = image / 255.0
    image = image.clamp(0.0, 1.0)

    # Step 1: flatten to 16384 x 1 if needed
    flat_image = image.reshape(-1, 1)  # shape (128*128, 1)

    # Step 2: map image to the PRIMA electrode centers
    x = torch.tensor([e.x for e in implant.electrode_objects],
                     dtype=torch.float32,
                     device=device)
    y = torch.tensor([e.y for e in implant.electrode_objects],
                     dtype=torch.float32,
                     device=device)

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    if x_max == x_min or y_max == y_min:
        raise ValueError("Implant electrode coordinates are degenerate")

    norm_x = (x - x_min) / (x_max - x_min) * 2.0 - 1.0
    norm_y = (y - y_min) / (y_max - y_min) * 2.0 - 1.0

    grid = torch.stack((norm_x, norm_y), dim=1).view(1, len(x), 1, 2)
    image_4d = image.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    sampled = F.grid_sample(
        image_4d,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True
    )
    sampled= sampled.view(*sampled.shape[-2:])

    return sampled