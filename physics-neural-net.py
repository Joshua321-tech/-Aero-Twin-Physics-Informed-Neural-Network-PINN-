import torch
import torch.nn as nn

class NavierStokesPINN(nn.Module):
    """Maps (t, x, y) -> (u, v, p)."""
    def __init__(self, layers=(3, 128, 128, 128, 128, 3)):
        super().__init__()
        mods = []
        for din, dout in zip(layers[:-2], layers[1:-1]):
            mods += [nn.Linear(din, dout), nn.Tanh()]
        mods.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*mods)

    def forward(self, pts):
        return self.net(pts)

def grad(y, x):  # keeps graph for higher-order derivatives
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]

def navier_stokes_residual(model, pts, rho=1.0, nu=0.01):
    pred = model(pts)
    u, v, p = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]

    u_g, v_g, p_g = grad(u, pts), grad(v, pts), grad(p, pts)
    du_dt, du_dx, du_dy = u_g[:, 0:1], u_g[:, 1:2], u_g[:, 2:3]
    dv_dt, dv_dx, dv_dy = v_g[:, 0:1], v_g[:, 1:2], v_g[:, 2:3]
    dp_dx, dp_dy = p_g[:, 1:2], p_g[:, 2:3]

    d2u_dx2 = grad(u_g[:, 1:2], pts)[:, 1:2]   # Laplacian terms
    d2u_dy2 = grad(u_g[:, 2:3], pts)[:, 2:3]
    d2v_dx2 = grad(v_g[:, 1:2], pts)[:, 1:2]
    d2v_dy2 = grad(v_g[:, 2:3], pts)[:, 2:3]

    f_cont = du_dx + dv_dy
    f_mx = du_dt + u*du_dx + v*du_dy + dp_dx/rho - nu*(d2u_dx2 + d2u_dy2)
    f_my = dv_dt + u*dv_dx + v*dv_dy + dp_dy/rho - nu*(d2v_dx2 + d2v_dy2)
    return f_cont, f_mx, f_my

def physics_loss(model, pts, rho=1.0, nu=0.01):
    f_c, f_mx, f_my = navier_stokes_residual(model, pts, rho, nu)
    return f_c.pow(2).mean() + f_mx.pow(2).mean() + f_my.pow(2).mean()

# training step
model = NavierStokesPINN()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
pts = torch.rand(512, 3, requires_grad=True)   # (t, x, y) collocation points
loss = physics_loss(model, pts, rho=1.0, nu=0.01)
opt.zero_grad(); loss.backward(); opt.step()