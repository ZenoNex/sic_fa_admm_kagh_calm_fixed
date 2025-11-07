# sic_fa_admm_kagh_calm_fixed.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse.linalg import cg
from collections import deque
import matplotlib.pyplot as plt

# =============================================
# 1. KAN Layer (Fixed)
# =============================================
class KANLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = 2.0 / grid_size
        grid = torch.linspace(-1, 1, grid_size + 1)
        self.register_buffer('grid', grid)

        self.coeff = nn.Parameter(0.1 * torch.randn(out_features, in_features, grid_size + spline_order))

    def b_splines(self, x):
        P = self.spline_order
        x = x.unsqueeze(-1)
        grid = self.grid
        basis = ((x >= grid[:-P]) & (x < grid[P:])).float()
        for k in range(1, P + 1):
            left = (x - grid[:-P-k]) / (grid[P+k-1:-1] - grid[:-P-k] + 1e-8)
            right = (grid[P+k:-1] - x) / (grid[P+k:-1] - grid[1:-P-k+1] + 1e-8)
            basis = left * basis[..., :-1] + right * basis[..., 1:]
        return basis

    def forward(self, x):
        batch = x.shape[0]
        x = x.unsqueeze(1).expand(-1, self.out_features, -1)
        basis = self.b_splines(x.reshape(-1, self.in_features))
        basis = basis.view(batch, self.out_features, self.in_features, -1)
        y = (basis * self.coeff.unsqueeze(0)).sum(-1).sum(-1)
        return y

# =============================================
# 2. Huxley Reaction-Diffusion
# =============================================
class HuxleyRD(nn.Module):
    def __init__(self, dim, tau=0.05):
        super().__init__()
        self.tau = tau

    def forward(self, x):
        u = x
        v = torch.zeros_like(u)
        du = u * (1 - u**2) - v
        dv = 0.1 * (u - v)
        return u + self.tau * du

# =============================================
# 3. KAGH-Block
# =============================================
class KAGHBlock(nn.Module):
    def __init__(self, n_in, n_out, alpha=0.7, width=64, depth=3):
        super().__init__()
        self.kan_layers = nn.ModuleList([
            KANLayer(n_in if i == 0 else width, n_out if i == depth - 1 else width)
            for i in range(depth)
        ])
        self.rd = HuxleyRD(n_out)
        self.alpha = alpha
        self.temp = nn.Parameter(torch.tensor(1.0))

    def forward(self, c, M_diag, return_latent=False):
        device = c.device
        M_diag = M_diag.to(device)
        c_frac = (M_diag ** (-self.alpha)) * c
        x = c_frac
        for layer in self.kan_layers:
            x = torch.tanh(layer(x))
        x = self.rd(x)
        x = F.softplus(x)  # Gödel positivity
        if self.training:
            x = x + torch.sqrt(self.temp.clamp(min=0.01)) * torch.randn_like(x)
        return (x, c_frac) if return_latent else x

# =============================================
# 4. CALM (Per Case!)
# =============================================
class CALM(nn.Module):
    def __init__(self, dim, memory=8):
        super().__init__()
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.proj = nn.Linear(dim, dim)  # Only last hidden → predict next
        self.memory = memory

    def forward(self, history):
        # history: (1, memory, dim)
        _, h = self.gru(history)
        return self.proj(h[-1])  # (1, dim)

# =============================================
# 5. Fractional Apply (Diagonal)
# =============================================
def frac_apply(v, M_diag, alpha):
    return (M_diag ** alpha) * v

def frac_apply_inv(v, M_diag, alpha):
    return frac_apply(v, M_diag, -alpha)

# =============================================
# 6. Soft Threshold
# =============================================
def soft_threshold(x, tau):
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)

# =============================================
# 7. CG Solver
# =============================================
def cg_solve(A_func, b, x0=None, tol=1e-6, maxiter=200):
    if x0 is None:
        x0 = np.zeros_like(b)
    x, info = cg(A_func, b, x0=x0, tol=tol, maxiter=maxiter)
    if info > 0:
        print(f"CG warning: {info} iterations")
    return x

# =============================================
# 8. MAIN SOLVER (FIXED)
# =============================================
def sic_fa_admm_kagh_calm(cases, rho_init=1.0, maxit=300, train_mode=True, device='cpu'):
    K = len(cases)
    n_list = [case['n'] for case in cases]
    m_list = [case['m'] for case in cases]

    # Variables
    c = [np.zeros(n) for n in n_list]
    p = [np.zeros(n) for n in n_list]
    y = [np.zeros(m) for m in m_list]
    z = [np.zeros(n) for n in n_list]
    u_y = [np.zeros(m) for m in m_list]
    u_p = [np.zeros(n) for n in n_list]
    u_z = [np.zeros(n) for n in n_list]

    # KAGH nets (per case)
    kagh_nets = [
        KAGHBlock(n_list[k], m_list[k], alpha=cases[k]['alpha']).to(device)
        for k in range(K)
    ]

    # CALM nets (one per case)
    calm_nets = [
      CALM(dim=n_list[k], memory=8, latent_dim=64).to(device)  # fixed latent dim
      for k in range(K)
    ]
    # History for CALM
    histories = [deque(maxlen=8) for _ in range(K)]

    # Optimizer
    if train_mode:
        params = [p for net in kagh_nets + calm_nets for p in net.parameters()]
        optim = torch.optim.Adam(params, lr=1e-3)

    residuals = []
    rho = rho_init

    for it in range(maxit):
        # === 1. CALM Prediction (per case) ===
        calm_preds = []
        for k in range(K):
          hist = list(histories[k])
          if not hist:
            hist = [c[k]]
          hist_padded = []
          for h in hist[-8:]:
            pad_len = n_list[k] - len(h)
            if pad_len > 0:
              h = np.pad(h, (0, pad_len), 'constant')
            hist_padded.append(h[:n_list[k]])
    
    # Pad to memory
    while len(hist_padded) < 8:
        hist_padded.insert(0, hist_padded[0] if hist_padded else np.zeros(n_list[k]))
    
    hist_tensor = torch.tensor(np.stack(hist_padded), dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = calm_nets[k](hist_tensor).cpu().numpy().flatten()
    calm_preds.append(pred)
        # === 2. ADMM Updates ===
        for k in range(K):
            case = cases[k]
            net = kagh_nets[k]
            calm_net = calm_nets[k]
            B, T, W, M_diag, lam = case['B'], case['T'], case['W'], case['M_diag'], case['lam']
            S = case.get('S', np.eye(n_list[k]))

            # Convert to torch
            c_t = torch.tensor(c[k], device=device, dtype=torch.float32)
            p_t = torch.tensor(p[k], device=device, dtype=torch.float32)

            # ---- y-update: use KAGH surrogate + proximal ----
            def y_closure(y_vec):
                y_t = torch.tensor(y_vec, device=device)
                pred, _ = net(c_t, torch.tensor(M_diag, device=device))
                diff = W @ (pred.detach().cpu().numpy() - T)
                data_loss = 0.5 * np.sum(diff ** 2)
                prox_loss = 0.5 * rho * np.sum((y_vec - (B @ p[k] - u_y[k])) ** 2)
                return data_loss + prox_loss

            rhs_y = B.T @ (W.T @ (W @ T)) + rho * (B @ p[k] - u_y[k])
            def mat_y(w):
                return B.T @ (W.T @ (W @ (B @ w))) + rho * w
            y[k] = cg_solve(mat_y, rhs_y, x0=calm_preds[k])

            # ---- p-update ----
            rhs_p = B.T @ (y[k] + u_y[k]) + rho * (frac_apply_inv(c[k], M_diag, case['alpha']) - u_p[k])
            def mat_p(w):
                return B.T @ (B @ w) + rho * w
            p[k] = cg_solve(mat_p, rhs_p, x0=calm_preds[k])

            # ---- c-update ----
            Ainv_pu = frac_apply_inv(p[k] + u_p[k], M_diag, case['alpha'])
            Szv = S.T @ (z[k] + u_z[k]) if S.shape[0] != S.shape[1] else (z[k] + u_z[k])
            rhs_c = rho * (Ainv_pu + Szv)
            def mat_c(w):
                return w + frac_apply(w, M_diag, -2 * case['alpha'])
            c[k] = cg_solve(mat_c, rhs_c, x0=c[k])

            # ---- z-update ----
            Sc = S @ c[k]
            z[k] = soft_threshold(Sc - u_z[k], lam / rho)

            # ---- duals ----
            u_y[k] += y[k] - B @ p[k]
            u_p[k] += p[k] - frac_apply_inv(c[k], M_diag, case['alpha'])
            u_z[k] += z[k] - Sc

            # ---- update history ----
            histories[k].append(c[k].copy())

        # === Residual ===
        r = sum(np.linalg.norm(y[k] - cases[k]['B'] @ p[k]) for k in range(K))
        residuals.append(r)
        if r < 1e-4:
            print(f"Converged at iteration {it}")
            break

        # === Training Step ===
        if train_mode and it % 10 == 0:
            optim.zero_grad()
            loss_total = 0.0
            for k in range(K):
                net = kagh_nets[k]
                c_t = torch.tensor(c[k], device=device)
                pred, _ = net(c_t, torch.tensor(cases[k]['M_diag'], device=device))
                loss_total += F.mse_loss(pred, torch.tensor(cases[k]['T'], device=device))
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()

        # === Adaptive rho ===
        rho = rho_init * (1.0 + 0.1 * (it // 50))

        if it % 50 == 0:
            print(f"Iter {it} | Residual: {r:.2e} | ρ: {rho:.2f}")

    return c, kagh_nets, calm_nets, residuals

# =============================================
# 9. Data Generation
# =============================================
def generate_cases(K=3, n=64, m=128, seed=42):
    np.random.seed(seed)
    cases = []
    for k in range(K):
        freq = np.arange(n)
        M_diag = (1.0 + freq) ** (1.5 + 0.3 * k)
        alpha = 0.5 + 0.3 * np.random.rand()
        x = np.linspace(-1, 1, m)
        B = np.vander(x, N=n, increasing=True)

        c_true = np.zeros(n)
        supp = np.random.choice(n, 5, replace=False)
        c_true[supp] = np.random.randn(5) * 2

        signal = B @ frac_apply_inv(c_true, M_diag, alpha)
        T = signal + 1e-3 * np.random.randn(m)

        cases.append({
            'B': B, 'M_diag': M_diag, 'alpha': alpha, 'T': T,
            'W': np.eye(m), 'lam': 5e-3, 'S': np.eye(n),
            'n': n, 'm': m, 'c_true': c_true
        })
    return cases

# =============================================
# 10. RUN
# =============================================
if __name__ == "__main__":
    print("Generating 3 synthetic cases...")
    cases = generate_cases(K=3, n=64, m=128)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    c_rec, kagh_nets, calm_nets, res = sic_fa_admm_kagh_calm(
        cases, rho_init=2.0, maxit=300, train_mode=True, device=device
    )

    # Plot
    plt.figure(figsize=(15, 8))
    for k in range(3):
        plt.subplot(3, 1, k+1)
        plt.plot(cases[k]['c_true'], 'k-', label='True', linewidth=2)
        plt.plot(c_rec[k], 'r--', label='Recovered', linewidth=2)
        plt.title(f"Case {k+1}: α={cases[k]['alpha']:.2f}")
        plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(); plt.semilogy(res); plt.title("Residual"); plt.grid(True); plt.show()
    print("Done!")
