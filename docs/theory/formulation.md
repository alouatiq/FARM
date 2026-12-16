# Mathematical formulation

**Notation.** A window $x \in \mathbb{R}^{C \times L}$ holds $L$ past steps of $C$ channels; the target is the
next $H$ steps $y \in \mathbb{R}^{C \times H}$. Channels are processed with shared weights unless the optional
channel attention is switched on.

## 1. Normalisation

Each window is centred and scaled by its own statistics, $\tilde x = (x - \mu)/s$, and the forecast is mapped
back with the same $\mu$ and $s$. An optional floor on $s$ (`min_scale`) keeps nearly constant windows stable.

## 2. Band split

Let $X = \mathrm{rFFT}(\tilde x)$ have $F = \lfloor L/2 \rfloor + 1$ bins. Dyadic edges
$0 = e_0 < e_1 < \dots < e_K = F$ (each band twice as wide as the one below it) define masks $M_k$, and

$$b_k = \mathrm{irFFT}(M_k \odot X), \qquad \sum_{k=1}^{K} b_k = \tilde x .$$

The masks do not overlap, so the bands are orthogonal and the split loses nothing.

## 3. Recursive band networks

Band $k$ is embedded, $h^{(0)}_k = E_k b_k$, and one residual block $g_k$ is applied repeatedly with the same
weights, $h^{(d)}_k = h^{(d-1)}_k + g_k(h^{(d-1)}_k)$ for $d = 1,\dots,D$. A head reads a forecast
$\hat y^{(d)}_k$ at every depth.

## 4. Depth gate (optional)

A gate gives probabilities $\pi_k \in \Delta^{D}$ per window and band; the band forecast is
$\hat y_k = \sum_d \pi_{k,d}\, \hat y^{(d)}_k$, and $\mathbb{E}[d] = \sum_d d\, \pi_{k,d}$ is reported as the
window's difficulty. A small penalty on $\mathbb{E}[d]$ favours shallow computation. Without the gate the last
depth is used.

## 5. Band weights (optional)

Each band has a learned spectral template $t_k$ inside its mask. The similarity $\rho_k$ between the window's
spectrum in band $k$ and $t_k$ gives a weight $w_k = \sigma(a_k \rho_k + c_k) \in (0, 1)$.

## 6. Output

$$\hat y = S \tilde x + \sum_{k=1}^{K} w_k \hat y_k ,$$

with a linear map $S \in \mathbb{R}^{H \times L}$, then de-normalised. With channel attention switched on, the
channel states of one band exchange information through one multi-head attention step before the recursion.

## 7. Training

Huber loss on the normalised target (optionally plus a loss on the forecast spectrum), Adam, early stopping on
validation loss, gradient clipping at 1.

## 8. Interval

The 95 % interval is $\hat y_h \pm 1.96\,\sigma_h$, where $\sigma_h$ is the standard deviation of held-out errors
at step $h$ (in units of the window's scale), so it widens with the horizon as the data dictate.

## 9. Cost

The FFT costs $O(L \log L)$ per channel; each band network costs $O(D\,d_{\text{model}}^2)$, independent of
$L$ after the embedding. Weight tying keeps the parameter count of $D$ steps equal to that of one.
