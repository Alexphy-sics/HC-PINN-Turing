"""
revision_recompute_delta.py — spectral convention and target-band recomputation

1. Under Neumann boundaries the eigenfunctions are cos(n*pi*x/L), so the discrete
   admissible modes are k_n = n*pi/L (n*pi for L=1).
2. The adjacent-mode spacing is pi, so the half-spacing delta should be pi/2 (the
   current config.py mistakenly uses delta = pi = 3.14).
3. Recompute the target band from the actual mode spacing and re-report the detection
   and false-alarm rates.

Pure numpy, runs offline, no PyTorch.
Run: python3 analysis/revision_recompute_delta.py
"""
import numpy as np

# ---------- physical parameters ----------
a, b, d_u, d_v = 0.1, 0.9, 1.0, 40.0
L = 1.0

# ---------- dispersion relation ----------
def dispersion(gamma, k):
    u_s = a + b
    f_u = -1 + 2*b/u_s; f_v = u_s**2; g_u = -2*b/u_s; g_v = -u_s**2
    trJ = f_u + g_v; detJ = f_u*g_v - f_v*g_u
    k2 = k**2
    tau = gamma*trJ - (d_u+d_v)*k2
    Delta = d_u*d_v*k2**2 - gamma*(d_u*g_v + d_v*f_u)*k2 + gamma**2*detJ
    disc = tau**2 - 4*Delta
    lam1 = np.where(disc >= 0, (tau + np.sqrt(np.maximum(disc, 0)))/2, tau/2)
    lam2 = np.where(disc >= 0, (tau - np.sqrt(np.maximum(disc, 0)))/2, tau/2)
    return np.maximum(lam1, lam2)

def continuous_kstar(gamma):
    k = np.linspace(0, 40, 200001)
    lam = dispersion(gamma, k)
    return k[np.argmax(lam)]

# ---------- 1. discrete admissible modes (Neumann, L=1) ----------
print("=" * 70)
print("1. discrete admissible modes (Neumann boundary, k_n = n*pi, L=1)")
print("=" * 70)
N_MAX = 12
k_modes = np.arange(1, N_MAX + 1) * np.pi
for gamma, name in [(220.0, "γ=220 (low)"), (900.0, "γ=900 (mid)")]:
    kstar = continuous_kstar(gamma)
    lam = dispersion(gamma, k_modes)
    pos = lam > 1e-10
    print(f"\n{name}: continuous k* = {kstar:.4f}")
    print(f"  admissible-mode Re(lambda) near the unstable-band edges:")
    for n, kn, ln in zip(range(1, N_MAX+1), k_modes, lam):
        flag = "  <== closest to k*" if abs(kn - kstar) == min(abs(k_modes - kstar)) else ""
        print(f"    n={n:2d}  k={kn:8.4f}  Re(λ)={ln:+9.2f}{flag}")

# ---------- 2. delta definition and target band ----------
print("\n" + "=" * 70)
print("2. delta definition: full spacing vs half spacing")
print("=" * 70)
# gamma=900: nearest discrete mode to k* is 4*pi = 12.566
# gamma=220: nearest discrete mode to k* is 2*pi = 6.283
for name, kstar_cont, target_mode in [("γ=900 (mid)", 12.616, 4*np.pi),
                                       ("γ=220 (low)", 6.238, 2*np.pi)]:
    spacing = np.pi            # Neumann adjacent-mode spacing
    delta_old = spacing        # the old (incorrect) full-spacing value
    delta_new = spacing / 2    # the correct half-spacing value
    print(f"\n{name}: continuous k*={kstar_cont:.4f}, target discrete mode k={target_mode:.4f}")
    print(f"  adjacent-mode spacing = pi = {spacing:.4f}")
    print(f"  old delta (full spacing) = {delta_old:.4f}  -> band = [{target_mode-delta_old:.4f}, {target_mode+delta_old:.4f}]")
    print(f"  new delta (half spacing) = {delta_new:.4f}  -> band = [{target_mode-delta_new:.4f}, {target_mode+delta_new:.4f}]")
    # whether adjacent modes fall inside the band
    for adj in [target_mode - spacing, target_mode + spacing]:
        in_old = (target_mode-delta_old) <= adj <= (target_mode+delta_old)
        in_new = (target_mode-delta_new) <= adj <= (target_mode+delta_new)
        print(f"    adjacent mode k={adj:.4f} ({adj/np.pi:.1f}*pi): in old band={in_old}, in new band={in_new}")

# ---------- 3. recompute detection / false-alarm rates ----------
print("\n" + "=" * 70)
print("3. detection / false-alarm rate recomputation (old vs new delta)")
print("=" * 70)
d = np.load("results/multi_seed/multi_seed_results.npz", allow_pickle=True)
r = d["results"].item()

delta_old = np.pi
delta_new = np.pi / 2

def in_band(kdom, target, delta):
    return (target - delta) <= kdom <= (target + delta)

# mid_k (gamma=900): monitor should detect collapse (k_dom outside band = "detected")
# low_k (gamma=220): monitor should not false-alarm (k_dom inside band = "no false alarm")
mid_target = 4 * np.pi      # 12.566
low_target = 2 * np.pi      # 6.283

print(f"\n[mid_k gamma=900, target k=4*pi={mid_target:.4f}] monitor should alarm on collapse")
mid_models = ["PINN_900", "HCPINN_900", "FFPINN_s5"]  # mid-k collapse runs (15 of the 29 detected)
det_old, det_new = 0, 0
det_total = 0
for m in mid_models:
    for kd in r[m]["k_doms"]:
        det_total += 1
        o = in_band(kd, mid_target, delta_old)
        n = in_band(kd, mid_target, delta_new)
        # collapse = outside band; correct alarm = out of band
        if not o: det_old += 1
        if not n: det_new += 1
print(f"  old delta: detected {det_old}/{det_total}; new delta: detected {det_new}/{det_total}")

print(f"\n[low_k gamma=220, target k=2*pi={low_target:.4f}] monitor should not false-alarm")
low_models = ["PINN_220", "HCPINN_220"]
fa_old, fa_new = 0, 0
fa_total = 0
for m in low_models:
    for kd in r[m]["k_doms"]:
        fa_total += 1
        o = in_band(kd, low_target, delta_old)
        n = in_band(kd, low_target, delta_new)
        # false alarm = converged correctly but alarmed (out of band)
        if not o: fa_old += 1
        if not n: fa_new += 1
print(f"  old delta: false alarms {fa_old}/{fa_total}; new delta: false alarms {fa_new}/{fa_total}")

# Extra: FFPINN_s12.5 and s25 are capability demonstrations; list each seed's out-of-band verdict under old/new delta
print(f"\n[FFPINN capability demonstration (per-seed out-of-band verdict)] target k=4*pi")
for m in ["FFPINN_s12.5", "FFPINN_s25"]:
    row = []
    for kd in r[m]["k_doms"]:
        o = in_band(kd, mid_target, delta_old)
        n = in_band(kd, mid_target, delta_new)
        row.append(f"{kd:.4f}({kd/np.pi:.1f}*pi) old{'in' if o else 'out'} new{'in' if n else 'out'}")
    print(f"  {m}: " + " | ".join(row))

# ---------- 4. k values at gamma=500 ----------
print("\n" + "=" * 70)
print("4. gamma-sweep data (k ~= 9.42/9.44)")
print("=" * 70)
gs = np.load("results/gamma_sweep/gamma_sweep.npz", allow_pickle=True)
print(f"  gamma_list = {gs['gamma_list']}")
print(f"  fdm_k      = {gs['fdm_k']}")
print(f"  pinn_k     = {gs['pinn_k']}")
print(f"  theory_k   = {gs['theory_k']}")
# continuous k* and nearest discrete mode at gamma=500
kstar500 = continuous_kstar(500.0)
print(f"\n  gamma=500 continuous k* = {kstar500:.4f}; nearest discrete mode = {round(kstar500/np.pi)*np.pi:.4f} ({round(kstar500/np.pi)}*pi)")
print(f"  9.42 = 3*pi = {3*np.pi:.4f}, 9.44 is approximately 3*pi")
