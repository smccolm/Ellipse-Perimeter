# Ellipse Perimeter Engine

Alpha 2: Omega-first view.

This local Gradio app treats Omega as the primary object:

```text
Omega(lambda) = (1 + lambda) * integral_0^1 sqrt(1 - kappa(lambda)*t) / sqrt(t*(1-t)) dt
```

with:

```text
lambda = |a-b|/(a+b)
kappa(lambda) = 4*lambda/(1+lambda)^2
P(a,b) = (a+b)*Omega(lambda)
Omega(0) = pi
Omega(1) = 4
```

The app also evaluates the equivalent series:

```text
Omega_N(lambda) = (1 + lambda)*pi*sum_{n=0}^{N-1} c_n*kappa(lambda)^n
P_N(a,b) = (a+b)*Omega_N(lambda)
```

where:

```text
c_n = (((2n)! / ((2^n*n!)^2))^2) * 1/(1 - 2n)
```

## Install

Open Anaconda Prompt:

```cmd
cd /d "E:\Ellipse Perimeter Engine"
conda activate ellipse-perimeter-engine
python -m pip install -r requirements.txt
```

## Launch

```cmd
cd /d "E:\Ellipse Perimeter Engine"
launch.cmd
```

The app runs locally at:

```text
http://127.0.0.1:7860
```

No public Gradio share link is created.

## Alpha 2 additions

- New **Omega Lab** tab
- Live Omega curve over `lambda`
- Toggle to view `Omega - pi`
- Original Omega integrand plot
- Dynamic LaTeX now centers `Omega(lambda)`
- CSV table includes `omega_partial`
- NumPy 2.4 fix: `np.trapezoid` is used instead of removed `np.trapz`
