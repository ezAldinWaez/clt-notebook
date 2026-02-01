import marimo

__generated_with = "0.19.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import altair as alt
    from scipy import stats
    return alt, mo, np, pd, stats


@app.cell
def _(mo):
    mo.md(r"""
    # Central Limit Theorem (CLT) Playground
    
    ## 0. Theoretical Introduction
    
    The **Central Limit Theorem (CLT)** implies that even if a population distribution is not normal (e.g., Uniform, Exponential, Beta), the distribution of the **Sample Means** will approximate a **Normal Distribution** as the sample size ($n$) becomes large.

    ### Notation
    - $X$: The random variable representing the **Population**.
    - $\mu$: The true **Population Mean** ($E[X]$).
    - $\sigma$: The true **Population Standard Deviation** ($\sqrt{Var(X)}$).
    - $n$: The **Sample Size** (number of observations in one sample).
    - $N$: The **Number of Simulations** (how many such samples we draw).
    - $\bar{X}$: The **Sample Mean** random variable.

    ### The Formal Statement
    If $X_1, X_2, ..., X_n$ are independent and identically distributed (i.i.d.) random variables with mean $\mu$ and finite variance $\sigma^2$, then as $n \to \infty$:

    $$
    \bar{X} \sim \mathcal{N}\left(\mu, \frac{\sigma}{\sqrt{n}}\right)
    $$

    This means the distribution of sample means is centered at $\mu$, but its "spread" (**Standard Error**) decreases as $\frac{\sigma}{\sqrt{n}}$.
    
    ---
    
    Use the controls below to experiment with different parent distributions ($X$) and sample sizes ($n$).
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Configure Population & Sampling
    """)
    return


@app.cell
def _(mo):
    dist_selector = mo.ui.dropdown(
        options={
            "Uniform": "Uniform",
            "Normal": "Normal",
            "Exponential": "Exponential",
            "Poisson (Discrete)": "Poisson",
            "Beta (Bimodal/Skewed)": "Beta",
            "Gamma": "Gamma",
            "Chi-Squared": "Chi-Squared",
            "Log-Normal": "Log-Normal",
            "Binomial (Discrete)": "Binomial",
        },
        value="Uniform",
        label="Parent Distribution",
    )
    return (dist_selector,)


@app.cell
def _(dist_selector, mo):
    # Dynamic parameters based on distribution choice
    if dist_selector.value == "Uniform":
        params = mo.ui.array(
            [
                mo.ui.slider(0, 10, value=0, label="Min (a)"),
                mo.ui.slider(10, 20, value=10, label="Max (b)"),
            ],
            label="Parameters",
        )
    elif dist_selector.value == "Normal":
        params = mo.ui.array(
            [
                mo.ui.slider(-10.0, 10.0, step=0.5, value=0.0, label="Mean (μ)"),
                mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="Std Dev (σ)"),
            ],
            label="Parameters",
        )
    elif dist_selector.value == "Exponential":
        params = mo.ui.array(
            [mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="Rate (λ)")],
            label="Parameters",
        )
    elif dist_selector.value == "Poisson":
        params = mo.ui.array(
            [mo.ui.slider(1, 20, step=1, value=4, label="Lambda (λ)")],
            label="Parameters",
        )
    elif dist_selector.value == "Beta":
        params = mo.ui.array(
            [
                mo.ui.slider(0.1, 5.0, step=0.1, value=0.5, label="Alpha (α)"),
                mo.ui.slider(0.1, 5.0, step=0.1, value=0.5, label="Beta (β)"),
            ],
            label="Parameters",
        )
    elif dist_selector.value == "Gamma":
        params = mo.ui.array(
            [
                mo.ui.slider(0.1, 10.0, step=0.1, value=2.0, label="Shape (k)"),
                mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="Scale (θ)"),
            ],
            label="Parameters",
        )
    elif dist_selector.value == "Chi-Squared":
        params = mo.ui.array(
            [mo.ui.slider(1, 20, step=1, value=3, label="Degrees of Freedom (k)")],
            label="Parameters",
        )
    elif dist_selector.value == "Log-Normal":
        params = mo.ui.array(
            [
                mo.ui.slider(-2.0, 2.0, step=0.1, value=0.0, label="Mu (μ)"),
                mo.ui.slider(0.1, 2.0, step=0.1, value=1.0, label="Sigma (σ)"),
            ],
            label="Parameters",
        )
    elif dist_selector.value == "Binomial":
        params = mo.ui.array(
            [
                mo.ui.slider(1, 50, step=1, value=10, label="Trials (n)"),
                mo.ui.slider(0.0, 1.0, step=0.01, value=0.5, label="Prob (p)"),
            ],
            label="Parameters",
        )
    else:
        params = mo.ui.array([], label="Parameters")
    return (params,)


@app.cell
def _(mo):
    sample_size_slider = mo.ui.slider(
        1, 500, value=30, label="Sample Size ($n$)"
    )

    simulations_slider = mo.ui.slider(
        100, 10000, step=100, value=1000, label="Simulations ($N$)"
    )
    return sample_size_slider, simulations_slider


@app.cell
def _(dist_selector, mo, params, sample_size_slider, simulations_slider):
    mo.vstack(
        [
            mo.hstack([dist_selector, params], justify="center", gap=2),
            mo.hstack([sample_size_slider, simulations_slider], justify="center", gap=2)
        ],
        gap=1
    )
    return


@app.cell
def _(dist_selector, np, params, sample_size_slider, simulations_slider):
    # Logic to generate data
    n = sample_size_slider.value
    N = simulations_slider.value
    dist_type = dist_selector.value
    p_vals = params.value

    population_data = []
    sample_means = []

    # Theoretical Values
    mu_theoretical = 0
    sigma_theoretical = 0

    if dist_type == "Uniform":
        a, b = p_vals
        # Ensure a < b for valid range, though slider setups usually handle bounds, user might cross them if dynamic
        if a >= b: b = a + 1

        # Population info
        population_data = np.random.uniform(a, b, size=10000)
        mu_theoretical = 0.5 * (a + b)
        sigma_theoretical = np.sqrt(((b - a)**2) / 12)

        # Sampling
        samples = np.random.uniform(a, b, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Normal":
        mu, sigma = p_vals
        
        population_data = np.random.normal(mu, sigma, size=10000)
        mu_theoretical = mu
        sigma_theoretical = sigma
        
        samples = np.random.normal(mu, sigma, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Exponential":
        lam = p_vals[0]
        scale = 1/lam

        population_data = np.random.exponential(scale, size=10000)
        mu_theoretical = scale
        sigma_theoretical = scale

        samples = np.random.exponential(scale, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Poisson":
        lam = p_vals[0]

        population_data = np.random.poisson(lam, size=10000)
        mu_theoretical = lam
        sigma_theoretical = np.sqrt(lam)

        samples = np.random.poisson(lam, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Beta":
        alpha, beta = p_vals

        population_data = np.random.beta(alpha, beta, size=10000)
        mu_theoretical = alpha / (alpha + beta)
        var = (alpha * beta) / ((alpha + beta)**2 * (alpha + beta + 1))
        sigma_theoretical = np.sqrt(var)

        samples = np.random.beta(alpha, beta, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Gamma":
        shape, scale = p_vals
        
        population_data = np.random.gamma(shape, scale, size=10000)
        mu_theoretical = shape * scale
        sigma_theoretical = np.sqrt(shape * scale**2)
        
        samples = np.random.gamma(shape, scale, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Chi-Squared":
        df = p_vals[0]
        
        population_data = np.random.chisquare(df, size=10000)
        mu_theoretical = df
        sigma_theoretical = np.sqrt(2 * df)
        
        samples = np.random.chisquare(df, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Log-Normal":
        mu_log, sigma_log = p_vals
        
        population_data = np.random.lognormal(mu_log, sigma_log, size=10000)
        mu_theoretical = np.exp(mu_log + (sigma_log**2)/2)
        var_th = (np.exp(sigma_log**2) - 1) * np.exp(2*mu_log + sigma_log**2)
        sigma_theoretical = np.sqrt(var_th)
        
        samples = np.random.lognormal(mu_log, sigma_log, size=(N, n))
        sample_means = np.mean(samples, axis=1)

    elif dist_type == "Binomial":
        n_trials, p = p_vals
        n_trials = int(n_trials) # Ensure integer
        
        population_data = np.random.binomial(n_trials, p, size=10000)
        mu_theoretical = n_trials * p
        sigma_theoretical = np.sqrt(n_trials * p * (1 - p))
        
        samples = np.random.binomial(n_trials, p, size=(N, n))
        sample_means = np.mean(samples, axis=1)
        
    return (
        dist_type,
        mu_theoretical,
        n,
        population_data,
        sample_means,
        sigma_theoretical,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Visualization
    """)
    return


@app.cell
def _(
    alt,
    dist_type,
    mu_theoretical,
    n,
    np,
    pd,
    population_data,
    sample_means,
    sigma_theoretical,
    stats,
):
    # Charts
    
    # Common interactive selection to avoid duplication warnings
    zoom = alt.selection_interval(bind='scales', name="zoom_select")

    # 1. Population Distribution (Approximated by large random sample)
    df_pop = pd.DataFrame({"value": population_data})

    pop_chart = alt.Chart(df_pop).mark_bar().encode(
        alt.X("value", bin=alt.Bin(maxbins=50), title="Value"),
        alt.Y("count()", title="Frequency"),
        tooltip=["count()"]
    ).properties(
        title=f"Population Distribution: {dist_type}",
        width=350,
        height=300
    ).add_params(zoom)


    # 2. Sampling Distribution of the Mean
    df_samples = pd.DataFrame({"mean": sample_means})

    # Theoretical Normal Distribution Curve for Overlay
    # CLT states mean ~ N(mu, sigma/sqrt(n))
    sigma_sampling = sigma_theoretical / np.sqrt(n)

    x_min = df_samples["mean"].min()
    x_max = df_samples["mean"].max()
    x_range = np.linspace(x_min, x_max, 100)
    pdf_values = stats.norm.pdf(x_range, mu_theoretical, sigma_sampling)

    df_norm = pd.DataFrame({"x": x_range, "pdf": pdf_values})
    
    # Calculate density for the sampling distribution
    # We use transform_density to get a smooth approximation or we could use a normalized histogram
    base_hist = alt.Chart(df_samples).transform_density(
        'mean',
        as_=['mean', 'density'],
    ).mark_area(opacity=0.6, color='orange').encode(
        alt.X('mean', title="Sample Mean"),
        alt.Y('density:Q', title="Density")
    )

    normal_line = alt.Chart(df_norm).mark_line(color='red', size=3).encode(
        x='x',
        y='pdf'
    )

    sample_chart = (base_hist + normal_line).properties(
        title=f"Sampling Distribution (n={n})",
        width=350,
        height=300
    ).add_params(zoom)


    # 3. Q-Q Plot (Quantile-Quantile Plot)
    sorted_means = np.sort(sample_means)
    N_sim = len(sorted_means)
    
    # Calculate quantiles
    probs = (np.arange(1, N_sim + 1) - 0.5) / N_sim
    theoretical_quantiles = stats.norm.ppf(probs, loc=mu_theoretical, scale=sigma_sampling)
    
    df_qq = pd.DataFrame({
        "theoretical": theoretical_quantiles,
        "empirical": sorted_means
    })
    
    # Reference line range
    min_val = min(df_qq["theoretical"].min(), df_qq["empirical"].min())
    max_val = max(df_qq["theoretical"].max(), df_qq["empirical"].max())
    line_df = pd.DataFrame({"x": [min_val, max_val], "y": [min_val, max_val]})
    
    qq_points = alt.Chart(df_qq).mark_circle(size=30, opacity=0.5).encode(
        alt.X("theoretical", title="Theoretical Quantiles (Normal)", scale=alt.Scale(zero=False)),
        alt.Y("empirical", title="Empirical Quantiles (Sample Means)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("theoretical", format=".3f"), 
            alt.Tooltip("empirical", format=".3f")
        ]
    )
    
    qq_line = alt.Chart(line_df).mark_line(color="red", strokeDash=[5, 5]).encode(
        x="x",
        y="y"
    )
    
    qq_chart = (qq_points + qq_line).properties(
        title="Normality Check (Q-Q Plot) - Points on Line = Normal",
        width=750,
        height=300
    ).add_params(zoom)


    charts = (pop_chart | sample_chart) & qq_chart
    return (charts,)


@app.cell
def _(charts):
    charts
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Statistics Verification
    """)
    return


@app.cell
def _(mu_theoretical, n, np, sample_means, sigma_theoretical, stats):
    mu_empirical = np.mean(sample_means)
    sigma_empirical = np.std(sample_means) # Standard Error of the Mean
    sigma_sampling_theoretical = sigma_theoretical / np.sqrt(n)
    
    # Skewness & Kurtosis (fisher=True means Excess Kurtosis, Normal = 0)
    skew_empirical = stats.skew(sample_means)
    kurt_empirical = stats.kurtosis(sample_means)

    stats_data = {
        "Metric": ["Mean (μ)", "Std Error (σ)", "Skewness", "Excess Kurtosis"],
        "Theoretical (Normal Limit)": [
            f"{mu_theoretical:.4f}", 
            f"{sigma_sampling_theoretical:.4f}",
            "0.0000", 
            "0.0000"
        ],
        "Empirical (Simulated)": [
            f"{mu_empirical:.4f}", 
            f"{sigma_empirical:.4f}",
            f"{skew_empirical:.4f}",
            f"{kurt_empirical:.4f}"
        ],
        "Difference": [
            f"{abs(mu_theoretical - mu_empirical):.4f}", 
            f"{abs(sigma_sampling_theoretical - sigma_empirical):.4f}",
            f"{abs(skew_empirical):.4f}",
            f"{abs(kurt_empirical):.4f}"
        ]
    }
    return (stats_data,)


@app.cell
def _(mo, stats_data):
    mo.ui.table(stats_data, selection=None)
    return


if __name__ == "__main__":
    app.run()
