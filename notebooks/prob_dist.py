import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import altair as alt
    from scipy import stats
    import sympy as sp
    return alt, mo, np, pd, sp, stats


@app.cell
def _(mo):
    mo.md(r"""
    # Probability Distribution Playground

    Select a probability distribution and adjust its parameters to visualize its **Probability Density Function (PDF)**, **Cumulative Distribution Function (CDF)**, and **Survival Function (SF)**.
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
            "Beta": "Beta",
            "Gamma": "Gamma",
            "Log-Normal": "Log-Normal",
            "Binomial (Discrete)": "Binomial",
            "Student's t": "Student's t",
        },
        value="Normal",
        label="Distribution",
    )
    return (dist_selector,)


@app.cell
def _(dist_selector, mo):
    # Dynamic parameters based on distribution choice
    if dist_selector.value == "Uniform":
        params = mo.ui.array(
            [
                mo.ui.slider(-10, 10, value=0, label="Min (a)"),
                mo.ui.slider(0, 20, value=10, label="Max (b)"),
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
                mo.ui.slider(0.1, 5.0, step=0.1, value=2.0, label="Alpha (α)"),
                mo.ui.slider(0.1, 5.0, step=0.1, value=2.0, label="Beta (β)"),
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
    elif dist_selector.value == "Student's t":
        params = mo.ui.array(
            [mo.ui.slider(1.0, 30.0, step=0.1, value=5.0, label="Degrees of Freedom (ν)")],
            label="Parameters",
        )
    else:
        params = mo.ui.array([], label="Parameters")
    return (params,)


@app.cell
def _(dist_selector, mo, params):
    mo.hstack([dist_selector, params], justify="center", gap=2)
    return


@app.cell
def _(dist_selector, np, params, sp, stats):
    dist_type = dist_selector.value
    p_vals = params.value

    # Default ranges
    x = np.linspace(-10, 10, 500)
    is_discrete = False

    # Distribution Object
    rv = None

    # Sympy Symbols
    formula_map = {}

    if dist_type == "Uniform":
        a, b = p_vals
        if a >= b:
            b = a + 0.1
        rv = stats.uniform(loc=a, scale=b-a)
        x = np.linspace(a - (b-a)*0.2, b + (b-a)*0.2, 500)

        sa, sb = sp.symbols('a b')
        formula_map = {
            "Mean": (sa + sb) / 2,
            "Variance": (sb - sa)**2 / 12,
            "Skewness": 0,
            "Ex. Kurtosis": -6/5
        }

    elif dist_type == "Normal":
        mu, sigma = p_vals
        rv = stats.norm(loc=mu, scale=sigma)
        x = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)

        smu, ssigma = sp.symbols('mu sigma')
        formula_map = {
            "Mean": smu,
            "Variance": ssigma**2,
            "Skewness": 0,
            "Ex. Kurtosis": 0
        }

    elif dist_type == "Exponential":
        lam = p_vals[0]
        rv = stats.expon(scale=1/lam)
        x = np.linspace(0, stats.expon.ppf(0.999, scale=1/lam), 500)

        slam = sp.symbols('lambda')
        formula_map = {
            "Mean": 1/slam,
            "Variance": 1/slam**2,
            "Skewness": 2,
            "Ex. Kurtosis": 6
        }

    elif dist_type == "Poisson":
        is_discrete = True
        lam = p_vals[0]
        rv = stats.poisson(mu=lam)
        upper = stats.poisson.ppf(0.999, mu=lam)
        x = np.arange(0, upper + 2)

        slam = sp.symbols('lambda')
        formula_map = {
            "Mean": slam,
            "Variance": slam,
            "Skewness": 1/sp.sqrt(slam),
            "Ex. Kurtosis": 1/slam
        }

    elif dist_type == "Beta":
        alpha, beta = p_vals
        rv = stats.beta(alpha, beta)
        x = np.linspace(0, 1, 500)

        sa, sb = sp.symbols('alpha beta')
        formula_map = {
            "Mean": sa / (sa + sb),
            "Variance": (sa * sb) / ((sa + sb)**2 * (sa + sb + 1)),
            "Skewness": 2*(sb-sa)*sp.sqrt(sa+sb+1) / ((sa+sb+2)*sp.sqrt(sa*sb)),
            "Ex. Kurtosis": 6*((sa-sb)**2 * (sa+sb+1) - sa*sb*(sa+sb+2)) / (sa*sb*(sa+sb+2)*(sa+sb+3))
        }

    elif dist_type == "Gamma":
        k, theta = p_vals
        rv = stats.gamma(a=k, scale=theta)
        x = np.linspace(0, stats.gamma.ppf(0.999, a=k, scale=theta), 500)

        sk, stheta = sp.symbols('k theta')
        formula_map = {
            "Mean": sk * stheta,
            "Variance": sk * stheta**2,
            "Skewness": 2 / sp.sqrt(sk),
            "Ex. Kurtosis": 6 / sk
        }

    elif dist_type == "Log-Normal":
        mu_log, sigma_log = p_vals
        scale = np.exp(mu_log)
        rv = stats.lognorm(s=sigma_log, scale=scale)
        x = np.linspace(0, stats.lognorm.ppf(0.99, s=sigma_log, scale=scale), 500)

        smu, ssigma = sp.symbols('mu sigma')
        formula_map = {
            "Mean": sp.exp(smu + ssigma**2/2),
            "Variance": (sp.exp(ssigma**2) - 1) * sp.exp(2*smu + ssigma**2),
            "Skewness": (sp.exp(ssigma**2) + 2) * sp.sqrt(sp.exp(ssigma**2) - 1),
            "Ex. Kurtosis": sp.exp(4*ssigma**2) + 2*sp.exp(3*ssigma**2) + 3*sp.exp(2*ssigma**2) - 6
        }

    elif dist_type == "Binomial":
        is_discrete = True
        n, p = p_vals
        n = int(n)
        rv = stats.binom(n=n, p=p)
        x = np.arange(0, n + 2)

        sn, sp_prob = sp.symbols('n p')
        formula_map = {
            "Mean": sn * sp_prob,
            "Variance": sn * sp_prob * (1 - sp_prob),
            "Skewness": (1 - 2*sp_prob) / sp.sqrt(sn * sp_prob * (1 - sp_prob)),
            "Ex. Kurtosis": (1 - 6*sp_prob*(1-sp_prob)) / (sn * sp_prob * (1 - sp_prob))
        }

    elif dist_type == "Student's t":
        df = p_vals[0]
        rv = stats.t(df=df)
        x = np.linspace(-5, 5, 500)  # Standardized usually

        snu = sp.symbols('nu')
        formula_map = {
            "Mean": 0,  # for nu > 1
            "Variance": snu / (snu - 2),  # for nu > 2
            "Skewness": 0,  # for nu > 3
            "Ex. Kurtosis": 6 / (snu - 4)  # for nu > 4
        }

    # Calculate PDF/PMF, CDF, SF
    if is_discrete:
        y_pdf = rv.pmf(x)
        y_cdf = rv.cdf(x)
        y_sf = rv.sf(x)
    else:
        y_pdf = rv.pdf(x)
        y_cdf = rv.cdf(x)
        y_sf = rv.sf(x)

    # Calculate Statistics
    mean, var, skew, kurt = rv.stats(moments='mvsk')
    stats_map = {
        "Mean": (float(mean), sp.latex(formula_map.get("Mean", ""))),
        "Variance": (float(var), sp.latex(formula_map.get("Variance", ""))),
        "Skewness": (float(skew), sp.latex(formula_map.get("Skewness", ""))),
        "Ex. Kurtosis": (float(kurt), sp.latex(formula_map.get("Ex. Kurtosis", "")))
    }
    return dist_type, is_discrete, stats_map, x, y_cdf, y_pdf, y_sf


@app.cell
def _(alt, dist_type, is_discrete, pd, x, y_cdf, y_pdf, y_sf):
    df_dist = pd.DataFrame({
        "x": x,
        "pdf": y_pdf,
        "cdf": y_cdf,
        "sf": y_sf,
    })

    # PDF/PMF Chart
    if is_discrete:
        pdf_chart = alt.Chart(df_dist).mark_bar(width=15).encode(
            x=alt.X("x", title="x"),
            y=alt.Y("pdf", title="Probability Mass (PMF)"),
            tooltip=["x", alt.Tooltip("pdf", format=".4f")]
        ).properties(title=f"{dist_type} - PMF").interactive()
    else:
        pdf_chart = alt.Chart(df_dist).mark_area(opacity=0.3, line=True).encode(
            x=alt.X("x", title="x"),
            y=alt.Y("pdf", title="Probability Density (PDF)"),
            tooltip=["x", alt.Tooltip("pdf", format=".4f")]
        ).properties(title=f"{dist_type} - PDF").interactive()

    # CDF Chart
    if is_discrete:
        cdf_chart = alt.Chart(df_dist).mark_line(interpolate="step-after", point=True).encode(
            x=alt.X("x", title="x"),
            y=alt.Y("cdf", title="Cumulative Probability (CDF)"),
            tooltip=["x", alt.Tooltip("cdf", format=".4f")]
        ).properties(title=f"{dist_type} - CDF").interactive()
    else:
        cdf_chart = alt.Chart(df_dist).mark_line().encode(
            x=alt.X("x", title="x"),
            y=alt.Y("cdf", title="Cumulative Probability (CDF)"),
            tooltip=["x", alt.Tooltip("cdf", format=".4f")]
        ).properties(title=f"{dist_type} - CDF").interactive()

    # Survival Function Chart
    if is_discrete:
        sf_chart = alt.Chart(df_dist).mark_line(interpolate="step-after", point=True).encode(
            x=alt.X("x", title="x"),
            y=alt.Y("sf", title="Survival Function (SF)"),
            tooltip=["x", alt.Tooltip("sf", format=".4f")]
        ).properties(title=f"{dist_type} - SF (1 - CDF)").interactive()
    else:
        sf_chart = alt.Chart(df_dist).mark_line().encode(
            x=alt.X("x", title="x"),
            y=alt.Y("sf", title="Survival Function (SF)"),
            tooltip=["x", alt.Tooltip("sf", format=".4f")]
        ).properties(title=f"{dist_type} - SF (1 - CDF)").interactive()

    charts = (pdf_chart | cdf_chart | sf_chart)
    return (charts,)


@app.cell
def _(charts):
    charts
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Theoretical Statistics
    """)
    return


@app.cell
def _(mo, pd, stats_map):
    # Display statistics
    data = []
    for metric, v in stats_map.items():
        val, formula = v
        # Wrap formula in math delimiters
        formula_display = mo.md(f"${formula}$" if formula else "N/A")
        data.append({"Metric": metric, "Formula": formula_display, "Value": f"{val:.4f}"})

    df_stats = pd.DataFrame(data)
    # create table
    table = mo.ui.table(df_stats, selection=None)
    return data, df_stats, table


@app.cell
def _(table):
    table
    return


@app.cell
def _(dist_type, mo):
    formulas = {
        "Uniform": {
            "name": "Uniform Distribution",
            "pdf": r"f(x) = \frac{1}{b-a}, \quad a \le x \le b",
            "cdf": r"F(x) = \frac{x-a}{b-a}, \quad a \le x \le b",
            "support": r"x \in [a, b]"
        },
        "Normal": {
            "name": "Normal (Gaussian) Distribution",
            "pdf": r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}",
            "cdf": r"F(x) = \frac{1}{2}\left[1 + \text{erf}\left(\frac{x-\mu}{\sigma\sqrt{2}}\right)\right]",
            "support": r"x \in \mathbb{R}"
        },
        "Exponential": {
            "name": "Exponential Distribution",
            "pdf": r"f(x) = \lambda e^{-\lambda x}, \quad x \ge 0",
            "cdf": r"F(x) = 1 - e^{-\lambda x}, \quad x \ge 0",
            "support": r"x \in [0, \infty)"
        },
        "Poisson": {
            "name": "Poisson Distribution",
            "pdf": r"P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}",
            "cdf": r"F(k) = e^{-\lambda} \sum_{i=0}^{\lfloor k \rfloor} \frac{\lambda^i}{i!}",
            "support": r"k \in \{0, 1, 2, \dots\}"
        },
        "Beta": {
            "name": "Beta Distribution",
            "pdf": r"f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}",
            "cdf": r"F(x) = I_x(\alpha, \beta)",
            "support": r"x \in [0, 1]"
        },
        "Gamma": {
            "name": "Gamma Distribution",
            "pdf": r"f(x) = \frac{x^{k-1}e^{-x/\theta}}{\Gamma(k)\theta^k}",
            "cdf": r"F(x) = \frac{1}{\Gamma(k)} \gamma(k, x/\theta)",
            "support": r"x \in [0, \infty)"
        },
        "Log-Normal": {
            "name": "Log-Normal Distribution",
            "pdf": r"f(x) = \frac{1}{x\sigma\sqrt{2\pi}} e^{-\frac{(\ln x - \mu)^2}{2\sigma^2}}",
            "cdf": r"F(x) = \frac{1}{2} + \frac{1}{2}\text{erf}\left(\frac{\ln x - \mu}{\sigma\sqrt{2}}\right)",
            "support": r"x \in (0, \infty)"
        },
        "Binomial": {
            "name": "Binomial Distribution",
            "pdf": r"P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}",
            "cdf": r"F(k) = I_{1-p}(n-k, 1+k)",
            "support": r"k \in \{0, 1, \dots, n\}"
        },
        "Student's t": {
            "name": "Student's t-Distribution",
            "pdf": r"f(x) = \frac{\Gamma(\frac{\nu+1}{2})}{\sqrt{\nu\pi}\Gamma(\frac{\nu}{2})} \left(1+\frac{x^2}{\nu}\right)^{-\frac{\nu+1}{2}}",
            "cdf": r"F(x) = \frac{1}{2} + x\Gamma\left(\frac{\nu+1}{2}\right) \, _2F_1\left(\frac{1}{2}, \frac{\nu+1}{2}; \frac{3}{2}; -\frac{x^2}{\nu}\right)",
            "support": r"x \in \mathbb{R}"
        }
    }

    info = formulas.get(dist_type, {})
    name = info.get("name", dist_type)
    pdf = info.get("pdf", "N/A")
    cdf = info.get("cdf", "N/A")
    support = info.get("support", "N/A")

    cheatsheet = mo.md(f"""
    ### Distribution Cheatsheet

    **{name}**

    - **Support:** ${support}$
    - **PDF/PMF:** ${pdf}$
    - **CDF:** ${cdf}$
    """)
    return cheatsheet, info


@app.cell
def _(cheatsheet):
    cheatsheet
    return


if __name__ == "__main__":
    app.run()
