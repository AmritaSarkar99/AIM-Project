# Marketing Intelligence & Budget Optimizer

**A Streamlit-based marketing analytics and decision-support application**

The Marketing Intelligence & Budget Optimizer helps marketing teams understand the relationship between advertising expenditure and revenue, compare the model-estimated contribution of marketing channels, and explore alternative allocations of a fixed marketing budget. It combines Marketing Mix Modeling (MMM), advertising carryover (Adstock), diminishing-return modelling (Hill saturation), counterfactual channel analysis, constrained numerical optimization, interactive visualizations, and AI-generated management commentary using Google Gemini.

> **Important:** This is an analytical prototype and decision-support tool. Its model-based channel estimates are not proof of causality, and its current model-fit metrics are calculated on the same observations used to fit the model. Validate results with time-based holdouts and experiments before making operational investment decisions.

---

## 1. The business problem

Organizations invest in multiple marketing channels—such as Google Ads, Meta Ads, email campaigns, and influencer marketing—but marketing spend is often reviewed using separate platform reports. This makes it difficult to answer broader business questions:

1. **Which channels appear to be associated with revenue generation?** A channel may generate clicks or impressions without necessarily delivering proportionate business value.
2. **Does advertising have an effect beyond the week in which it runs?** Customers may remember and respond to advertising after the original campaign exposure.
3. **Do higher advertising budgets always produce proportionately higher revenue?** Usually not. As spend increases, additional investment may produce diminishing returns.
4. **How can channel performance be compared on a common basis?** Spend, estimated incremental revenue, and incremental return on ad spend (iROAS) help create a common analytical view.
5. **How should a fixed marketing budget be distributed?** Managers need a structured way to compare the current allocation with a model-informed alternative.
6. **How can technical model outputs be communicated to decision-makers?** Statistical metrics and charts need to be translated into practical management observations and recommendations.

## 2. The proposed solution

The application provides one workflow for data preparation, marketing mix analysis, channel comparison, budget optimization, and AI-assisted interpretation.

| Business challenge | Solution in the application |
|---|---|
| Marketing information is spread across channels | Consolidated weekly dataset for revenue and channel spend |
| Historical advertising may influence later sales | Recursive Adstock transformation |
| Advertising response may flatten as spend rises | Hill saturation transformation |
| Need to relate marketing activity to revenue | Ridge Regression Marketing Mix Model |
| Need to compare channel contribution | One-channel-at-a-time counterfactual analysis |
| Need a comparable channel efficiency measure | Estimated incremental revenue and iROAS |
| Need to explore a fixed-budget allocation | SLSQP constrained optimization |
| Technical results are difficult to communicate | Google Gemini-generated management report |
| Results need to be reviewed or shared | Interactive charts and CSV/Markdown downloads |

---

## 3. Main application capabilities

### 3.1 Data input and validation

The user can select one of two data sources:

- **Synthetic demo data:** Generates a reproducible illustrative weekly dataset for four marketing channels, revenue, promotion, and price index.
- **Upload CSV:** Allows the user to analyse their own weekly marketing data.

The application validates required columns, converts dates and numeric fields, sorts observations chronologically, removes rows with missing required values, checks that spend is non-negative, and requires at least 20 valid observations.

### 3.2 Marketing Mix Modeling with Ridge Regression

The application estimates the relationship between transformed marketing inputs and observed revenue using a Ridge Regression model.

The explanatory features include:

- Adstock- and saturation-transformed Google spend.
- Adstock- and saturation-transformed Meta spend.
- Adstock- and saturation-transformed email spend.
- Adstock- and saturation-transformed influencer spend.
- Promotion indicator.
- Price index.
- A simple time trend.

Features are standardized using `StandardScaler` before the Ridge model is fitted. The Ridge regularization strength (`alpha`) can be adjusted in the sidebar.

**Why Ridge Regression?** Marketing channel spends can be correlated. Ridge regularization penalizes large coefficients and can help stabilize estimation when predictors overlap. It does not, by itself, solve all problems caused by correlated or poorly designed data.

### 3.3 Advertising carryover: Adstock

Advertising can influence customer awareness and purchasing behaviour after the original exposure. The application models this carryover using a recursive Adstock transformation:

\[
A_t = X_t + \lambda A_{t-1}
\]

Where:

- \(A_t\) = Adstocked advertising input in period \(t\).
- \(X_t\) = Advertising spend in period \(t\).
- \(\lambda\) = Decay/carryover rate between 0 and 0.95 in the app.

A higher decay setting means a larger share of previous advertising impact carries into the current period. The user can configure a decay value separately for each channel.

### 3.4 Diminishing returns: Hill saturation

The effect of advertising may increase with spend but eventually flatten. The app uses a Hill saturation function:

\[
S(x) = \frac{x^\alpha}{x^\alpha + K^\alpha}
\]

Where:

- \(x\) = Adstocked advertising input.
- \(\alpha\) = Hill shape parameter.
- \(K\) = Half-saturation scale.

The shape and half-saturation values are configurable for each channel. The transformed value is used as a model feature.

### 3.5 Model performance

The **Model Performance** tab reports:

- R-squared (\(R^2\)).
- Root Mean Squared Error (RMSE).
- Mean Absolute Error (MAE).
- Observed versus fitted revenue scatter plot.
- Standardized Ridge coefficient chart.

These are **in-sample fit metrics** in the current implementation. They describe how well the model fits the observations used to train it; they should not be presented as independent forecast accuracy.

### 3.6 Channel incrementality and iROAS

The application performs a one-channel-at-a-time counterfactual comparison:

1. Predict revenue using all fitted model features.
2. Set one channel's transformed feature to zero while leaving the other features unchanged.
3. Predict revenue again.
4. Sum the difference across observations to obtain the channel's estimated incremental revenue.

The app then calculates:

\[
iROAS_i = \frac{\text{Estimated Incremental Revenue}_i}
{\text{Marketing Spend}_i}
\]

The **Channel Incrementality** tab displays spend, estimated incremental revenue, and iROAS for each channel, with a comparison chart and CSV export.

**Interpretation caution:** This is model-based counterfactual analysis, not experimentally established causal impact. Channel estimates can overlap, especially when channels move together. Do not automatically interpret the sum of channel estimates as a causal decomposition of total revenue.

### 3.7 Marketing budget optimization

The **Budget Optimizer** tab allows the user to enter a representative weekly budget and set a maximum share for any one channel.

The app uses SciPy's Sequential Least Squares Programming (SLSQP) optimizer to search for a channel allocation that maximizes the model's predicted revenue, subject to:

\[
\sum_{i=1}^{n} B_i = B_{\text{total}}
\]

\[
0 \leq B_i \leq s_{\max} B_{\text{total}}
\]

Where:

- \(B_i\) = Budget allocated to channel \(i\).
- \(B_{\text{total}}\) = Total weekly budget.
- \(s_{\max}\) = Maximum permitted share for a single channel.

The tab compares current and optimized allocations using pie charts and a table. The allocation can be downloaded as CSV.

**Important:** The current optimizer maximizes predicted revenue, not profit, contribution margin, or net return. It does not currently include channel-specific minimum spend, uncertainty, diminishing marginal profit, or operational constraints beyond the total budget and maximum channel share. Treat its output as a scenario to investigate, not an instruction to spend.

### 3.8 Google Gemini GenAI Insights

The **GenAI Insights** tab connects the current analytical results to Google's Gemini API. The user supplies a Gemini API key and model name, then requests a management-friendly interpretation.

The prompt provides Gemini with the current dataset summary, model-fit metrics, channel-level spend and iROAS, and—if the optimizer has been run—the optimized allocation.

The generated report is asked to cover:

- Overall marketing performance.
- Channel-wise interpretation.
- Budget allocation observations.
- Three to five practical recommendations.
- Important model and data caveats.

The report can be downloaded as a Markdown file.

**What Gemini does and does not do:**

- Gemini interprets the results already calculated by the application and turns them into readable commentary.
- Gemini does not train or replace the Ridge Regression model.
- Gemini does not calculate the underlying Adstock, saturation, incrementality, or optimized allocation.
- Gemini recommendations should be reviewed by a human and should not be treated as proof of causality or guaranteed business outcomes.

---

## 4. Application tabs

| Tab | Purpose |
|---|---|
| **Overview** | Total marketing spend, observed revenue, estimated incremental revenue, overall ROAS, revenue trend, and spend by channel |
| **Model Performance** | In-sample \(R^2\), RMSE, MAE, observed-versus-fitted chart, and standardized coefficients |
| **Channel Incrementality** | Channel-level spend, estimated incremental revenue, iROAS, chart, and CSV export |
| **Budget Optimizer** | User-defined weekly budget, maximum channel share, current-versus-optimized allocation, and CSV export |
| **Data** | Cleaned dataset, observation count, date range, and cleaned-data CSV export |
| **GenAI Insights** | Gemini-powered management interpretation and downloadable Markdown report |

---

## 5. Data requirements

Each row should represent one weekly observation. Column names must match the names below.

### Required columns

| Column | Description | Example |
|---|---|---:|
| `date` | Week/date of observation | `2026-01-04` |
| `sales` | Revenue for that week | `250000` |
| `google_spend` | Google Ads spend | `50000` |
| `meta_spend` | Meta Ads spend | `35000` |
| `email_spend` | Email marketing spend | `10000` |
| `influencer_spend` | Influencer marketing spend | `20000` |

### Optional columns

| Column | Description | Default if omitted |
|---|---|---:|
| `promo` | Promotion indicator or numeric promotion variable | `0` |
| `price_index` | Relative price index | `1.0` |

### Data preparation recommendations

- Use consistent weekly periods and a consistent currency/unit across all monetary columns.
- Sort and maintain a reliable date history.
- Use actual spend and revenue values from the same business, geography, product scope, and reporting period.
- Avoid mixing monthly and weekly observations.
- Check for duplicate weeks, missing values, one-off data corrections, and changes in revenue definitions.
- Provide enough history to capture campaign carryover and seasonal patterns. The app's minimum of 20 valid observations is a technical minimum, not a guarantee of statistical reliability.
- The synthetic dataset is illustrative and should not be used to make real budget decisions.

---

## 6. Installation and setup (Windows / Anaconda)

### Step 1 — Download and extract the project

Download or clone the project folder. It should contain:

```text
Marketing_Intelligence_Optimizer_Gemini_Project/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

### Step 2 — Open Anaconda Prompt

Change directory to the extracted project folder. Example:

```bat
cd /d "C:\Users\YourName\Downloads\Marketing_Intelligence_Optimizer_Gemini_Project"
```

Replace the example path with the actual folder location on your computer.

### Step 3 — (Recommended) Create a dedicated environment

```bash
conda create -n marketing_optimizer python=3.11 -y
conda activate marketing_optimizer
```

If you already have a suitable Python environment, you can use it instead.

### Step 4 — Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 5 — Run the app

```bash
python -m streamlit run app.py
```

Streamlit will provide a local address, normally:

```text
http://localhost:8501
```

Open that address in your browser.

---

## 7. Gemini API key setup

The GenAI Insights tab requires a Google Gemini API key.

1. Visit [Google AI Studio – API keys](https://aistudio.google.com/apikey).
2. Sign in and create an API key, subject to Google's account and regional availability.
3. Open the app and select **GenAI Insights**.
4. Paste the key into **Google Gemini API key**.
5. Keep the default model name initially, or enter a model available to your API account.
6. Click **Generate marketing insights**.

The app currently uses the `google-genai` Python SDK and defaults to `gemini-2.5-flash`. Model availability, free-tier eligibility, rate limits, and pricing are controlled by Google and may change. A ChatGPT subscription does not include Gemini API usage, and a Gemini API key is not an OpenAI API key.

### Safer key handling

- Do not paste your API key into source code.
- Do not commit API keys to GitHub or include them in screenshots.
- For local use, you may enter the key in the password-masked app field.
- For Streamlit Community Cloud, store it in the app's **Secrets** settings as:

```toml
GEMINI_API_KEY = "your_actual_key_here"
```

The app reads `GEMINI_API_KEY` from Streamlit secrets when available. Do not commit a real secrets file to the repository.

---

## 8. Dependencies

The project uses:

| Package | Role |
|---|---|
| `streamlit` | Interactive web application |
| `pandas` | Data loading, cleaning, and tabular outputs |
| `numpy` | Numerical calculations and synthetic data |
| `scikit-learn` | Ridge Regression, scaling, and model metrics |
| `plotly` | Interactive charts |
| `scipy` | SLSQP numerical optimization |
| `google-genai` | Gemini API integration |

Install all packages with:

```bash
python -m pip install -r requirements.txt
```

---

## 9. Typical user workflow

1. Launch the Streamlit application.
2. Choose **Synthetic demo data** to explore the tool, or upload a properly structured weekly CSV.
3. Review the data in the **Data** tab.
4. Set Ridge regularization and each channel's Adstock decay, Hill shape, and half-saturation assumptions in the sidebar.
5. Review overall spend and revenue in **Overview**.
6. Review model fit and coefficients in **Model Performance**.
7. Compare estimated channel incrementality and iROAS in **Channel Incrementality**.
8. Enter a weekly budget and maximum channel share in **Budget Optimizer**, then run the optimization.
9. Open **GenAI Insights**, enter the Gemini API key, and generate a management report.
10. Download channel results, optimized allocation, cleaned data, and the GenAI report as required.

---

## 10. Project structure

```text
Marketing_Intelligence_Optimizer_Gemini_Project/
│
├── app.py             # Streamlit application and analytical workflow
├── requirements.txt   # Python package dependencies
├── README.md          # Project explanation and setup guide
└── .gitignore         # Excludes local secrets and generated files
```

---

## 11. Technical workflow

```text
Weekly marketing data
        |
        v
Data validation and cleaning
        |
        v
Adstock carryover transformation
        |
        v
Hill saturation transformation
        |
        v
Feature scaling (StandardScaler)
        |
        v
Ridge Regression Marketing Mix Model
        |
        +--------------------+
        |                    |
        v                    v
Model-fit metrics      Channel counterfactuals
                             |
                             v
                    Estimated incremental
                       revenue and iROAS
                             |
                             v
                    SLSQP budget optimizer
                             |
                             v
                   Current vs optimized
                       allocation
                             |
                             v
                    Gemini interpretation
                             |
                             v
                 Management report / exports
```

---

## 12. Limitations, assumptions, and responsible interpretation

This application is a prototype for education, experimentation, and decision support. Key limitations include:

1. **Synthetic data:** Demo observations are generated, not sourced from a real company.
2. **Assumed transformation parameters:** Adstock decay, Hill shape, and half-saturation values are configured by the user; they are not estimated automatically by the current app.
3. **Simplified model specification:** The current Ridge model includes the listed channel transformations, promotion, price index, and a linear trend. It does not automatically discover all confounders, seasonality, competitor activity, distribution changes, or other drivers.
4. **In-sample model metrics:** \(R^2\), RMSE, and MAE are calculated on the training observations. A time-based holdout is required to assess forecasting performance.
5. **Counterfactual interpretation:** Removing one channel's transformed feature is a model comparison, not a randomized experiment. Channel effects can overlap and are sensitive to model assumptions.
6. **Optimization objective:** The current optimizer maximizes predicted revenue, not profit or contribution margin.
7. **Representative-period optimization:** The optimizer uses recent data to construct a representative weekly scenario. It is not a full multi-period campaign planner.
8. **Constraints:** The current optimization includes a total-budget equality and a maximum channel share, but not detailed channel-specific operational constraints.
9. **Gemini output:** AI-generated commentary can be incomplete or incorrect. Review all recommendations against business context and source data.
10. **API dependency:** GenAI features require internet access, a valid Gemini API key, and an available model/quota. The core statistical dashboard does not require a Gemini key.

### Recommended next improvements

- Add chronological train/validation/test splits and rolling-origin backtesting.
- Estimate or systematically tune channel-specific Adstock and saturation parameters.
- Add uncertainty intervals and sensitivity analysis.
- Incorporate seasonality, holidays, distribution, pricing, competitor activity, and other relevant controls where available.
- Validate channel incrementality with experiments or other credible causal designs.
- Optimize contribution profit or marginal profit rather than revenue alone.
- Add channel-specific minimum/maximum spend and business constraints.
- Add audit logs, secure key management, and role-based access for production deployment.

---

## 13. Deployment

The application can be deployed to Streamlit Community Cloud:

1. Create a GitHub repository.
2. Add `app.py`, `requirements.txt`, `README.md`, and `.gitignore`.
3. Push the project files to the repository.
4. Open [Streamlit Community Cloud](https://share.streamlit.io/).
5. Connect the repository and choose `app.py` as the main file.
6. Add `GEMINI_API_KEY` in the app's Streamlit Secrets settings if using GenAI.
7. Deploy the application.

Never upload a real API key or a local secrets file to GitHub.

---

## 14. Intended users and business value

Potential users include marketing managers, marketing analysts, business intelligence teams, financial controllers, and consultants.

The application is intended to support:

- Marketing expenditure review.
- Advertising channel comparison.
- Marketing mix analysis.
- Revenue and return interpretation.
- Budget allocation scenario planning.
- Management reporting.

It helps organize marketing data and model outputs into a single decision-support workflow. It does not replace business judgment, controlled experiments, or rigorous forecasting validation.

---

## 15. License and usage

This project is intended for educational, research, demonstration, and business decision-support purposes. Add an explicit open-source license before redistributing the project under an open-source license.

---

**Marketing Intelligence & Budget Optimizer**  
*Turning marketing expenditure data into interpretable analytics and budget-allocation scenarios.*
