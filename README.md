# EduRescue

**Turning Education Data into Targeted Action for a Better-Educated
Africa.**

EduRescue is an Africa-focused education intelligence and
resource-optimisation platform. It helps decision-makers explore
education vulnerability, examine country-level evidence, consider
targeted interventions, and generate proposed resource allocations.

The project was developed for the **Tenalytics Global Hackathon 2026 ---
Education Track** and connects its education focus with **SDG 12:
Responsible Consumption and Production** through more evidence-informed
and strategic use of educational resources.

> **Project status:** Working prototype. The repository contains the
> application source code and supporting analytical modules. The live
> deployment URL should be added below after deployment has been
> completed and tested.

## Contents

-   [Problem](#problem)
-   [What EduRescue does](#what-edurescue-does)
-   [How it works](#how-it-works)
-   [Technology stack](#technology-stack)
-   [Repository structure](#repository-structure)
-   [Data sources and data handling](#data-sources-and-data-handling)
-   [Run locally](#run-locally)
-   [Deploy on Streamlit Community
    Cloud](#deploy-on-streamlit-community-cloud)
-   [Configuration and dependencies](#configuration-and-dependencies)
-   [Validation and tests](#validation-and-tests)
-   [Limitations and responsible use](#limitations-and-responsible-use)
-   [Troubleshooting](#troubleshooting)
-   [Contributing](#contributing)
-   [License](#license)

## Problem

Education investment decisions are made in an environment where
educational needs differ across countries, data may be fragmented, and
resources are limited. Decision-makers need ways to understand available
evidence, identify areas requiring attention, and consider how resources
might be allocated more strategically.

EduRescue aims to connect education data to practical decision support
rather than presenting disconnected statistics.

## What EduRescue does

### 1. Africa education overview

-   Interactive Africa choropleth map.
-   Country selection and vulnerability visualisation.
-   Distinguishes countries with insufficient data from countries with
    calculated scores.
-   Uses geographical country identifiers to connect education
    observations to map features.

### 2. Education Vulnerability Index (EVI)

The implemented primary EVI combines: - Learning vulnerability, derived
from Learning-Adjusted Years of Schooling (LAYS). - Gender inequality,
using available comparable gender evidence.

The index is a constructed analytical measure, not an official
international ranking. Indicator availability and comparability affect
which countries can be scored and compared.

### 3. Country analysis

The country analysis experience presents available indicator evidence,
coverage, observation years, historical observations and relevant
analytical context. It also identifies data limitations so users can
interpret country results appropriately.

### 4. Intervention recommendations

A rule-based recommendation engine connects supported country-level
evidence to candidate interventions. Recommendations are intended to
support consideration and planning; they are not automatic diagnoses of
the causes of an education challenge.

### 5. Resource allocation

The resource allocation module accepts a user-defined monetary budget
and allocation choices, then uses mathematical optimisation to generate
proposed percentage shares and corresponding monetary amounts across
eligible destinations, subject to the model's available data and
constraints.

The result is a proposed allocation for decision support, not a record
of money transferred or resources delivered.

## How it works

The high-level workflow is:

**Education data → Data validation and integration → Identify challenges
→ Measure vulnerability → Recommend interventions → Optimise proposed
allocation → Support monitoring and future decisions**

The prototype currently focuses on data integration and validation,
vulnerability analysis, country analysis, candidate intervention
recommendations and budget-based resource allocation. The broader
project vision also includes impact monitoring and continuous
improvement as those capabilities are developed.

## Technology stack

-   **Python** --- application and analytical logic
-   **Streamlit** --- interactive web application
-   **Pandas** --- data processing and tabular analysis
-   **NumPy** --- numerical operations
-   **Plotly** --- interactive charts and maps
-   **GeoJSON** --- African country boundary geometry
-   **PuLP** --- mathematical optimisation modelling
-   **HiGHS** --- optimisation solver

The tested optimisation dependencies recorded during development are
`pulp==3.3.0` and `highspy==1.16.0`. The full dependency list is
maintained in `requirements.txt`.

## Repository structure

The repository is organised around the Streamlit application, page
modules, analytical source code, and data directories. The exact
contents may evolve as the prototype develops.

``` text
edurescue-ai/
├── app.py
├── pages/
│   ├── 1_Country_Analysis.py
│   └── ... additional Streamlit pages
├── src/
│   ├── vulnerability.py
│   ├── country_analysis.py
│   ├── interventions.py
│   ├── optimizer.py
│   ├── resource_mapping.py
│   ├── visualizations.py
│   └── ... supporting modules
├── data/
│   ├── raw/
│   └── processed/
├── requirements.txt
├── README.md
└── .gitignore
```

Some filenames or folders may differ in the current branch. The
checked-in repository is the definitive source of the current structure.

## Data sources and data handling

EduRescue uses the education dataset supplied for the Tenalytics Global
Hackathon and additional education data sourced externally for
supplementary indicator coverage and analysis. The project also uses
geographical boundary data for the Africa map.

**Document the exact source names, dataset titles, download links,
access dates, licences and indicator definitions here before public
release.** Do not list a provider or dataset unless it is actually
present in the project's data registry or source documentation.

Data processing principles include:

-   Inspect source files and their columns, data types, country
    identifiers, units and observation years.
-   Use ISO3 country identifiers for geographical joins where available.
-   Preserve observation years and source information.
-   Remove non-country aggregates where they are not valid country
    observations.
-   Identify duplicates and handle them according to the indicator and
    source.
-   Preserve missing values; do not silently convert missing
    observations to zero.
-   Do not fabricate country observations or interpolate missing values
    without an explicitly justified method.
-   Retain unmatched observations for audit rather than forcing
    unreliable geographical matches.
-   Distinguish contextual indicators and unverified units from evidence
    used directly in the primary index.

The presence of an indicator in one country does not imply that it is
available or comparable for every country.

## Run locally

### Prerequisites

-   Git
-   Python installed on your computer
-   Visual Studio Code or another editor (optional)

### 1. Clone the repository

Open PowerShell or a terminal:

``` powershell
git clone https://github.com/Edimosphy/edurescue.git
cd edurescue
```

### 2. Create a virtual environment

``` powershell
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation because of the execution policy,
use this command for the current terminal session:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Start the application

From the repository root:

``` powershell
streamlit run app.py
```

Streamlit will display a local address in the terminal, usually
`http://localhost:8501`. Open that address in your browser.

## Deploy on Streamlit Community Cloud

EduRescue is designed as a Streamlit application. The following steps
describe how to deploy the GitHub repository using Streamlit Community
Cloud.

### Before deployment

1.  Push the latest working application code to GitHub.
2.  Confirm that `app.py` is in the repository root.
3.  Confirm that `requirements.txt` is in the repository root and
    contains the dependencies required by the application.
4.  Confirm that all required application modules and data files are
    committed and accessible at the paths expected by the code.
5.  Do not commit passwords, API keys, private credentials, virtual
    environments or unnecessary large raw datasets.
6.  Test the same commit locally before deploying it.

### Deployment steps

1.  Open **[Streamlit Community Cloud](https://share.streamlit.io/)**.
2.  Sign in using the GitHub account that has access to the EduRescue
    repository.
3.  Choose **Create app** or the equivalent new-app option.
4.  Select the repository: `Edimosphy/edurescue`.
5.  Select the branch: `main`.
6.  Set the main file path to: `app.py`.
7.  Choose the deployment option.
8.  Wait for the build and installation process to complete.
9.  Open the generated application URL and test the dashboard and each
    page.

The exact labels in the Streamlit interface may change over time.

### After deployment

-   Test the Africa map and country selection.
-   Test country analysis and indicator displays.
-   Test intervention recommendations for countries with sufficient
    evidence.
-   Test resource allocation with a known budget and confirm that the
    displayed percentages and monetary amounts are consistent.
-   Check that countries with insufficient data are not presented as if
    they have valid vulnerability scores.
-   Review the deployment logs if the app fails to start.
-   Add the confirmed public application URL to the project links below.

**Live application:**
`ADD YOUR STREAMLIT COMMUNITY CLOUD URL AFTER SUCCESSFUL DEPLOYMENT`

Do not describe the application as live until the deployed URL has been
opened and the main workflows have been tested successfully.

## Configuration and dependencies

Dependencies are declared in `requirements.txt`. Keep this file aligned
with the versions tested by the project. Avoid upgrading core packages
immediately before a demonstration or deployment unless the application
has been retested.

The optimisation stack tested during development includes:

``` text
pulp==3.3.0
highspy==1.16.0
```

If the application requires additional environment-specific
configuration, document it here. Store secrets in Streamlit's app
settings / Secrets interface rather than committing them to GitHub.

## Validation and tests

The project has been developed and validated in phases, with tests
covering data processing, vulnerability calculations, dashboard
behaviour, intervention logic and resource allocation.

Run the relevant test files from the repository root. For example:

``` powershell
python -m unittest discover -v
```

If the repository uses individual test modules, they can also be run
directly, for example:

``` powershell
python -m unittest test_phase9_allocation.py -v
```

Use the test filenames actually present in the checked-out repository. A
successful local test run does not replace testing the deployed
application.

## Limitations and responsible use

-   EVI is a constructed analytical index, not an official international
    ranking.
-   Country comparisons depend on indicator availability, comparable
    definitions and observation years.
-   Missing data is not evidence that a country has no education
    challenge.
-   Some indicator units or measures may be provisional or unverified;
    these should be interpreted with care.
-   Intervention outputs are candidate recommendations based on
    available evidence, not guaranteed solutions or proof of a specific
    cause.
-   Resource allocation outputs are optimisation proposals based on
    entered budgets, model inputs and constraints. They do not
    demonstrate that resources have been transferred or that outcomes
    have improved.
-   Any projected impact must be clearly separated from actual observed
    outcomes and supported by evidence or explicitly stated assumptions.

EduRescue is a decision-support prototype. Final funding and programme
decisions should involve local context, relevant stakeholders and
additional verification.

## Troubleshooting

### `ModuleNotFoundError`

Activate the project's virtual environment and install dependencies:

``` powershell
pip install -r requirements.txt
```

### Streamlit app does not start

Run the command from the repository root and check that `app.py` exists:

``` powershell
streamlit run app.py
```

### Deployment fails during dependency installation

Check the Streamlit build logs, verify `requirements.txt`, and confirm
that the pinned package versions are compatible with the deployment
Python environment.

### Data or map does not load

Confirm that the required data files are included in the repository or
are made available through the configured data-loading process. Check
relative paths, filenames and case sensitivity. Cloud environments may
treat file paths differently from Windows.

### Optimisation fails

Check that the required PuLP and HiGHS dependencies are installed, that
the optimisation inputs are valid, and that the model has feasible
constraints. Review the application logs for the underlying solver
error.

## Contributing

Contributions, issue reports and suggestions are welcome. When proposing
changes:

1.  Explain the problem or improvement.
2.  Keep data provenance and analytical assumptions explicit.
3.  Avoid fabricated or unsupported education statistics.
4.  Add or update tests where appropriate.
5.  Test locally before submitting changes.

## Project links

-   **GitHub repository:** https://github.com/Edimosphy/edurescue
-   **Live application:** [Add the verified Streamlit deployment URL
    here](https://edurescue-champion.streamlit.app/).
-   **Project:** EduRescue
-   **Hackathon:** Tenalytics Global Hackathon 2026 --- Education Track

## License

Add the project's chosen open-source licence before inviting reuse or
redistribution. Until a licence is added, do not assume that the
repository grants permission to reuse, modify or redistribute its
contents.
