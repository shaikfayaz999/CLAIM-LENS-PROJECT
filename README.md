# 🔎 ClaimLens – Explainable AI-Powered Claim Verification System

**ClaimLens** is an AI-powered, multi-source fact-checking system designed to investigate claims, collect supporting and contradicting evidence, evaluate source reliability, and generate transparent verification results.

Instead of simply predicting whether a statement is fake or real, ClaimLens breaks information into smaller claims, searches for evidence from multiple sources, analyses the evidence using Natural Language Processing (NLP), and generates an explainable verdict.

> **Core idea:** Claim → Assumptions → Search Queries → Evidence Collection → Evidence Ranking → NLI Verification → Source Reliability → Final Verdict.

---

## Quick Start

From the cloned repository, open the nested `CLAIM-LENS-PROJECT` application directory. With Python 3.11 and a virtual environment active, run `pip install -r requirements.txt`, then `streamlit run app.py`. Open `http://localhost:8501`. For live verification, follow the [API configuration](#-api-configuration) below; keep API keys out of version control.

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Why Was ClaimLens Developed?](#-why-was-claimlens-developed)
3. [Key Features](#-key-features)
4. [How Does ClaimLens Work?](#-how-does-claimlens-work)
5. [System Architecture](#-system-architecture)
6. [Technologies Used](#-technologies-used)
7. [Project Structure](#-project-structure)
8. [Installation and Setup](#-installation-and-setup)
9. [API Configuration](#-api-configuration)
10. [How to Run the Project](#-how-to-run-the-project)
11. [Understanding the Results](#-understanding-the-results)
12. [Testing and Evaluation](#-testing-and-evaluation)
13. [Current Development Status](#-current-development-status)
14. [Future Enhancements](#-future-enhancements)
15. [Limitations and Disclaimer](#-limitations-and-disclaimer)
16. [Author](#-author)

---

## 🚀 Project Overview

In today's digital world, misleading information can spread rapidly through news articles, websites, and social media platforms. Verifying every statement manually is time-consuming and requires checking multiple reliable sources.

ClaimLens aims to simplify this process through an automated, evidence-based verification pipeline.

Users can:

- Enter a statement or claim for verification.
- Paste a complete news article.
- Provide an article URL for investigation.
- View the individual claims extracted from the input.
- Explore supporting and contradicting evidence.
- Understand the reliability of the sources.
- View the final verification result with an explanation.

### Verification outcomes

| Verdict | Meaning |
|---|---|
| 🟢 `SUPPORTED` | Reliable evidence supports the claim. |
| 🔴 `REFUTED` | Reliable evidence contradicts the claim. |
| 🟡 `UNVERIFIED` | Available evidence is insufficient, weak, or conflicting. |

**Important:** ClaimLens does not assume that a claim is false just because evidence could not be found. It treats `UNVERIFIED` as a separate and meaningful result.

---

## 🎯 Why Was ClaimLens Developed?

Traditional fact-checking often requires a person to:

1. Read the complete statement or article.
2. Identify the important factual claims.
3. Search multiple websites.
4. Compare the available information.
5. Determine whether the sources are trustworthy.
6. Decide whether the collected evidence supports or contradicts the statement.

This process can be slow and difficult to scale.

ClaimLens was developed to automate and organize these activities using Artificial Intelligence, Natural Language Processing, semantic similarity, and Natural Language Inference.

### Main objectives

- Automate the extraction of factual claims from text.
- Break complex statements into smaller, verifiable assumptions.
- Retrieve evidence from multiple independent sources.
- Identify whether evidence supports, contradicts, or provides insufficient information.
- Evaluate source reliability instead of treating every website equally.
- Detect copied or highly similar information across different websites.
- Generate transparent explanations based on actual evidence.
- Allow users to investigate complete news articles through URLs.

The main objective is to build an **explainable fact-verification system**, where users can understand not only the final result but also how the system reached that result.

---

## ✨ Key Features

### 1. AI-Based Claim Extraction

The system uses a Large Language Model (LLM) to identify factual statements from the provided input.

For example:

**Input:**

"India successfully launched Chandrayaan-3, and the spacecraft landed near the lunar south pole in August 2023."

The system can break this into smaller claims:

- India launched Chandrayaan-3.
- Chandrayaan-3 successfully landed on the Moon.
- The landing occurred near the lunar south pole.
- The landing happened in August 2023.

This makes verification more structured and accurate.

### 2. Assumption Generation

Each extracted claim is further divided into smaller assumptions that can be independently verified.

This helps the system avoid treating a complex statement as one indivisible piece of information.

### 3. Multi-Source Evidence Retrieval

ClaimLens collects information from multiple sources, including:

- Tavily Search API
- Google Fact Check Tools API
- GDELT
- RSS news feeds

The system attempts to collect different perspectives instead of depending on a single search result.

### 4. Semantic Evidence Ranking

Not every search result is relevant to the claim.

ClaimLens uses Sentence-BERT (SBERT) to compare the meaning of evidence passages with the assumptions being investigated.

This helps prioritize relevant passages rather than relying only on keyword matching.

### 5. Natural Language Inference (NLI)

The system uses an NLI model to examine the relationship between a claim and an evidence passage.

It identifies three types of relationships:

- **Entailment:** The evidence supports the claim.
- **Contradiction:** The evidence opposes the claim.
- **Neutral:** The evidence does not provide enough information to determine the relationship.

The NLI model provides an important signal to the verification process. It does not independently decide the final verdict.

### 6. Source Reliability Evaluation

Different websites have different levels of credibility.

ClaimLens maintains source reliability tiers and evaluates sources using predefined reliability information.

The extended version also displays a source reliability score from 0 to 100.

This helps users understand which sources contributed to the verification result.

### 7. Source Independence and Duplicate Detection

Several websites may publish nearly identical versions of the same news story.

Counting all those websites as independent confirmation can produce misleading results.

ClaimLens uses MinHash-based similarity detection to identify highly similar documents and group them into common information origins.

This reduces the risk of treating copied content as multiple independent confirmations.

### 8. Conflict-Aware Verdict Generation

The system combines several factors:

- Evidence relevance
- NLI results
- Source reliability
- Source independence
- Supporting evidence
- Contradicting evidence

A dedicated aggregation module uses these factors to generate the final verdict.

It does not use a simple majority vote.

### 9. Explainable Results

ClaimLens provides information about:

- Extracted claims
- Generated assumptions
- Search queries
- Retrieved documents
- Relevant evidence passages
- NLI classifications
- Source reliability
- Source independence
- Final verification result

This makes the verification process more transparent.

### 10. Article URL Investigation – Version 2

The extended version supports submitting a complete article through its URL.

The system:

1. Fetches the article content.
2. Extracts its text.
3. Identifies individual factual claims.
4. Investigates unresolved assumptions.
5. Searches for additional evidence in follow-up rounds.
6. Generates an overall article assessment.

### 11. Iterative Investigation

Instead of performing only one search, ClaimLens can investigate unresolved assumptions in multiple rounds.

When new evidence resolves an assumption, the interface visually marks it as resolved.

When evidence is insufficient, the system can generate follow-up questions and sub-assumptions to investigate further.

### 12. Interactive 3D Globe Interface – Version 2

The extended web interface provides a visual representation of the investigation process.

It includes:

- Interactive 3D globe
- Evidence-source locations
- Investigation progress
- Resolved and unresolved assumptions
- Source reliability information
- Investigation history
- Evidence and report tabs
- Sample investigation demonstrations

The globe is a visualization feature. It does not determine whether a claim is true or false.

---

## ⚙️ How Does ClaimLens Work?

The complete verification process consists of the following stages.

### Step 1: User Input

The user provides either:

- A textual claim
- A news article
- An article URL (Version 2)

The system accepts the input and starts the verification workflow.

### Step 2: Claim Extraction

The LLM analyses the input and extracts individual factual claims.

### Step 3: Assumption Generation

Each claim is divided into smaller assumptions that can be independently investigated.

### Step 4: Query Generation

The LLM generates search queries for each assumption.

The queries are designed to be neutral so that the search process does not assume a particular verdict in advance.

### Step 5: Evidence Retrieval

The system searches for relevant documents using configured external sources.

It collects document titles, URLs, domains, text, and other available metadata.

### Step 6: Passage Extraction and Ranking

Retrieved documents are divided into smaller passages.

SBERT calculates semantic similarity to identify the most relevant passages for each assumption.

### Step 7: NLI Verification

The DeBERTa-based NLI model analyses the relationship between the assumptions and retrieved evidence.

Each evidence passage is classified as:

- Entailment
- Contradiction
- Neutral

### Step 8: Source Reliability Analysis

The system evaluates the credibility of retrieved sources using its source-tier configuration.

It also identifies documents that may originate from the same information source.

### Step 9: Evidence Aggregation

The aggregation module combines the evidence, relevance, NLI outputs, reliability, and independence information.

It then determines the verdict for individual assumptions and claims.

### Step 10: Final Explanation

The system generates an explanation using the actual verification results and evidence fields.

The explanation is designed to be traceable to the collected evidence rather than being an unsupported free-form AI response.

### Step 11: Additional Investigation – Version 2

If assumptions remain unresolved, ClaimLens can generate additional queries and sub-assumptions and collect further evidence.

The investigation continues until the assumptions are resolved or the configured round limit is reached.

---

## 🏗️ System Architecture

The following diagram represents the overall processing workflow.

```mermaid
flowchart TD
    A[User Input: Claim / Article / URL] --> B[Article Fetcher - URL Input]
    B --> C[Claim Extraction using LLM]
    C --> D[Assumption Generation]
    D --> E[Search Query Generation]
    E --> F[Multi-Source Evidence Retrieval]
    F --> G[Passage Extraction]
    G --> H[SBERT Semantic Ranking]
    H --> I[DeBERTa NLI Verification]
    F --> J[Source Reliability Analysis]
    F --> K[Source Independence Detection]
    I --> L[Conflict-Aware Evidence Aggregation]
    J --> L
    K --> L
    L --> M[Final Claim Verdict]
    M --> N[Explainable Report]
    N --> O[Streamlit / Interactive Web Interface]
    L --> P{Unresolved Assumptions?}
    P -->|Yes| Q[Generate Follow-up Queries]
    Q --> F
    P -->|No| O
```

### Architectural design

The application is organized into separate modules so that each stage has a specific responsibility.

| Component | Responsibility |
|---|---|
| `claim_extractor.py` | Extracts claims from the input. |
| `assumptions.py` | Generates assumptions and search queries. |
| `retriever.py` | Retrieves evidence documents. |
| `ranker.py` | Ranks relevant evidence passages. |
| `nli_verifier.py` | Performs entailment, contradiction, and neutral classification. |
| `reliability.py` | Evaluates source reliability and independence. |
| `aggregator.py` | Combines evidence and produces verdicts. |
| `pipeline.py` | Coordinates the original verification stages. |
| `investigation.py` | Manages the extended multi-round investigation process. |
| `server.py` | Provides the local web server and JSON API. |

---

## 💻 Technologies Used

ClaimLens combines Python development, NLP models, external search APIs, and frontend technologies.

| Technology | Purpose |
|---|---|
| Python 3.11+ | Main programming language and backend development. |
| Streamlit | Original interactive fact-checking interface. |
| HTML5 | Structure of the extended browser interface. |
| CSS3 | Styling and responsive interface design. |
| JavaScript | Interactive frontend functionality. |
| globe.gl | Interactive 3D globe visualization. |
| Hugging Face | Hosted LLM inference. |
| Sentence-BERT | Semantic similarity and evidence ranking. |
| DeBERTa NLI | Evidence relationship classification. |
| PyTorch | Deep learning model execution. |
| Transformers | Access to pretrained NLP models. |
| Tavily API | Web evidence retrieval. |
| Google Fact Check API | Access to available fact-check records. |
| GDELT | News and media search. |
| RSS Feeds | Additional news-source retrieval. |
| MinHash / datasketch | Detecting similar or copied documents. |
| scikit-learn | Machine-learning and evaluation utilities. |
| NumPy and Pandas | Data processing and analysis. |
| pytest | Automated testing. |
| Ruff | Code linting and quality checks. |
| Git and GitHub | Version control and project collaboration. |

### Why were these technologies selected?

- **Python:** Provides a strong ecosystem for AI, machine learning, and NLP.
- **Hugging Face:** Makes it possible to access hosted language models.
- **SBERT:** Helps compare the meaning of sentences rather than just matching keywords.
- **DeBERTa:** Provides a pretrained Natural Language Inference model for evidence analysis.
- **Tavily and other search sources:** Help collect information from different websites.
- **Streamlit:** Makes it easier to create an interactive interface for Python applications.
- **JavaScript and globe.gl:** Support the advanced visual investigation experience.
- **pytest:** Helps verify the individual modules and complete processing pipeline.

---

## 📁 Project Structure

The actual application source code is inside the `CLAIM-LENS-PROJECT/` directory within the GitHub repository.

```text
CLAIM-LENS-PROJECT/
│
├── README.md
│
└── CLAIM-LENS-PROJECT/
    │
    ├── app.py
    ├── server.py
    ├── pipeline.py
    ├── investigation.py
    ├── evaluate.py
    ├── config.py
    ├── schemas.py
    ├── schemas_ext.py
    ├── requirements.txt
    ├── pyproject.toml
    ├── .env.example
    ├── .gitignore
    ├── STATUS.md
    ├── CLAUDE.md
    ├── GEMINI.md
    │
    ├── modules/
    │   ├── aggregator.py
    │   ├── article_fetcher.py
    │   ├── assumptions.py
    │   ├── claim_extractor.py
    │   ├── geo.py
    │   ├── llm_client.py
    │   ├── news_sources.py
    │   ├── nli_verifier.py
    │   ├── ranker.py
    │   ├── reliability.py
    │   ├── retriever.py
    │   └── source_scoring.py
    │
    ├── prompts/
    │   └── LLM prompt templates
    │
    ├── data/
    │   ├── cache/
    │   ├── fever/
    │   ├── history/
    │   ├── self_curated/
    │   ├── geo_gazetteer.json
    │   ├── news_feeds.json
    │   └── source_tiers.json
    │
    ├── docs/
    │   ├── MASTER_PROMPT.pdf
    │   ├── EXTENSIONS.md
    │   └── NEWS_SOURCES_RESEARCH.md
    │
    ├── scripts/
    │   ├── make_demo_recording.py
    │   ├── make_fever_subset.py
    │   ├── make_fixtures.py
    │   └── smoke_live.py
    │
    ├── tests/
    │   └── Automated tests and test fixtures
    │
    └── web/
        ├── index.html
        ├── demo.json
        └── static/
            ├── css/
            ├── js/
            └── vendor/
```

### Important files

- `app.py`: Implements the original Streamlit user interface.
- `server.py`: Runs the extended local browser application and its JSON API.
- `pipeline.py`: Coordinates the original claim-verification workflow.
- `investigation.py`: Implements the iterative investigation workflow.
- `config.py`: Stores model names, API configuration, paths, and processing thresholds.
- `schemas.py`: Defines the main data structures shared across modules.
- `schemas_ext.py`: Defines additional structures for the extended investigation features.
- `evaluate.py`: Contains the evaluation workflow.
- `STATUS.md`: Tracks implementation and testing progress.
- `requirements.txt`: Lists Python dependencies.
- `.env.example`: Provides a template for environment variables.

---

## 📥 Installation and Setup

### Prerequisites

Install the following before running the application:

- Python 3.11 or newer
- Git
- Visual Studio Code or another Python IDE
- Internet connection for live evidence retrieval and hosted model access
- API credentials for live verification

### Step 1: Clone the GitHub repository

Open your terminal or VS Code terminal.

```bash
git clone https://github.com/shaikfayaz999/CLAIM-LENS-PROJECT.git
```

### Step 2: Open the actual application directory

The application files are inside a nested folder.

```bash
cd CLAIM-LENS-PROJECT/CLAIM-LENS-PROJECT
```

### Step 3: Create a virtual environment

For Windows:

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

For macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs the libraries required for the Streamlit application, AI models, evidence retrieval, data processing, and testing.

### Step 5: Open the project in VS Code

```bash
code .
```

Select the Python interpreter from the newly created `.venv` environment.

---

## 🔑 API Configuration

ClaimLens uses external services for live AI-based verification.

Create a `.env` file in the application directory.

For Windows PowerShell:

```powershell
copy .env.example .env
```

Open the `.env` file and configure the following values:

```env
TAVILY_API_KEY=your_tavily_api_key

GOOGLE_FACTCHECK_API_KEY=your_google_factcheck_api_key

HF_TOKEN=your_huggingface_token

LLM_MODEL=your_supported_huggingface_model

LOG_LEVEL=INFO
```

### API configuration explanation

| Variable | Purpose |
|---|---|
| `TAVILY_API_KEY` | Enables Tavily-based web evidence retrieval. |
| `GOOGLE_FACTCHECK_API_KEY` | Enables Google Fact Check API access. |
| `HF_TOKEN` | Authenticates requests to Hugging Face. |
| `LLM_MODEL` | Specifies the selected Hugging Face language model. |
| `LOG_LEVEL` | Controls application logging. |

The Google Fact Check API key is optional. The core live smoke test requires the Hugging Face token, a configured model, and a Tavily API key.

**Important:** Never upload your real `.env` file or API keys to GitHub. Keep credentials private.

---

## ▶️ How to Run the Project

ClaimLens provides multiple ways to interact with the application.

### Option 1: Run the original Streamlit interface

```bash
streamlit run app.py
```

Streamlit will start the application and display a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open that URL in your browser.

The Streamlit interface allows users to enter claims and inspect the verification pipeline and its intermediate results.

### Option 2: Run the extended interactive web interface

```bash
python server.py --open
```

The local browser interface is available at:

```text
http://127.0.0.1:8765
```

This interface includes the interactive globe, investigation rounds, evidence exploration, source information, and investigation history.

You can also start the server without automatically opening a browser:

```bash
python server.py
```

### Option 3: Run the command-line verification pipeline

```bash
python pipeline.py
```

This runs the original verification pipeline with its built-in demonstration claim.

For the extended investigation workflow:

```bash
python investigation.py
```

You can also provide your own claim:

```bash
python investigation.py "Water boils at 50 degrees Celsius at sea level."
```

Live results require the relevant API configuration and internet access.

### Option 4: Run the offline automated tests

```bash
python -m pytest -q
```

The repository's default pytest configuration excludes tests marked as live, so the offline tests can run without external API credentials.

---

## 📊 Understanding the Results

ClaimLens produces two related but distinct types of results.

### A. Individual claim verdict

Every extracted claim receives one of the following verdicts:

| Verdict | Explanation |
|---|---|
| `SUPPORTED` | Available reliable evidence supports the claim. |
| `REFUTED` | Available reliable evidence contradicts the claim. |
| `UNVERIFIED` | Evidence is insufficient, weak, or conflicting. |

The original aggregation rules are conservative:

- If at least one claim is `REFUTED`, the overall verdict is `REFUTED`.
- If every claim is `SUPPORTED`, the overall verdict is `SUPPORTED`.
- Otherwise, the overall verdict is `UNVERIFIED`.

### B. Overall article assessment – Version 2

For article-level assessment, ClaimLens calculates:

```text
Supported Percentage =
(Supported Claims / Total Claims) × 100
```

The article assessment follows these rules:

| Status | Condition |
|---|---|
| `PASS` | At least 70% of claims are supported, with no refuted claim. |
| `FAIL` | At least one claim is refuted. |
| `NOT_VERIFIED` | The required support threshold is not reached and no claim is refuted. |

**Important:** The 70% score represents the proportion of supported claims. It is not a probability that the entire article is true.

---

## 🧪 Testing and Evaluation

Testing is important because an AI-based fact-verification system should not be evaluated only by whether its interface opens.

ClaimLens includes:

- Unit tests for individual processing modules.
- Pipeline integration tests using offline test fixtures.
- Schema and data-contract validation.
- Tests for evidence processing and verdict aggregation.
- Tests for the extended web interface.
- A live smoke-test script for external APIs and real NLP models.

### Run automated tests

```bash
python -m pytest -q
```

### Check code quality

```bash
ruff check .
```

### Run the live verification test

After configuring the required API credentials:

```bash
python scripts/smoke_live.py
```

This checks the live pipeline, including:

- Claim extraction
- Assumption generation
- Query generation
- Evidence retrieval
- SBERT ranking
- NLI verification
- Source information
- Verdict generation

The first live run may download the SBERT and NLI models, requiring additional storage and time.

---

## 📌 Current Development Status

The repository includes a `STATUS.md` file that tracks the implementation status of individual components.

The project currently distinguishes between:

- **Tested:** Verified through the defined testing process.
- **Prototype:** Implemented and tested offline using test doubles, but not yet verified against the real external services and models.

The latest repository status reports:

- 266 offline tests passing.
- Ruff code-quality checks clean.
- Original pipeline and interfaces tested in offline/headless environments.
- Extended investigation features implemented and unit-tested offline.
- Live API and real-model smoke testing still pending.

Therefore, the project should currently be described as an **offline-tested prototype**, not as a fully validated production fact-checking system.

For the latest details, refer to [`STATUS.md`](CLAIM-LENS-PROJECT/STATUS.md).

---

## 🔮 Future Enhancements

Possible improvements include:

1. **More reliable source coverage:** Add and validate more trustworthy news and fact-checking sources.
2. **Improved multilingual support:** Verify claims written in different languages.
3. **Better evaluation datasets:** Evaluate against FEVER, LIAR, and carefully annotated custom datasets.
4. **Improved model evaluation:** Measure precision, recall, F1-score, and other relevant metrics.
5. **Live testing and threshold tuning:** Validate the models and tune decision thresholds using appropriate development datasets.
6. **Performance optimization:** Improve retrieval, caching, and model inference speed.
7. **Advanced visualization:** Provide more detailed evidence relationships and investigation analytics.
8. **Deployment improvements:** Add appropriate authentication, security controls, monitoring, and production deployment support.

---

## ⚠️ Limitations and Disclaimer

ClaimLens is an academic and research prototype for explainable claim verification.

- Search results may be incomplete or outdated.
- The quality of verification depends on the availability and reliability of external sources.
- NLI models can make incorrect predictions.
- Source reliability tiers are predefined and may not capture every situation.
- Lack of evidence does not prove that a statement is false.
- Sample demonstrations contain recorded sample data, not necessarily fresh live verification results.
- The current local web server has no login system and should not be exposed directly to a public network.

The system should not be treated as an authoritative source for legal, medical, financial, or other high-stakes decisions.

---

## 👨‍💻 Author

**Shaik Fayaz**

Integrated B.Tech + M.Tech – Computer Science and Engineering

Jawaharlal Nehru Technological University Hyderabad (JNTUH)

**Email:** shaikfayaz73822@gmail.com

**GitHub:** [https://github.com/shaikfayaz999](https://github.com/shaikfayaz999)

---

## ⭐ Acknowledgements

This project brings together concepts from Artificial Intelligence, Natural Language Processing, Machine Learning, information retrieval, and explainable AI.

Special thanks to the open-source communities and developers behind Python, Hugging Face, Sentence Transformers, PyTorch, Streamlit, and the other technologies used in this project.

---

**If you find this project interesting, consider giving the repository a ⭐ on GitHub!**
