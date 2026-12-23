# NexaChain AI

Finds German suppliers for a material and checks their websites for evidence related to the German Supply Chain Due Diligence Act (LkSG). Three CrewAI agents run on a local Ollama model and return a report in German and English.

## How it works

1. **Sourcing:** the code searches Google through Serper. An agent picks up to three suppliers from the results.
2. **Collecting:** for each supplier, the code searches its website for human rights, ISO and Impressum pages, and scrapes them with Firecrawl together with the page found first. It pulls out the lines that mention carbon footprint, human rights or ISO certificates, and a German address from the Impressum.
3. **Audit:** an agent rates the three criteria by picking one of those lines for each.
4. **Recommendation:** an agent writes a recommendation in both languages, using only the checked findings.

The search and scraping run in code because small local models tend to skip their tools and invent the results. The rest is kept checkable too:

- Suppliers must come from the search results.
- Quotes are lines from the scraped pages, chosen by number, so the model can't reword them. Without one, the rating is "Warning" and the model's reasoning is dropped.
- The overall status is the worst of the three criteria, and the summary is written from the statuses. The confidence score is the share of criteria with a quote.
- If an answer doesn't fit the expected form, the run returns a warning with the reason instead of a report.

## Example

Green steel in Baden-Württemberg, 23 December 2026, with `mistral` on an M3 Pro (about 3.5 minutes):

| Supplier | Address | Carbon footprint | Human rights policy | ISO certifications |
| --- | --- | --- | --- | --- |
| A&R Profilstahl | 77855 Achern | Warning | Warning | Warning |
| GMH Gruppe | 49124 Georgsmarienhütte | Pass | Pass | Pass |
| SMS group | 41069 Mönchengladbach | Pass | Warning | Pass |

Two of the quotes, from GMH's [green steel page](https://www.gmh-gruppe.de/green-steel/) and [download page](https://www.gmh-gruppe.de/en/downloads/):

> Unser Ziel: die CO2-Emissionen der Scopes 1 und 2 aus unserer Stahlproduktion bis 2039 konsequent zu reduzieren.

> Energietechnik Essen GmbH – DNV – ISO 14001

The example also shows why a person has to review the result. The carbon "Pass" for SMS group is wrong: its quote is about Stegra, a customer's project, and SMS group builds steel plants rather than selling steel. GMH's ISO quote names one subsidiary, not the whole group.

## Quick start

You need [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/), and API keys for [Serper](https://serper.dev/) and [Firecrawl](https://www.firecrawl.dev/).

```bash
uv sync
cp .env.example .env    # add SERPER_API_KEY and FIRECRAWL_API_KEY
ollama pull mistral
```

Run one audit from the command line. The result is saved as JSON in `output/`:

```bash
uv run python -m nexachain.run --material "Green Steel" --region "Baden-Württemberg"
```

Or use the dashboard, where a report has to be approved before it can be exported:

```bash
uv run streamlit run src/nexachain/app.py
```

`DEFAULT_MODEL` in `.env` selects another Ollama model. One audit uses about 10 Serper searches and up to 12 Firecrawl scrapes.

## Limitations

- This is a first screening, not legal advice or a full LkSG risk analysis.
- Up to three pages per supplier are checked for evidence, and linked documents are not opened. A missing quote means "not found there", not "the supplier has no policy".
- The region only steers the search. The address shows where a supplier is based, but suppliers from other regions are kept.
- A quote is always real text from the page. Whether it supports the rating is the model's judgement.
- Search terms and page text are sent to Serper and Firecrawl. Only the language model runs locally.

## Project layout

```text
config/                 agent and task prompts
src/nexachain/
  crew.py               agents and the audit run
  reporting.py          evidence lines, checks and summary
  schemas/              agent forms and report schema
  app.py, run.py        dashboard and command line
tools/                  Serper search and Firecrawl scraping
tests/                  run without Ollama or API keys
```

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run mypy src
```
