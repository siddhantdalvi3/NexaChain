# NexaChain AI

NexaChain AI is a multi-agent procurement and compliance assistant for LkSG-aligned supplier discovery and auditing.

## Quick Start

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Create your local environment file:

   ```bash
   cp .env.example .env
   ```

3. Run a CLI audit:

   ```bash
   uv run python -m nexachain.run --material "Green Steel" --region "Baden-Wuerttemberg"
   ```

4. Launch the Streamlit dashboard:

   ```bash
   uv run streamlit run src/nexachain/app.py
   ```

## Structure

- `config/` YAML config for agents and tasks.
- `tools/` external tool adapters (Serper, Firecrawl).
- `src/` NexaChain application and schemas.
- `output/` generated run artifacts.

## Output Artifacts

- `output/telemetry.jsonl` runtime telemetry events for each run.
- `output/review_audit.jsonl` persisted human review decisions with report hash traceability.
