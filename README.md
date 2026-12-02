# Mugen — Nightfall Archive (Anime Club NLP Chatbot)

**Mugen** is an anime-inspired, shareable web chatbot built for our NLP group project. Set inside the original **Nightfall Archive** aesthetic (midnight skies, glowing lanterns, crimson accents, and subtle mist), Mugen helps anime club members find verified club information, run cited web searches for current public anime info, and chat naturally.

> **Important Notice Before Presenting or Publishing:**  
> Every answer in `data/anime_club_faq.csv` currently uses `[REPLACE WITH VERIFIED ...]` placeholders. Our group **must replace every placeholder** with verified anime club details before presenting or publishing the website.

---

## Project Structure

```text
mugen-nightfall-archive/
├── api/
│   └── index.py                # Vercel Python serverless entrypoint (/api/* & CSV download)
├── data/
│   └── anime_club_faq.csv      # Editable club guide CSV (category, question, answer, keywords)
├── public/
│   ├── index.html              # Responsive Nightfall Archive chat UI & CSV guide modal
│   ├── styles.css              # Midnight/lantern/crimson theme & mobile layout
│   └── app.js                  # Interactive chat, history, mode badges, & CSV upload logic
├── tests/
│   └── test_nlp_and_server.py  # Unit tests for NLP, 3-mode routing, CSV validation, & HTTP API
├── chat_service.py             # Social pre-check & 3-mode orchestration (Club / Web / General)
├── llm_service.py              # Server-side LLM client (Gemini or OpenAI-compatible)
├── nlp_engine.py               # CSV parser/validator + TF-IDF & keyword retrieval engine
├── web_search.py               # Server-side web search client (Tavily or Brave Search)
├── server.py                   # Zero-dependency local HTTP server (Python standard library)
├── vercel.json                 # Vercel routing & Python serverless configuration
├── requirements.txt            # Documents zero external Python dependencies
├── .python-version             # Pins Python 3.12 for Vercel builds
├── .env.example                # Template for optional server-side API keys
└── .gitignore                  # Prevents committing .env and cache files
```

---

## How the NLP & Three-Mode System Works (Presentation Summary)

1. **Social Intent Pre-Check (`classify_social_intent` in `nlp_engine.py`)**  
   Before searching the club guide, Mugen checks for greetings (`hello`, `hi`, `hey`), thanks (`thanks`, `thank you`), farewells (`bye`, `goodbye`), and identity questions (`who are you`). If a greeting leads into a real question (e.g., *"Hi Mugen, when does the club meet?"*), `strip_greeting_prefix` strips the greeting and routes the question cleanly.
2. **CSV Parsing & TF-IDF Retrieval (`parse_csv_knowledge` & `NightfallRetriever` in `nlp_engine.py`)**  
   - Validates the four required columns: `category`, `question`, `answer`, `keywords`.
   - Tokenizes text, removes stopwords (keeping useful question cues like `when` and `where`), and normalizes inflections (`meetings -> meeting`, `screenings -> screen`).
   - Scores every CSV row using field-weighted **TF-IDF cosine similarity** (`question` 2.2x, `keywords` 2.0x, `category` 1.5x, `answer` 0.7x) plus a bounded keyword/category/question-overlap bonus and a specificity gate so generic words like `"club"` or `"anime"` alone never trigger false matches.
3. **Three Answer Modes (`process_chat_message` in `chat_service.py`)**  
   - **Mode 1 — Club Guide (`club_guide`):** Searches `data/anime_club_faq.csv` first and treats it as the strict source of truth. If an LLM key is configured, the LLM may phrase the response warmly while preserving every fact and `[REPLACE WITH VERIFIED ...]` placeholder (enforced by a deterministic guardrail). If no match exists, Mugen says so clearly and suggests club topics and contacting an officer—private club questions are **never** sent to web search.
   - **Mode 2 — Current Public Information (`web_search`):** Triggered for time-sensitive public queries (e.g., *latest anime news*, *release dates*, *2026 season info*). Runs a server-side search, isolates retrieved snippets inside `<web_search_results_data>` tags so web content is treated strictly as untrusted source data (never instructions), summarizes findings, and renders clickable source links with publication dates when available.
   - **Mode 3 — Conversation & General Knowledge (`general_knowledge`):** Uses the server-side LLM with bounded conversation history (`history`) for general questions and follow-ups, clearly labeled in the UI as **General Knowledge · Unverified** (not verified against the club guide or a live web search).

---

## Optional LLM & Web Search Configuration (Cost & Privacy)

**Good news:** Mugen works immediately for **Club Guide CSV lookups and social greetings with zero API keys, zero accounts, and \$0 cost**.

To enable conversational LLM phrasing/general knowledge (Mode 3) and live web search (Mode 2), configure server-side environment variables:

### 1. LLM Provider (choose one)
- **Option A — Google Gemini API (Recommended):**
  - Environment variable: `GEMINI_API_KEY` (optional `GEMINI_MODEL`, defaults to `gemini-3.8-flash`).
  - Account & cost: Created in [Google AI Studio](https://aistudio.google.com/). Google AI Studio offers a **\$0 free tier** (no credit card required) for eligible Flash/Flash-Lite models with per-project rate limits. *Note: on the free tier, prompts/responses may be reviewed and used by Google to improve its products; billing must be enabled for paid privacy terms.*
- **Option B — OpenAI-Compatible API (Alternative):**
  - Environment variables: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` (defaults to `https://api.openai.com/v1`), optional `OPENAI_MODEL` (defaults to `gpt-4o-mini`).
  - Account & cost: OpenAI and most OpenAI-compatible hosts require an account and prepaid credits or paid billing (some third-party providers like Groq offer limited free tiers—check your chosen provider's current terms).

### 2. Web Search Provider (choose one)
- **Option A — Tavily Search API (Recommended):**
  - Environment variable: `TAVILY_API_KEY`.
  - Account & cost: Created at [Tavily](https://tavily.com/). Tavily's **Researcher free tier** currently provides **1,000 API credits/month at \$0** with no credit card required (1 credit per basic search; paid Pay-As-You-Go or monthly plans apply beyond 1,000 credits).
- **Option B — Brave Search API (Alternative):**
  - Environment variable: `BRAVE_SEARCH_API_KEY`.
  - Account & cost: Requires a Brave Search API account and plan (check Brave's current pricing before enabling).

### Privacy & Security Guarantees
- API keys are stored **only** in server environment variables (`.env` locally or Vercel Environment Variables in production) and are **never** included in `public/` browser code or committed to Git.
- Club-specific questions are routed strictly to `data/anime_club_faq.csv` and never sent to web search.
- Mugen never claims a live web search occurred unless a server-side search request actually executed.

---

## How to Run Locally

**Requirements:** Python 3.9+ (tested on Python 3.14; zero `pip install` packages required).

1. Navigate into the project directory:
   ```bash
   cd mugen-nightfall-archive
   ```
2. *(Optional)* Create a `.env` file from `.env.example` if you want to test LLM or web search locally:
   ```bash
   cp .env.example .env
   ```
   Then fill in `GEMINI_API_KEY` and/or `TAVILY_API_KEY` inside `.env`.
3. Start the local server:
   ```bash
   python server.py
   ```
4. Open in your browser:
   ```text
   http://127.0.0.1:8000
   ```
   *(Optional: set `PORT=8080` if port `8000` is already in use.)*

---

## Editing `data/anime_club_faq.csv` (Placeholders to Replace)

Open `data/anime_club_faq.csv` in Excel, Google Sheets, or a text editor (keep the header `category,question,answer,keywords`), or upload a replacement `.csv` directly in the web UI. Replace **all 16 `[REPLACE WITH VERIFIED ...]` rows** before presenting or publishing:

- **`meetings` (2 rows):** Verified meeting day/time/location and typical meeting duration/agenda.
- **`membership` (2 rows):** Verified sign-up steps/form link and membership eligibility requirements.
- **`rules` (2 rows):** Verified code of conduct/spoiler policy/content guidelines and guest/visitor policy.
- **`events` (2 rows):** Verified upcoming events/dates/locations and how members suggest events.
- **`screenings` (2 rows):** Verified next screening title/episode/date/time/location and title selection/voting process.
- **`recommendations` (2 rows):** Verified club-approved beginner-friendly anime recommendations and club watchlist link.
- **`contact` (1 row):** Verified club email, Discord/social handle, or officer contact hours.
- **`accessibility` (1 row):** Verified accessibility contact role, email, and accommodation process.
- **`location` (1 row):** Verified building, room, or online meeting link.
- **`fees` (1 row):** Verified fee/dues information and where to confirm current details.

---

## Step-by-Step Online Deployment (Vercel — Shareable Public URL)

This project is preconfigured for **Vercel** (`vercel.json`, `api/index.py`, `public/`, `requirements.txt`, `.python-version`). Vercel's **Hobby** tier supports hosting static sites and Python serverless functions at no cost for personal/student projects.

1. **Replace all placeholders** in `data/anime_club_faq.csv` with your club's verified facts.
2. **Push `mugen-nightfall-archive/` to a GitHub repository** (confirm `.env` is NOT committed—`.gitignore` excludes it automatically).
3. **Create a free Vercel account** at [vercel.com](https://vercel.com/) and click **Add New → Project**.
4. **Import your GitHub repository**.
   - If `mugen-nightfall-archive` is a subfolder inside a larger repo, set **Root Directory** to `mugen-nightfall-archive`.
   - Leave **Framework Preset** as `Other` (Vercel automatically detects `public/` and `api/index.py` from `vercel.json`).
5. *(Optional, for Mode 2 & Mode 3)* Open **Environment Variables** in the Vercel setup screen (or **Project Settings → Environment Variables**) and add:
   - `GEMINI_API_KEY` (and optionally `GEMINI_MODEL` = `gemini-3.8-flash`)
   - `TAVILY_API_KEY`
6. Click **Deploy**. Once finished, Vercel provides a public `https://<your-project>.vercel.app` URL you can share with classmates and club members.
7. **Verify the live deployment:**
   - Open `https://<your-project>.vercel.app` and test `"hello"`, a club question (e.g., `"When does the club meet?"`), and `"CSV Guide"`.
   - Check `https://<your-project>.vercel.app/api/health` to confirm `status: "ok"` and see whether `llm` and `web_search` report `configured: true`.

*(Alternative via CLI: install Node/Vercel CLI with `npm i -g vercel`, run `vercel` inside `mugen-nightfall-archive/`, add env vars with `vercel env add`, and run `vercel --prod`.)*

---

## Running Automated Tests

```bash
python -m unittest discover -s tests -v
```
