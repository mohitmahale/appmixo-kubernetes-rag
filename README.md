# Kubernetes Documentation RAG System

A Retrieval-Augmented Generation (RAG) application that answers questions using a fixed collection of Kubernetes v1.33 documentation pages.

The system scrapes documentation, cleans and chunks the content, indexes it in ChromaDB, and uses semantic retrieval with Google Gemini to generate answers grounded in the retrieved documentation.

It also provides source references and refuses questions that are outside the indexed documentation.

## Features

- **Documentation Scraping:** Scrapes URLs from `data/urls.txt` using Requests and BeautifulSoup.
- **Duplicate Handling:** Normalizes URLs and skips duplicate pages.
- **Robots.txt Compliance:** Checks website crawling permissions before scraping.
- **Caching:** Avoids unnecessary refetching of previously scraped pages.
- **Content Cleaning:** Removes navigation, banners, scripts, and other irrelevant elements.
- **Smart Chunking:** Splits documentation into manageable chunks while preserving code blocks.
- **Semantic Search:** Uses Hugging Face embeddings and ChromaDB for document retrieval.
- **Grounded Answers:** Uses Google Gemini to generate answers from retrieved documentation.
- **Source References:** Returns the original documentation URL and section.
- **Out-of-Scope Detection:** Refuses questions not supported by the retrieved documentation.
- **REST API:** Provides question-answering through FastAPI.
- **Streamlit Interface:** Offers a simple chat interface connected to the API.
- **Evaluation:** Measures retrieval accuracy, answer rate, refusal accuracy, and overall test results.

## Architecture

```text
                 URLs (urls.txt)
                       |
                       v
                Web Scraper
                       |
                       v
              Raw HTML + Cache
                       |
                       v
               Content Cleaner
                       |
                       v
                Markdown Data
                       |
                       v
                 Text Chunker
                       |
                       v
                Chunk Metadata
                       |
                       v
              Hugging Face Embeddings
                       |
                       v
                  ChromaDB
                       |
                       v
User Question --> FastAPI Endpoint
                       |
                       v
                Semantic Retrieval
                       |
                       v
                Retrieved Context
                       |
                       v
                 Google Gemini
                       |
                       v
             Grounded Answer / Refusal
                       |
                       v
             Answer + Source References
                       |
                       v
                Streamlit UI
```

## Technology Stack

| Component              | Technology                               |
| ---------------------- | ---------------------------------------- |
| Programming Language   | Python                                   |
| Web Scraping           | Requests, BeautifulSoup, lxml            |
| Content Processing     | Python, BeautifulSoup                    |
| Embeddings             | Hugging Face Sentence Transformers       |
| Embedding Model        | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database        | ChromaDB                                 |
| LLM                    | Google Gemini                            |
| RAG Framework          | LangChain                                |
| Backend                | FastAPI                                  |
| Frontend               | Streamlit                                |
| Environment Management | uv                                       |
| Testing                | Pytest, HTTPX                            |

## Project Structure

```text
appmixo-kubernetes-rag/
│
├── data/
│   ├── urls.txt
│   ├── scraped/
│   ├── processed/
│   └── chroma/
│
├── src/
│   ├── scraper/
│   │   ├── scraper.py
│   │   └── cleaner.py
│   │
│   ├── ingestion/
│   │   ├── chunker.py
│   │   └── indexer.py
│   │
│   ├── rag/
│   │   ├── retriever.py
│   │   └── chain.py
│   │
│   ├── api/
│   │   └── schemas.py
│   │
│   ├── config.py
│   └── main.py
│
├── evaluation/
│   ├── questions.json
│   ├── evaluate.py
│   └── report.json
│
├── ui/
│   └── app.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/appmixo-kubernetes-rag.git

cd appmixo-kubernetes-rag
```

### 2. Create a virtual environment

```bash
uv venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Get an API key from Google AI Studio:

[https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)

Do not commit your `.env` file or expose your API key publicly.

## Running the Application

Follow these steps in order.

### Step 1: Scrape documentation

```bash
python -m src.scraper.scraper
```

The scraper reads URLs from `data/urls.txt`, checks crawling permissions, handles duplicate URLs, and stores scraped pages.

### Step 2: Clean documentation

```bash
python -m src.scraper.cleaner
```

The cleaner extracts relevant documentation content and removes unnecessary webpage elements.

### Step 3: Generate chunks

```bash
python -m src.ingestion.chunker
```

The chunker creates text chunks and preserves source URLs and section metadata.

### Step 4: Build the vector index

```bash
python -m src.ingestion.indexer
```

This generates embeddings and stores the chunks in the ChromaDB collection.

The indexer uses deterministic document IDs and checks existing page content to avoid unnecessary re-indexing.

### Step 5: Start the API

```bash
uvicorn src.main:app --reload
```

API documentation:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Question endpoint:

`POST /ask`

Example request:

```json
{
  "question": "What is a Kubernetes Pod?",
  "chat_history": []
}
```

The response contains an answer, refusal status, and source references.

### Step 6: Start the Streamlit interface

Open another terminal:

```bash
streamlit run ui/app.py
```

The UI communicates with the FastAPI backend.

## Evaluation

The project includes a test dataset in `evaluation/questions.json`.

It contains 14 manually prepared test questions:

- 10 in-scope Kubernetes documentation questions.
- 4 out-of-scope questions.

Run the evaluation:

```bash
python -m evaluation.evaluate
```

The evaluation checks whether expected documentation sources are retrieved, whether in-scope questions receive answers, and whether out-of-scope questions are correctly refused.

### Initial Evaluation Results

| Metric                | Result |
| --------------------- | -----: |
| Total Questions       |     14 |
| Retrieval Accuracy    |    90% |
| Answer Rate           |    90% |
| Refusal Accuracy      |   100% |
| Passed Tests          |  12/14 |
| Overall Test Accuracy | 85.71% |

The detailed results are saved in `evaluation/report.json`.

*These results are from the original evaluation script and the manually prepared test dataset. They are not results from an official company-provided evaluation dataset.*

## Design Decisions

**1. Separate scraping and indexing**

Scraping, cleaning, chunking, and indexing are separate stages. This makes the ingestion pipeline easier to maintain and debug.

**2. Hugging Face embeddings**

The `all-MiniLM-L6-v2` model generates semantic embeddings locally, avoiding an external embedding API dependency.

**3. ChromaDB**

ChromaDB provides persistent vector storage and similarity-based document retrieval.

**4. Source metadata**

Each chunk stores its source URL, document title, and section to support source references in generated answers.

**5. Grounded generation**

The LLM is instructed to answer using retrieved documentation rather than general knowledge. Unsupported questions receive a refusal response.

**6. FastAPI and Streamlit separation**

FastAPI handles RAG processing, while Streamlit provides the user interface. The UI does not duplicate the retrieval or generation logic.

## Limitations

- The knowledge base is limited to the URLs listed in `data/urls.txt`.
- Documentation changes require the ingestion pipeline to run again.
- Retrieval quality depends on chunk quality and embedding similarity.
- Some complex or incomplete documentation chunks can affect answer generation.
- Keyword-based evaluation is a basic heuristic and does not fully measure semantic correctness.
- The current evaluation dataset is small and manually prepared.

## Future Improvements

- Improve chunk boundaries and heading-aware chunking.
- Add hybrid search using semantic and keyword retrieval.
- Implement reranking for better retrieval relevance.
- Add more comprehensive evaluation using metrics such as Recall\@K and MRR.
- Add automated tests for scraping, ingestion, retrieval, and API endpoints.
- Support additional documentation sources.
- Add deployment using Docker and a cloud platform.

## AI Tools Used

AI tools were used for development assistance, debugging, understanding RAG concepts, and improving implementation.

The final implementation, integration, and testing were performed as part of this project.

## Author

**Mohit Mahale**

GitHub: [https://github.com/mohitmahale](https://github.com/mohitmahale)
#   a p p m i x o - k u b e r n e t e s - r a g  
 