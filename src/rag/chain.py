
import os
import sys
import traceback

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.rag.retriever import retrieve_documents


# ==========================================
# 1. OUTPUT TRACKER
# ==========================================

class OutputTracker:

    def __init__(self, original_stream, stream_name):
        self.original_stream = original_stream
        self.stream_name = stream_name

    def write(self, text):

        if isinstance(text, str) and len(text) > 300:

            self.original_stream.write(
                "\n\n"
                + "=" * 60
                + f"\n[OUTPUT TRACKER] Large output detected: {self.stream_name}\n"
                + f"Preview: {text[:200]!r}\n"
                + "Python call stack:\n"
            )

            stack = traceback.extract_stack()[:-1]

            for frame in stack[-15:]:
                self.original_stream.write(
                    f"File: {frame.filename}\n"
                    f"Line: {frame.lineno}\n"
                    f"Function: {frame.name}\n\n"
                )

            self.original_stream.write("=" * 60 + "\n\n")
            self.original_stream.flush()

        return self.original_stream.write(text)

    def flush(self):
        return self.original_stream.flush()

    def isatty(self):
        return self.original_stream.isatty()

    def fileno(self):
        return self.original_stream.fileno()

    def __getattr__(self, name):
        return getattr(self.original_stream, name)



# ==========================================
# 2. INITIALIZE GEMINI
# ==========================================

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing from .env")


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=API_KEY,
    max_output_tokens=200
)


# ==========================================
# 3. RESPONSE TEXT EXTRACTION
# ==========================================

def get_response_text(response):

    if isinstance(response.content, str):
        return response.content.strip()

    if isinstance(response.content, list):
        return "".join(
            block.get("text", "")
            for block in response.content
            if isinstance(block, dict)
        ).strip()

    return str(response.content).strip()


# ==========================================
# 4. QUESTION REWRITING
# ==========================================


def rewrite_question(question, chat_history):

    if not chat_history:
        return question

    history_text = ""

    for message in chat_history[-6:]:
        history_text += (
            f"\n{message['role']}: {message['content']}"
        )

    prompt = f"""
You are a question rewriting assistant.

Convert the latest user question into a standalone
question for document retrieval.

Rules:
1. If the question is already self-contained,
   return it unchanged.
2. Use conversation history only to resolve unclear
   references such as "it", "they", or "why".
3. Never replace or change the main topic.
4. Do not answer the question.
5. Do not add unrelated information.
6. Return ONLY the rewritten question.

Conversation History:
{history_text}

Latest User Question:
{question}

Standalone Search Question:
"""

    response = llm.invoke(prompt)
    rewritten = get_response_text(response)

    return rewritten if rewritten else question



# ==========================================
# 5. GENERATE RAG ANSWER
# ==========================================

def generate_answer(question, chat_history=None):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if chat_history is None:
        chat_history = []


    # Step 1: Rewrite question

    search_question = rewrite_question(
        question,
        chat_history
    )


    # Step 2: Retrieve documents

    documents = retrieve_documents(search_question)


    if not documents:
        return {
            "answer": "I couldn't find this information in the documentation.",
            "refused": True,
            "sources": []
        }

    # Step 3: Prepare documentation context
    context = ""

    for doc in documents:
        context += f"""
Source: {doc['source_url']}
Section: {doc['section']}

Content:
{doc['content']}
"""


    # Step 4: Prepare grounded answer prompt

    prompt = f"""
    You are a concise Kubernetes documentation assistant.

    Answer the user's question using ONLY the provided documentation.

    STRICT RULES:
    1. Answer directly in 4-6 sentences.
    2. Maximum 200 words.
    3. Use simple and clear language.
    4. Include only relevant information.
    5. Do not guess or use outside knowledge.
    6. If documentation does not support the answer,
    return exactly: NOT_FOUND.

    Documentation Context:
    {context}

    User Question:
    {search_question}

    Answer:
    """

    response = llm.invoke(prompt)
    answer = get_response_text(response)


    # Step 6: Handle unsupported questions
    if answer == "NOT_FOUND":
        return {
            "answer": "I couldn't find this information in the documentation.",
            "refused": True,
            "sources": []
        }

    # Step 7: Collect unique sources
    sources = []
    seen = set()

    for doc in documents:

        key = (doc["source_url"], doc["section"])

        if key not in seen:
            sources.append({
                "source_url": doc["source_url"],
                "section": doc["section"]
            })

            seen.add(key)

    return {
        "answer": answer,
        "refused": False,
        "sources": sources
    }


# ==========================================
# 6. CHAT LOOP
# ==========================================

if __name__ == "__main__":

    chat_history = []

    print("\nKubernetes RAG Assistant")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Chat ended.")
            break

        try:

            result = generate_answer(
                question,
                chat_history
            )

            print("\nAssistant:", result["answer"])

            if result["sources"]:

                print("\nSources:")

                for source in result["sources"]:
                    print(
                        f"- {source['section']}: "
                        f"{source['source_url']}"
                    )

            chat_history.append({
                "role": "user",
                "content": question
            })

            chat_history.append({
                "role": "assistant",
                "content": result["answer"]
            })


        except Exception as error:
            print(f"\nError: {error}\n")
            traceback.print_exc()
